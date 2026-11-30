"""Online routing from public request shapes and current progress only."""
from tp_api import Replica
import math


WIDTHS = [4, 4, 4, 4, 4, 4, 2, 2, 2, 2]
POOL_CLASSES = [2, 2, 2, 2, 1, 1, 0, 0, 0, 0]
POOL_WEIGHT = 100.0
WAIT_WEIGHT = 1.0
DECODE_WEIGHT = 0.15
HARM_WEIGHT = 0.4
PADDING_WEIGHT = 0.5
RESERVE_WEIGHT = 0.0
_arrival = {}
_model = "70b"


def build_plan(spec):
    global _model, _arrival
    _model = spec.model
    _arrival = {}
    widths = WIDTHS if spec.model == "70b" else (
        [1] * 32 if spec.model == "8b" else [16, 16])
    result = []
    first = 0
    for width in widths:
        result.append(Replica(gpus=tuple(range(first, first + width))))
        first += width
    return result


def _class(prompt):
    return 0 if prompt <= 1024 else 1 if prompt <= 8192 else 2


def _prefill(prompt, tp, batch=1):
    # Published 70B roofline FLOPs, with a small collective allowance.
    linear = 138.8e9 * prompt
    attention = 80 * 2 * prompt * (prompt + 1) * 8192
    compute = (linear + attention) * batch / (tp * 150e12) * 1000
    transfer = 160 * (2 * (tp - 1) / tp) * prompt * batch * 16384 / 200e9 * 1000
    return compute + transfer + 0.16 * (tp - 1)


def _decode(context, tp, batch=1):
    return (140e9 + 327680 * context * batch) / (tp * 1500e9) * 1000 + 0.16 * (tp - 1)


def _remaining(q):
    low, high = [(16, 48), (32, 96), (64, 192)][_class(q.prompt_tokens)]
    high = min(high, q.max_output_tokens)
    low = min(low, high)
    return max(1.0, (max(low, q.generated_tokens + 1) + high) / 2 - q.generated_tokens)


def route(request, state):
    if _model != "70b":
        return min(state.candidates, key=lambda r: (r.resident_count, r.id)).id
    own_class = _class(request.prompt_tokens)
    goal = [2000.0, 8000.0, 30000.0][own_class]
    own_output = _remaining(request)
    best = None
    for replica in state.candidates:
        pre = [q for q in replica.residents if not q.generated_tokens]
        dec = [q for q in replica.residents if q.generated_tokens]
        own = _prefill(request.prompt_tokens, replica.tp)
        # Ongoing cohort plus up to eight same-phase queued requests. Compute
        # uses the longest shape in each group, as specified by the course.
        ordered = sorted(pre, key=lambda q: _arrival.get(q.id, state.now_ms))
        wait = 0.0
        if ordered:
            oldest = _arrival.get(ordered[0].id, state.now_ms)
            first = [q for q in ordered if _arrival.get(q.id, state.now_ms) == oldest][:8]
            duration = _prefill(max(q.prompt_tokens for q in first), replica.tp, len(first))
            elapsed = max(0.0, state.now_ms - oldest)
            wait = duration
            queued = ordered[len(first):]
            for start in range(0, len(queued), 8):
                group = queued[start:start + 8]
                wait += _prefill(max(q.prompt_tokens for q in group), replica.tp, len(group))
        decode_load = sum(_remaining(q) * _decode(q.prompt_tokens + q.generated_tokens, replica.tp) for q in dec)
        decode_load /= max(1.0, min(8, len(dec)) ** 0.7)
        own_decode = own_output * _decode(request.prompt_tokens + own_output, replica.tp, max(1, len(dec) + 1))
        harm = sum(own / [120.0, 250.0, 800.0][_class(q.prompt_tokens)]
                   / max(8.0, _remaining(q)) for q in dec)
        padding = sum(max(0.0, _prefill(max(request.prompt_tokens, q.prompt_tokens), replica.tp)
                          - _prefill(q.prompt_tokens, replica.tp)) for q in pre)
        cost = (own + WAIT_WEIGHT * wait + DECODE_WEIGHT * (decode_load + own_decode)
                + PADDING_WEIGHT * padding) / goal + HARM_WEIGHT * harm
        # Soft opportunity cost keeps small TP replicas available for short
        # latency budgets, while allowing spillover when other queues grow.
        reserve = 0.0
        if own_class > 0 and replica.tp == 2:
            reserve = RESERVE_WEIGHT * (1.0 if own_class == 2 else 0.35)
        cost += reserve + POOL_WEIGHT * (POOL_CLASSES[replica.id] != own_class)
        choice = (cost, replica.resident_count, replica.id)
        if best is None or choice < best:
            best = choice
    _arrival[request.id] = state.now_ms
    return best[2]

