"""8B routing experiment using only public dimensions and current residents."""
from functools import lru_cache
from tp_api import Replica

WIDTHS = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
QUEUE_WEIGHT = 1.0
DECODE_WEIGHT = 0.25
INTERFERENCE_WEIGHT = 4.0
PADDING_WEIGHT = 0.5


def build_plan(spec):
    widths = WIDTHS if spec.model == "8b" else ([2] * 16 if spec.model == "70b" else [16, 16])
    result = []
    first = 0
    for width in widths:
        result.append(Replica(gpus=tuple(range(first, first + width))))
        first += width
    return result


@lru_cache(maxsize=2048)
def step_ms(tp, prompt, context, batch, prefill):
    """Published 8B roofline and intra-node ring proxy, not ASTRA timing."""
    tokens = prompt if prefill else 1
    attended = (tokens + 1) / 2 if prefill else context
    extra_flops = 4 * tokens * attended * 4096
    extra_bytes = 0 if prefill else 4 * 8 * 128 * context

    def op(weights, count, flops=0, memory=0):
        compute_ns = (weights * count + flops) * batch / (tp * 150000)
        memory_ns = (weights + memory * batch) / (tp * 1500)
        return max(compute_ns, memory_ns)

    compute = op(640000000, tokens) + op(640000000, 1)
    compute += 32 * (op(460000000 / 3, tokens, extra_flops, extra_bytes)
                     + op(460000000 * 2 / 3, tokens))
    activation = batch * tokens * 4096 * 2
    communication = 64 * (2 * (tp - 1) * 500
                           + 2 * (tp - 1) / tp * activation / 200)
    return (compute + communication) / 1000000


def remaining(q):
    low, high = ((16, 48) if q.prompt_tokens <= 1024 else
                 (32, 96) if q.prompt_tokens <= 8192 else (64, 192))
    high = min(high, q.max_output_tokens)
    low = min(high, max(low, q.generated_tokens + 1))
    return max(1.0, (low + high) / 2 - q.generated_tokens)


def goal(q):
    return 50 if q.prompt_tokens <= 1024 else 100 if q.prompt_tokens <= 8192 else 300


def route(request, state):
    if not state.candidates:
        raise ValueError("The runner must provide a feasible candidate")
    scored = []
    for replica in state.candidates:
        tp = replica.tp
        prefill = step_ms(tp, request.prompt_tokens, request.prompt_tokens, 1, True)
        pending = [q for q in replica.residents if q.generated_tokens == 0]
        decoding = [q for q in replica.residents if q.generated_tokens > 0]
        queue = sum(step_ms(tp, q.prompt_tokens, q.prompt_tokens, 1, True)
                    for q in pending)
        decode = sum(remaining(q) * step_ms(tp, 1, q.prompt_tokens + q.generated_tokens, 1, False)
                     for q in decoding) / max(1, min(8, len(decoding)))
        # Incoming prefill competes with token emission on this replica.
        interference = sum(max(0.0, prefill - goal(q)) for q in replica.residents)
        padding = sum(max(0.0,
                          step_ms(tp, max(request.prompt_tokens, q.prompt_tokens),
                                  max(request.prompt_tokens, q.prompt_tokens), 2, True)
                          - prefill - step_ms(tp, q.prompt_tokens, q.prompt_tokens, 1, True))
                      for q in pending)
        total = (prefill + QUEUE_WEIGHT * queue + DECODE_WEIGHT * decode
                 + INTERFERENCE_WEIGHT * interference + PADDING_WEIGHT * padding)
        scored.append((total, replica.resident_count, replica.id))
    return min(scored)[2]
