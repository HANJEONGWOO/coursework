"""Length-aware 400B routing with a soft interference cost.

Uses only visible resident lengths/progress and published model constants.
"""
from tp_api import Replica


_model = None


def build_plan(spec):
    global _model
    _model = spec.model
    width = {"8b": 1, "70b": 2, "400b": 16}[spec.model]
    return [Replica(gpus=tuple(range(i, i + width)))
            for i in range(0, spec.gpu_count, width)]


def _prefill(prompt, count=1):
    compute = (796.8e9 * prompt + 256 * prompt * (prompt + 1) * 16384) / 2.4e15
    communication = 256 * 2 * 15 / 16 * prompt * 32768 / 25e9
    return count * (compute + communication) + 0.04


def _goals(prompt):
    return ((32, 1.4) if prompt <= 1024 else
            (140, 2.8) if prompt <= 8192 else (480, 8.0))


def _remaining(q):
    low, high = ((16, 32) if q.prompt_tokens <= 1024 else
                 (24, 48) if q.prompt_tokens <= 8192 else (32, 64))
    high = min(high, q.max_output_tokens)
    low = min(high, max(low, q.generated_tokens + 1))
    return max(0.5, (low + high) / 2 - q.generated_tokens)


def _cost(q, replica):
    pending = [r for r in replica.residents if not r.generated_tokens]
    work = sum(_prefill(r.prompt_tokens) for r in pending)
    own = _prefill(q.prompt_tokens)
    padding = 0.0
    if pending:
        longest = max([q.prompt_tokens] + [r.prompt_tokens for r in pending])
        padding = (len(pending) + 1) * _prefill(longest) - work - own
    decode = sum(_remaining(r) * (0.034 + r.prompt_tokens / 1.4e7)
                 for r in replica.residents)
    decode /= max(1, min(8, len(replica.residents)))
    delay = work + 0.5 * padding + own + decode
    own_goal, own_itl = _goals(q.prompt_tokens)
    # A long prefill can delay every currently decoding request. Prefer
    # compatible queues, while the finite penalty permits overflow.
    harm = 0.0
    for resident in replica.residents:
        _, itl = _goals(resident.prompt_tokens)
        if resident.generated_tokens and own > itl:
            harm += min(3.0, own / itl - 1) / max(1, _remaining(resident))
    return delay / own_goal + 0.3 * harm + 0.001 * replica.resident_count


def route(request, state):
    if _model != "400b":
        return min(state.candidates, key=lambda r: (r.resident_count, r.id)).id
    return min(state.candidates, key=lambda r: (_cost(request, r), r.id)).id
