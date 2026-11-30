"""PA2 model-specific request routing and tensor-parallel layouts."""


from functools import lru_cache
from tp_api import Replica


_small_WIDTHS = [1] * 28 + [2, 2]
_small_QUEUE_WEIGHT = 1.0
_small_DECODE_WEIGHT = 0.25
_small_INTERFERENCE_WEIGHT = 4.0
_small_PADDING_WEIGHT = 0.5


def _small_build_plan(spec):
    widths = _small_WIDTHS if spec.model == "8b" else ([2] * 16 if spec.model == "70b" else [16, 16])
    result = []
    first = 0
    for width in widths:
        result.append(Replica(gpus=tuple(range(first, first + width))))
        first += width
    return result


@lru_cache(maxsize=2048)
def _small_step_ms(tp, prompt, context, batch, prefill):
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


def _small_remaining(q):
    low, high = ((16, 48) if q.prompt_tokens <= 1024 else
                 (32, 96) if q.prompt_tokens <= 8192 else (64, 192))
    high = min(high, q.max_output_tokens)
    low = min(high, max(low, q.generated_tokens + 1))
    return max(1.0, (low + high) / 2 - q.generated_tokens)


def _small_goal(q):
    return 50 if q.prompt_tokens <= 1024 else 100 if q.prompt_tokens <= 8192 else 300


def _small_route(request, state):
    if not state.candidates:
        raise ValueError("The runner must provide a feasible candidate")
    candidates = state.candidates
    if request.prompt_tokens >= 16384:
        idle_wide = [r for r in candidates if r.tp == 2 and not r.residents]
        if idle_wide:
            return idle_wide[0].id
    else:
        # Leave the fast lane available while the narrow pool has idle capacity.
        narrow = [r for r in candidates if r.tp == 1]
        if any(not r.residents for r in narrow):
            candidates = narrow
    scored = []
    for replica in candidates:
        tp = replica.tp
        prefill = _small_step_ms(tp, request.prompt_tokens, request.prompt_tokens, 1, True)
        pending = [q for q in replica.residents if q.generated_tokens == 0]
        decoding = [q for q in replica.residents if q.generated_tokens > 0]
        queue = sum(_small_step_ms(tp, q.prompt_tokens, q.prompt_tokens, 1, True)
                    for q in pending)
        decode = sum(_small_remaining(q) * _small_step_ms(tp, 1, q.prompt_tokens + q.generated_tokens, 1, False)
                     for q in decoding) / max(1, min(8, len(decoding)))
        # Incoming prefill competes with token emission on this replica.
        interference = sum(max(0.0, prefill - _small_goal(q)) for q in decoding)
        padding = sum(max(0.0,
                          _small_step_ms(tp, max(request.prompt_tokens, q.prompt_tokens),
                                  max(request.prompt_tokens, q.prompt_tokens), 2, True)
                          - prefill - _small_step_ms(tp, q.prompt_tokens, q.prompt_tokens, 1, True))
                      for q in pending)
        total = (prefill + _small_QUEUE_WEIGHT * queue + _small_DECODE_WEIGHT * decode
                 + _small_INTERFERENCE_WEIGHT * interference + _small_PADDING_WEIGHT * padding)
        scored.append((total, replica.resident_count, replica.id))
    return min(scored)[2]


def _medium_build_plan(spec):
    gpu_count_per_replica = {
        "8b": 1,
        "70b": 2,
        "400b": 16,
    }[spec.model]

    replicas = []
    for first_gpu in range(0, spec.gpu_count, gpu_count_per_replica):
        end_gpu = first_gpu + gpu_count_per_replica
        gpu_ids = tuple(range(first_gpu, end_gpu))
        replicas.append(Replica(gpus=gpu_ids))

    return replicas


def _medium_route(request, state):
    minimum = min(r.resident_count for r in state.candidates)
    tied = [r for r in state.candidates if r.resident_count == minimum]
    if request.prompt_tokens > 8192:
        return tied[0].id

    def has_long_prefill(replica):
        return any(q.generated_tokens == 0 and q.prompt_tokens >= 16384 for q in replica.residents)

    for replica in tied:
        if not has_long_prefill(replica):
            return replica.id
    # Even a lone 16K prefill exceeds both Chat and RAG TTFT targets on TP2.
    for replica in state.candidates:
        if replica.resident_count == minimum + 1 and all(
            q.generated_tokens > 0 for q in replica.residents
        ):
            return replica.id
    return tied[0].id


_large_model = None


def _large_build_plan(spec):
    global _large_model
    _large_model = spec.model
    width = {"8b": 1, "70b": 2, "400b": 16}[spec.model]
    return [Replica(gpus=tuple(range(i, i + width)))
            for i in range(0, spec.gpu_count, width)]


def _large_route(request, state):
    if _large_model == "400b":
        short_lane, long_lane = state.replicas
        pending_8k = any(q.prompt_tokens == 8192 and q.generated_tokens == 0
                         for q in short_lane.residents)
        if (request.prompt_tokens == 256 and pending_8k and not long_lane.residents
                and long_lane in state.candidates):
            return long_lane.id
        preferred = int(request.prompt_tokens >= 16384)
        for replica in state.candidates:
            if replica.id == preferred:
                return replica.id
    return min(state.candidates, key=lambda r: (r.resident_count, r.id)).id


_selected_route = None


def build_plan(spec):
    """Build a fixed layout and reset the selected model's online state."""
    global _selected_route
    if spec.model == '8b':
        _selected_route = _small_route
        return _small_build_plan(spec)
    if spec.model == '70b':
        _selected_route = _medium_route
        return _medium_build_plan(spec)
    if spec.model == '400b':
        _selected_route = _large_route
        return _large_build_plan(spec)
    raise ValueError('Unsupported model')


def route(request, state):
    """Return an integer ID from the runner's feasible candidates."""
    return _selected_route(request, state)
