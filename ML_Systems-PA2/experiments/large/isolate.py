"""Reserve a 400B TP16 replica for long-context prefills.

Chat and RAG share the other replica so long prefill waves cannot block both
queues. The public long-context TTFT budget allows a deeper dedicated queue.
"""
from tp_api import Replica


_model = None


def build_plan(spec):
    global _model
    _model = spec.model
    width = {"8b": 1, "70b": 2, "400b": 16}[spec.model]
    return [Replica(gpus=tuple(range(i, i + width)))
            for i in range(0, spec.gpu_count, width)]


def route(request, state):
    if _model == "400b":
        preferred = int(request.prompt_tokens >= 16384)
        for replica in state.candidates:
            if replica.id == preferred:
                return replica.id
    return min(state.candidates, key=lambda r: (r.resident_count, r.id)).id
