"""Optional per-run model token accounting for comparative evaluations."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

from app.services.monitoring import monitoring
from app.services.observability import event


@dataclass
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    missing_usage: int = 0


_active_usage: ContextVar[ModelUsage | None] = ContextVar("model_usage", default=None)


@contextmanager
def collect_model_usage() -> Iterator[ModelUsage]:
    """Collect usage for this execution context without retaining prompts."""
    usage = ModelUsage()
    start = perf_counter()
    token = _active_usage.set(usage)
    try:
        yield usage
    finally:
        _active_usage.reset(token)
        elapsed = perf_counter() - start
        monitoring.usage(usage.calls, usage.input_tokens, usage.output_tokens, usage.missing_usage)
        event(
            "model_usage",
            calls=usage.calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            missing_usage=usage.missing_usage,
            seconds=round(elapsed, 4),
        )


def record_model_usage(response: object) -> None:
    """Record provider-reported token counts when a response supplies them."""
    usage = _active_usage.get()
    if usage is None:
        return
    usage.calls += 1
    reported = getattr(response, "usage", None)
    incoming = getattr(reported, "prompt_tokens", getattr(reported, "input_tokens", None))
    outgoing = getattr(reported, "completion_tokens", getattr(reported, "output_tokens", None))
    if not isinstance(incoming, int) or not isinstance(outgoing, int):
        usage.missing_usage += 1
        return
    usage.input_tokens += incoming
    usage.output_tokens += outgoing
