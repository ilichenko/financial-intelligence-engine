"""Request-local research milestones. Non-streaming callers need no listener."""

from collections.abc import Callable
from contextvars import ContextVar

from app.services.observability import event

listener: ContextVar[Callable[[str], None] | None] = ContextVar("listener", default=None)


def announce(stage: str) -> None:
    """Report a stage only when the corresponding code actually runs."""
    event("research_stage", stage=stage)
    callback = listener.get()
    if callback:
        callback(stage)
