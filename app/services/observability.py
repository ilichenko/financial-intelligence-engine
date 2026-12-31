"""Structured timing for local requests and research stages."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from uuid import uuid4

from app.services.monitoring import monitoring

logger = logging.getLogger("fie.telemetry")
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def configure_telemetry() -> None:
    """Make JSON events visible with the default Uvicorn logging configuration."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def event(name: str, **fields: str | int | float | bool | None) -> None:
    """Emit operational fields only. Callers must exclude prompts and credentials."""
    logger.info(json.dumps({"event": name, "request_id": request_id.get(), **fields}))


@contextmanager
def timed(name: str) -> Iterator[None]:
    start = perf_counter()
    success = False
    try:
        yield
        success = True
    finally:
        seconds = perf_counter() - start
        if name in {"research_execution", "review_execution"}:
            monitoring.research(seconds, success)
        event("span", span=name, seconds=round(seconds, 4), success=success)


@contextmanager
def request_trace() -> Iterator[str]:
    identifier = str(uuid4())
    token = request_id.set(identifier)
    try:
        yield identifier
    finally:
        request_id.reset(token)
