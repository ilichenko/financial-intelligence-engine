"""Stream checkpoint review activity and its final persisted view."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.services.model_usage import collect_model_usage
from app.services.observability import timed
from app.services.progress import listener


def stream_review(operation: Callable[[], dict[str, object]]) -> StreamingResponse:
    """Forward request-local activity without exposing internal error details."""

    async def events() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def send(stage: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, stage)

        async def run() -> dict[str, object]:
            token = listener.set(send)
            try:
                with collect_model_usage(), timed("review_execution"):
                    return await run_in_threadpool(operation)
            finally:
                listener.reset(token)
                queue.put_nowait(None)

        task = asyncio.create_task(run())
        try:
            while (stage := await queue.get()) is not None:
                yield json.dumps({"stage": stage}) + "\n"
            yield json.dumps({"record": await task}) + "\n"
        except HTTPException as error:
            yield json.dumps({"error": error.detail}) + "\n"
        except Exception:
            logging.getLogger(__name__).exception("Checkpoint review stream failed")
            yield (
                json.dumps(
                    {"error": "Research failed. Reopen the review to check its saved state."}
                )
                + "\n"
            )
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        events(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
    )
