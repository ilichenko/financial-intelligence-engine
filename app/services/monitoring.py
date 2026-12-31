"""Bounded in-process operational counters."""

from threading import Lock
from time import monotonic


class Monitoring:
    """Keep process-level counters without storing report contents."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._started = monotonic()
        self._requests = 0
        self._request_errors = 0
        self._research_runs = 0
        self._research_failures = 0
        self._research_seconds = 0.0
        self._model_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._missing_usage = 0

    def request(self, status: int) -> None:
        with self._lock:
            self._requests += 1
            self._request_errors += int(status >= 500)

    def research(self, seconds: float, success: bool) -> None:
        with self._lock:
            self._research_runs += 1
            self._research_failures += int(not success)
            self._research_seconds += seconds

    def usage(self, calls: int, incoming: int, outgoing: int, missing: int) -> None:
        with self._lock:
            self._model_calls += calls
            self._input_tokens += incoming
            self._output_tokens += outgoing
            self._missing_usage += missing

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "uptime_seconds": round(monotonic() - self._started, 1),
                "requests": self._requests,
                "request_errors": self._request_errors,
                "research_runs": self._research_runs,
                "research_failures": self._research_failures,
                "research_seconds": round(self._research_seconds, 2),
                "model_calls": self._model_calls,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "calls_missing_usage": self._missing_usage,
            }


monitoring = Monitoring()
