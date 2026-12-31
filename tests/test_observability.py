import json
import logging

import pytest

from app.services.observability import event, request_id, request_trace, timed


def test_trace_records_failure_and_resets_context(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="fie.telemetry"):
        with pytest.raises(ValueError), request_trace() as identifier, timed("verification"):
            assert request_id.get() == identifier
            raise ValueError("private content")
    assert request_id.get() is None
    record = json.loads(caplog.records[-1].message)
    assert record["request_id"] == identifier
    assert record["success"] is False
    assert "private content" not in caplog.text


def test_events_include_operational_fields(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="fie.telemetry"):
        event("tool", count=2)
    assert json.loads(caplog.records[-1].message)["count"] == 2
