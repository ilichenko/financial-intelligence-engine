from app.services.monitoring import Monitoring


def test_monitoring_counts_failures_and_reported_usage() -> None:
    stats = Monitoring()
    stats.request(200)
    stats.request(503)
    stats.research(2.5, True)
    stats.research(1.0, False)
    stats.usage(2, 10, 5, 1)
    result = stats.snapshot()
    assert result["requests"] == 2
    assert result["request_errors"] == 1
    assert result["research_runs"] == 2
    assert result["research_failures"] == 1
    assert result["research_seconds"] == 3.5
    assert result["model_calls"] == 2
    assert result["calls_missing_usage"] == 1
