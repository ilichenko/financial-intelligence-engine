from types import SimpleNamespace

import pytest

from app.services import research_supervisor, vertex_model


@pytest.mark.parametrize("provider", ["local", "openai", "vertex"])
def test_supervisor_requests_structured_decision(monkeypatch, provider) -> None:
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"next_agent":"verify","objective":"Check evidence"}'
                    )
                )
            ]
        )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setenv("AI_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(research_supervisor, "OpenAI", lambda **_: fake)
    monkeypatch.setattr(vertex_model, "vertex_client", lambda **_: (fake, "vertex-test"))
    decision = research_supervisor.ModelSupervisor().decide("How did profit change?", ["verify"])
    assert decision.next_agent == "verify"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "Available routes: verify" in calls[0]["messages"][-1]["content"]


def test_supervisor_rejects_malformed_decision(monkeypatch) -> None:
    monkeypatch.setenv("AI_PROVIDER", "local")
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="invalid"))]
    )
    fake = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response))
    )
    monkeypatch.setattr(research_supervisor, "OpenAI", lambda **_: fake)
    with pytest.raises(RuntimeError, match="usable decision"):
        research_supervisor.ModelSupervisor().decide("Question", ["verify"])
