import json
from types import SimpleNamespace

import pytest

from app.schemas.answers import SourceExcerpt
from app.services import answer_generator, vertex_model


def test_vertex_client_requires_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_CLOUD_PROJECT"):
        vertex_model.vertex_client()


def test_vertex_client_uses_refreshed_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setenv("VERTEX_MODEL", "google/test-model")
    credential = SimpleNamespace(token=None)
    credential.refresh = lambda _: setattr(credential, "token", "short-lived-test-token")
    monkeypatch.setattr(vertex_model.google.auth, "default", lambda **_: (credential, None))
    monkeypatch.setattr(vertex_model, "OpenAI", lambda **kwargs: SimpleNamespace(**kwargs))
    client, model = vertex_model.vertex_client(timeout=5)
    assert str(client.base_url).endswith(
        "/projects/test-project/locations/global/endpoints/openapi"
    )
    assert model == "google/test-model"
    assert client.api_key == "short-lived-test-token"
    assert client.timeout == 5


def test_vertex_credential_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("VERTEX_MODEL", "google/test-model")

    def unavailable(**kwargs):
        raise vertex_model.GoogleAuthError("private credential details")

    monkeypatch.setattr(vertex_model.google.auth, "default", unavailable)
    with pytest.raises(RuntimeError, match="Vertex AI credentials are unavailable"):
        vertex_model.vertex_client()


def test_vertex_answer_passes_through_evidence_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = SourceExcerpt(page_number=1, excerpt="Revenue was 100 million.")
    content = '{"can_answer":false,"answer":"Insufficient evidence","cited_pages":[],"numeric_evidence":[],"claim_evidence":[]}'
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    completions = SimpleNamespace(create=lambda **kwargs: response)
    monkeypatch.setattr(
        vertex_model,
        "vertex_client",
        lambda: (SimpleNamespace(chat=SimpleNamespace(completions=completions)), "test-model"),
    )
    result = answer_generator._generate_with_vertex("What was revenue?", [source])
    assert not result.found_evidence


def test_vertex_rejects_claim_when_quote_is_not_in_source(monkeypatch: pytest.MonkeyPatch) -> None:
    source = SourceExcerpt(page_number=1, excerpt="Supply constraints affected operations.")
    content = json.dumps(
        {
            "can_answer": True,
            "answer": "Demand increased.",
            "cited_pages": [1],
            "numeric_evidence": [],
            "claim_evidence": [
                {"claim": "Demand increased.", "page_number": 1, "quote": "Demand increased."}
            ],
        }
    )
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    completions = SimpleNamespace(create=lambda **kwargs: response)
    monkeypatch.setattr(
        vertex_model,
        "vertex_client",
        lambda: (SimpleNamespace(chat=SimpleNamespace(completions=completions)), "test-model"),
    )
    assert not answer_generator._generate_with_vertex(
        "What happened to demand?", [source]
    ).found_evidence
