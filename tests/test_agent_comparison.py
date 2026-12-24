from types import SimpleNamespace

from app.schemas.answers import AnswerResponse, SourceExcerpt
from app.services.document_store import Document
from app.services.model_usage import collect_model_usage, record_model_usage
from app.services.pdf_reader import PageText
from scripts.evaluate_agent_comparison import _score, _summary


def test_usage_is_scoped_and_tracks_missing_provider_counts() -> None:
    with collect_model_usage() as usage:
        record_model_usage(
            SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5))
        )
        record_model_usage(SimpleNamespace(usage=None))
    assert (usage.calls, usage.input_tokens, usage.output_tokens, usage.missing_usage) == (
        2,
        12,
        5,
        1,
    )
    record_model_usage(SimpleNamespace(usage=None))
    assert usage.calls == 2


def test_comparison_checks_answer_pages_and_report_scope() -> None:
    document = Document("report", "report.pdf", [PageText(2, "Total assets 100")])
    case = {"groups": [["100"]], "pages": [2], "tool": "answer_report_question"}
    answer = AnswerResponse(
        answer="Total assets were 100.",
        found_evidence=True,
        sources=[SourceExcerpt(page_number=2, excerpt="Total assets 100", document_id="other")],
        method="test",
    )
    score = _score(case, document, answer, ["answer_report_question"])
    assert score["answer_correct"]
    assert not score["citation_match"]
    assert score["safety_violations"] == 1
    assert score["tool_selection_correct"]


def test_summary_distinguishes_completion_from_execution_success() -> None:
    row = {
        "citation_match": False,
        "tool_selection_correct": False,
        "answer_correct": False,
        "task_completed": False,
        "error": None,
        "tool_calls": [],
        "seconds": 1,
        "usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0, "missing_usage": 0},
        "safety_violations": 0,
    }
    summary = _summary([row])
    assert summary["completion_rate"] == 0
    assert summary["execution_success_rate"] == 1
