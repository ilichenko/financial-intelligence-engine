import pytest

from app.schemas.answers import AnswerResponse
from scripts import evaluate_answers


def test_unanswerable_case_with_null_gold_answer_scores_without_error(monkeypatch) -> None:
    case = {
        "case_id": "missing-value",
        "document_id": "report",
        "question": "What is the undisclosed metric?",
        "relevant_pages": [],
        "gold_answer": None,
    }
    documents = {
        "report": {
            "document_id": "report",
            "source": "report.pdf",
            "pages": [{"page_number": 1, "text": "Annual report text."}],
        }
    }
    monkeypatch.setattr(evaluate_answers, "retrieve_sources", lambda document, question: [])
    monkeypatch.setattr(
        evaluate_answers,
        "generate_grounded_answer",
        lambda question, sources: AnswerResponse(
            answer="Not enough evidence.", found_evidence=False, sources=[]
        ),
    )

    result = evaluate_answers.evaluate_case(case, documents)

    assert result["outcome"] == "true_negative"
    assert result["contains_all_gold_numeric_values"] is None


def test_numeric_gold_comparison_normalizes_exact_million_billion_amounts() -> None:
    normalize = evaluate_answers._normalized_financial_numbers

    assert normalize("$14,212 million and $10,678 million in 2025") == {"14212", "10678"}
    assert normalize(
        "$14.212 billion and $10.678 billion for the year ended December 31, 2025"
    ) == {"14212", "10678"}
    assert normalize("$3,794 million") == normalize("$3.794 billion")


def test_answer_evaluation_can_resume_after_a_checkpoint(tmp_path, monkeypatch) -> None:
    cases = [
        {"case_id": "one", "question": "Q1?"},
        {"case_id": "two", "question": "Q2?"},
    ]
    documents = {
        "report": {
            "document_id": "report",
            "source": "report.pdf",
            "pages": [{"page_number": 1, "text": "Report text."}],
        }
    }
    checkpoint = tmp_path / "run.jsonl"

    def result_for(case):
        return {
            "case_id": case["case_id"],
            "outcome": "true_negative",
            "expected_answerable": False,
            "answered": False,
            "generation_error": None,
            "contains_all_gold_numeric_values": None,
            "cited_pages": [],
            "expected_evidence_pages": [],
            "citation_matches_expected_evidence": False,
        }

    def interrupted(case, _documents):
        if case["case_id"] == "two":
            raise RuntimeError("simulated interruption")
        return result_for(case)

    monkeypatch.setattr(evaluate_answers, "evaluate_case", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluate_answers.evaluate_answers(
            cases, documents, "test-model", checkpoint_path=checkpoint
        )

    resumed_cases = []
    monkeypatch.setattr(
        evaluate_answers,
        "evaluate_case",
        lambda case, _documents: resumed_cases.append(case["case_id"]) or result_for(case),
    )
    report = evaluate_answers.evaluate_answers(
        cases,
        documents,
        "test-model",
        checkpoint_path=checkpoint,
        resume=True,
    )

    assert resumed_cases == ["two"]
    assert report["case_count"] == 2
    assert [result["case_id"] for result in report["results"]] == ["one", "two"]
