import json

import pytest

from scripts.evaluate_financial_extraction import (
    CLASSIFICATION_PATH,
    ROOT,
    VALIDATION_REPORTS,
    _evaluation_numbers,
    _failure_reasons,
    load_case_classification,
)


def test_extraction_classification_covers_each_labeled_numeric_case_once() -> None:
    evaluation_root = ROOT / "evaluation"
    if not any((evaluation_root / filename).is_file() for filename, _, _ in VALIDATION_REPORTS):
        pytest.skip("Optional full-text evaluation datasets are not checked out")

    required_files = [
        CLASSIFICATION_PATH,
        *(evaluation_root / filename for filename, _, _ in VALIDATION_REPORTS),
    ]
    missing_files = [str(path.relative_to(ROOT)) for path in required_files if not path.is_file()]
    if missing_files:
        pytest.fail(f"Local evaluation data is incomplete: {', '.join(missing_files)}")

    classification, _ = load_case_classification()
    expected_ids = {
        case["case_id"]
        for dataset_name, _, _ in VALIDATION_REPORTS
        for case in json.loads((ROOT / "evaluation" / dataset_name).read_text())["cases"]
        if case.get("gold_numeric_values")
    }

    assert set(classification) == expected_ids


def test_failure_reasons_separate_value_and_citation_misses() -> None:
    reasons = _failure_reasons(
        has_answer=True,
        expected={"100", "90"},
        answer_values={"100"},
        cited_pages=[4, 9],
        allowed_pages={4},
    )

    assert reasons == ["missing_or_wrong_expected_value", "citation_outside_labeled_pages"]


def test_no_positioned_table_answer_is_not_mislabeled_as_wrong_value() -> None:
    assert _failure_reasons(False, {"100"}, set(), [], {4}) == ["no_positioned_table_answer"]


def test_evaluation_keeps_four_digit_store_counts_that_look_like_years() -> None:
    assert _evaluation_numbers("1,995 stores and 1,978 stores") == {"1995", "1978"}
