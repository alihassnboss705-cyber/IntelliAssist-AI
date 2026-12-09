import pytest

from rag_evaluation import calculate_retrieval_metrics


def test_calculate_retrieval_metrics():
    results = calculate_retrieval_metrics(
        retrieved_ids=["A", "B", "C"],
        relevant_ids=["A", "B", "D"]
    )

    assert results["precision"] == pytest.approx(2 / 3)
    assert results["recall"] == pytest.approx(2 / 3)
    assert results["f1_score"] == pytest.approx(2 / 3)
    assert results["true_positives"] == 2


def test_perfect_retrieval():
    results = calculate_retrieval_metrics(
        retrieved_ids=["A", "B"],
        relevant_ids=["A", "B"]
    )

    assert results["precision"] == 1.0
    assert results["recall"] == 1.0
    assert results["f1_score"] == 1.0


def test_empty_retrieval():
    results = calculate_retrieval_metrics(
        retrieved_ids=[],
        relevant_ids=["A", "B"]
    )

    assert results["precision"] == 0.0
    assert results["recall"] == 0.0
    assert results["f1_score"] == 0.0


def test_no_relevant_chunks():
    results = calculate_retrieval_metrics(
        retrieved_ids=["A", "B"],
        relevant_ids=[]
    )

    assert results["precision"] == 0.0
    assert results["recall"] == 0.0
    assert results["f1_score"] == 0.0


def test_unsupported_rejection_metrics():
    from rag_evaluation import calculate_unsupported_metrics

    results = calculate_unsupported_metrics(5, 1)

    assert results["correctly_rejected"] == 4
    assert results["rejection_rate"] == 0.8
    assert results["false_positive_rate"] == 0.2


def test_all_unsupported_questions_rejected():
    from rag_evaluation import calculate_unsupported_metrics

    results = calculate_unsupported_metrics(5, 0)

    assert results["rejection_rate"] == 1.0
    assert results["false_positive_rate"] == 0.0


def test_no_unsupported_questions():
    from rag_evaluation import calculate_unsupported_metrics

    results = calculate_unsupported_metrics(0, 0)

    assert results["rejection_rate"] == 0.0
    assert results["false_positive_rate"] == 0.0


def test_save_evaluation_report(tmp_path):
    import json
    from rag_evaluation import save_evaluation_report

    report = {"unsupported_questions": 5}
    output = tmp_path / "report.json"

    result = save_evaluation_report(report, str(output))

    assert result == str(output)

    saved_report = json.loads(output.read_text())
    assert saved_report["unsupported_questions"] == 5
    assert "generated_at" in saved_report
