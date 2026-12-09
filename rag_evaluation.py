def calculate_retrieval_metrics(retrieved_ids, relevant_ids):
    """Calculate Precision, Recall and F1 for retrieved chunk IDs."""

    retrieved = set(retrieved_ids)
    relevant = set(relevant_ids)

    true_positives = len(retrieved & relevant)

    precision = (
        true_positives / len(retrieved)
        if retrieved else 0.0
    )

    recall = (
        true_positives / len(relevant)
        if relevant else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "true_positives": true_positives,
        "retrieved_count": len(retrieved),
        "relevant_count": len(relevant),
    }


def evaluate_retrieval_dataset(
    client, documents, dataset, top_k=3, threshold=0.60
):
    """Evaluate retrieval against manually labelled chunk IDs."""

    if not documents:
        raise ValueError("Documents cannot be empty for RAG evaluation.")

    if not dataset:
        raise ValueError("Evaluation dataset cannot be empty.")

    from rag_utils import retrieve_relevant_chunks

    total_tp = 0
    total_retrieved = 0
    total_relevant = 0

    unsupported_count = 0
    unsupported_false_positives = 0
    question_results = []

    for test_case in dataset:
        results = retrieve_relevant_chunks(
            client,
            test_case["query"],
            documents,
            top_k=top_k,
            threshold=threshold,
        )

        retrieved_ids = [
            f"{filename}:{chunk.get('chunk_index')}"
            for _, filename, chunk in results
            if isinstance(chunk, dict)
        ]

        relevant_ids = [
            f"{test_case.get('filename', next(iter(documents)))}:{chunk_id}"
            for chunk_id in test_case["relevant_chunks"]
        ]

        if test_case["answerable"]:
            metrics = calculate_retrieval_metrics(
                retrieved_ids,
                relevant_ids,
            )

            total_tp += metrics["true_positives"]
            total_retrieved += metrics["retrieved_count"]
            total_relevant += metrics["relevant_count"]

            question_results.append({
                "id": test_case["id"],
                "answerable": True,
                "retrieved_ids": retrieved_ids,
                "metrics": metrics,
            })

        else:
            unsupported_count += 1
            false_positive = bool(results)

            if false_positive:
                unsupported_false_positives += 1

            question_results.append({
                "id": test_case["id"],
                "answerable": False,
                "retrieved_ids": retrieved_ids,
                "false_positive": false_positive,
            })

    precision = (
        total_tp / total_retrieved
        if total_retrieved else 0.0
    )

    recall = (
        total_tp / total_relevant
        if total_relevant else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "answerable_metrics": {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
        },
        "unsupported_metrics": calculate_unsupported_metrics(
            unsupported_count,
            unsupported_false_positives,
        ),
        "unsupported_questions": unsupported_count,
        "unsupported_false_positives": unsupported_false_positives,
        "question_results": question_results,
    }


def calculate_unsupported_metrics(unsupported_count, false_positives):
    """Measure how well unsupported questions are rejected."""

    correctly_rejected = unsupported_count - false_positives

    rejection_rate = (
        correctly_rejected / unsupported_count
        if unsupported_count else 0.0
    )

    false_positive_rate = (
        false_positives / unsupported_count
        if unsupported_count else 0.0
    )

    return {
        "correctly_rejected": correctly_rejected,
        "rejection_rate": rejection_rate,
        "false_positive_rate": false_positive_rate,
        "rejection_percentage": round(rejection_rate * 100, 2),
        "false_positive_percentage": round(false_positive_rate * 100, 2),
    }


def save_evaluation_report(report, output_file="rag_evaluation_report.json"):
    """Save RAG evaluation results as a JSON report."""

    import json
    from datetime import datetime, timezone

    report["generated_at"] = datetime.now(timezone.utc).isoformat()

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return output_file
