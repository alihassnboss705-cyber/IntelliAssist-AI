import pytest
from rag_utils import (
    chunk_text,
    cosine_similarity,
    retrieve_relevant_chunks,
    chunk_text_with_metadata,
)


def test_chunk_text_empty_input():
    assert chunk_text("") == []


def test_chunk_text_splits_into_chunks():
    words = [f"word{i}" for i in range(1000)]
    chunks = chunk_text(" ".join(words))

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 500
    assert len(chunks[1].split()) == 500
    assert len(chunks[2].split()) == 100


def test_chunk_text_overlap():
    words = [f"word{i}" for i in range(600)]
    chunks = chunk_text(" ".join(words))

    first_chunk = chunks[0].split()
    second_chunk = chunks[1].split()

    assert first_chunk[-50:] == second_chunk[:50]


def test_cosine_similarity_identical_vectors():
    result = cosine_similarity([1, 0, 1], [1, 0, 1])
    assert result == pytest.approx(1.0)


def test_cosine_similarity_opposite_vectors():
    result = cosine_similarity([1, 0], [-1, 0])
    assert result == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector():
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_cosine_similarity_different_lengths():
    assert cosine_similarity([1, 2], [1, 2, 3]) == 0.0


def test_retrieval_threshold_and_top_k(monkeypatch):
    import rag_utils

    monkeypatch.setattr(
        rag_utils,
        "create_embedding",
        lambda client, query, task_type: [1, 0]
    )

    documents = {
        "test.pdf": {
            "chunks": ["high", "medium", "low", "also high"],
            "embeddings": [
                [1, 0],
                [0.8, 0.6],
                [0, 1],
                [0.99, 0.01],
            ],
        }
    }

    results = retrieve_relevant_chunks(
        None,
        "test query",
        documents,
        top_k=2,
        threshold=0.60,
    )

    assert len(results) == 2
    assert results[0][2] == "high"
    assert results[1][2] == "also high"
    assert all(score >= 0.60 for score, _, _ in results)


def test_retrieval_rejects_below_threshold(monkeypatch):
    import rag_utils

    monkeypatch.setattr(
        rag_utils,
        "create_embedding",
        lambda client, query, task_type: [1, 0]
    )

    documents = {
        "test.pdf": {
            "chunks": ["irrelevant"],
            "embeddings": [[0, 1]],
        }
    }

    results = retrieve_relevant_chunks(
        None,
        "unknown query",
        documents,
        threshold=0.60,
    )

    assert results == []


def test_chunk_text_rejects_invalid_settings():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0)

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=-1)


def test_chunk_text_with_metadata_tracks_pages():
    chunks = chunk_text_with_metadata([
        "First page content",
        "Second page content"
    ])

    assert len(chunks) == 2
    assert chunks[0]["text"] == "First page content"
    assert chunks[0]["page"] == 1
    assert chunks[1]["text"] == "Second page content"
    assert chunks[1]["page"] == 2
    assert chunks[0]["chunk_index"] == 0
    assert chunks[1]["chunk_index"] == 1


def test_metadata_chunks_preserve_overlap_within_page():
    words = [f"word{i}" for i in range(600)]

    chunks = chunk_text_with_metadata([" ".join(words)])

    assert len(chunks) == 2
    assert len(chunks[0]["text"].split()) == 500
    assert len(chunks[1]["text"].split()) == 150

    first_words = chunks[0]["text"].split()
    second_words = chunks[1]["text"].split()

    assert first_words[-50:] == second_words[:50]
    assert all(chunk["page"] == 1 for chunk in chunks)


def test_retrieval_preserves_page_metadata(monkeypatch):
    import rag_utils

    monkeypatch.setattr(
        rag_utils,
        "create_embedding",
        lambda client, query, task_type: [1, 0]
    )

    metadata_chunk = {
        "text": "Important content",
        "page": 4,
        "chunk_index": 2
    }

    documents = {
        "lecture.pdf": {
            "chunks": [metadata_chunk],
            "embeddings": [[1, 0]]
        }
    }

    results = retrieve_relevant_chunks(
        None,
        "test query",
        documents
    )

    assert len(results) == 1
    assert results[0][1] == "lecture.pdf"
    assert results[0][2] == metadata_chunk
    assert results[0][2]["page"] == 4


def test_retrieval_rejects_chunk_embedding_mismatch(monkeypatch):
    import rag_utils

    monkeypatch.setattr(
        rag_utils,
        "create_embedding",
        lambda client, query, task_type: [1, 0]
    )

    documents = {
        "test.pdf": {
            "chunks": ["chunk one", "chunk two"],
            "embeddings": [[1, 0]]
        }
    }

    with pytest.raises(ValueError, match="Chunk/embedding count mismatch"):
        retrieve_relevant_chunks(
            None,
            "test query",
            documents
        )


def test_document_query_detects_cv_question():
    from rag_utils import is_document_query
    assert is_document_query("What skills are mentioned in my CV?")


def test_document_query_detects_uploaded_pdf():
    from rag_utils import is_document_query
    assert is_document_query("Summarize the uploaded PDF")


def test_document_query_rejects_general_question():
    from rag_utils import is_document_query
    assert not is_document_query("What is Machine Learning?")


def test_document_query_rejects_calculator_question():
    from rag_utils import is_document_query
    assert not is_document_query("Calculate 125 times 48")


def test_document_query_detects_document_follow_up():
    from rag_utils import is_document_query
    history = [
        {"role": "user", "content": "What technical skills are mentioned in my CV?"}
    ]
    assert is_document_query("What about databases?", history)


def test_document_query_rejects_unrelated_follow_up():
    from rag_utils import is_document_query
    history = [
        {"role": "user", "content": "What is Machine Learning?"}
    ]
    assert not is_document_query("What about databases?", history)
