from google.genai import types
import re
import time


def create_embedding(client, text, task_type="RETRIEVAL_DOCUMENT"):
    """Convert text into a Gemini embedding vector."""

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return response.embeddings[0].values


def create_embeddings(
    client,
    texts,
    task_type="RETRIEVAL_DOCUMENT",
    batch_size=20,
    max_retries=5
):
    """Generate embeddings in batches with quota-aware retries."""

    if not texts:
        return []

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    all_embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        for attempt in range(max_retries + 1):
            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type
                    )
                )

                batch_embeddings = [
                    embedding.values
                    for embedding in response.embeddings
                ]

                if len(batch_embeddings) != len(batch):
                    raise ValueError(
                        "Gemini returned an unexpected number of embeddings."
                    )

                all_embeddings.extend(batch_embeddings)
                break

            except Exception as error:
                error_text = str(error).lower()

                is_quota_error = any(
                    marker in error_text
                    for marker in (
                        "429",
                        "resource_exhausted",
                        "rate limit",
                        "quota exceeded"
                    )
                )

                if not is_quota_error or attempt >= max_retries:
                    raise

                retry_match = re.search(
                    r"retry in ([0-9.]+)s",
                    error_text
                )

                delay = (
                    float(retry_match.group(1))
                    if retry_match
                    else min(10 * (2 ** attempt), 120)
                )

                time.sleep(delay + 1)

    return all_embeddings


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two embedding vectors."""

    if len(vector_a) != len(vector_b):
        return 0.0

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = sum(a * a for a in vector_a) ** 0.5
    norm_b = sum(b * b for b in vector_b) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def retrieve_relevant_chunks(
    client, query, documents, top_k=5, threshold=0.60
):
    """Hybrid retrieval using semantic similarity and keyword matching."""

    if not documents or top_k <= 0:
        return []

    query_embedding = create_embedding(
        client,
        query,
        task_type="RETRIEVAL_QUERY"
    )

    stopwords = {
        "what", "who", "when", "where", "why", "how",
        "is", "are", "was", "were", "the", "a", "an",
        "of", "in", "on", "at", "to", "for", "from",
        "and", "or", "does", "do", "did", "that",
        "this", "which", "with", "by", "be", "has",
        "have", "had", "tell", "me", "about"
    }

    query_terms = {
        term.lower()
        for term in re.findall(r"[A-Za-z0-9]+", query)
        if term.lower() not in stopwords and len(term) > 1
    }

    matches = []

    for filename, document in documents.items():
        chunks = document.get("chunks", [])
        embeddings = document.get("embeddings", [])

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk/embedding count mismatch in {filename}: "
                f"{len(chunks)} chunks, {len(embeddings)} embeddings."
            )

        for chunk, embedding in zip(chunks, embeddings):
            text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)

            semantic_score = cosine_similarity(
                query_embedding, embedding
            )

            chunk_terms = {
                term.lower()
                for term in re.findall(r"[A-Za-z0-9]+", text)
            }

            matched_terms = query_terms.intersection(chunk_terms)

            keyword_score = (
                len(matched_terms) / len(query_terms)
                if query_terms else 0.0
            )

            combined_score = min(
                1.0,
                semantic_score + (0.15 * keyword_score)
            )

            if combined_score >= threshold:
                matches.append((combined_score, filename, chunk))

    matches.sort(key=lambda item: item[0], reverse=True)

    return matches[:top_k]

def chunk_text(text, chunk_size=500, overlap=50):
    """Split document text into overlapping word chunks."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    words = text.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])

        if chunk:
            chunks.append(chunk)

    return chunks


def chunk_text_with_metadata(pages, chunk_size=500, overlap=50):
    """Create page-aware chunks while preserving source page metadata."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    chunks = []
    step = chunk_size - overlap

    for page_number, page_text in enumerate(pages, start=1):
        words = page_text.split()

        for start in range(0, len(words), step):
            chunk_words = words[start:start + chunk_size]

            if not chunk_words:
                continue

            chunks.append({
                "text": " ".join(chunk_words),
                "page": page_number,
                "chunk_index": len(chunks)
            })

    return chunks


import re


def is_document_query(query, conversation_history=None):
    """Check whether the current question needs uploaded-document retrieval."""

    if not query:
        return False

    query = query.lower().strip()

    document_patterns = [
        r"\b(cv|resume|document|pdf)\b",
        r"\b(uploaded|attached)\s+files?\b",
        r"\b(my|the|this)\s+file\b",
        r"\baccording to\b",
        r"\bfrom my (file|document|cv|resume)\b",
    ]

    if any(re.search(pattern, query) for pattern in document_patterns):
        return True

    follow_up_patterns = [
        r"^what about\b",
        r"^how about\b",
        r"^and\b",
        r"^also\b",
        r"^tell me more\b",
        r"^what else\b",
        r"^which ones?\b",
    ]

    is_follow_up = any(
        re.search(pattern, query)
        for pattern in follow_up_patterns
    )

    if not is_follow_up or not conversation_history:
        return False

    previous_user_messages = [
        message.get("content", "").lower()
        for message in conversation_history
        if message.get("role") == "user"
    ]

    if not previous_user_messages:
        return False

    previous_query = previous_user_messages[-1]

    return any(
        re.search(pattern, previous_query)
        for pattern in document_patterns
    )
