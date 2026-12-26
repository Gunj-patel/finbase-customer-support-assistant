
import re
import chromadb

from rank_bm25 import BM25Okapi

from app.services.embeddings import generate_query_embedding


# Cache the BM25 index and document corpus once per process.
_cached_path = None
_cached_chunks = None
_cached_bm25 = None


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving useful financial numbers."""
    return re.findall(
        r"[a-z0-9]+(?:[.,][a-z0-9]+)*",
        text.lower()
    )


def get_cached_bm25(persist_directory: str):
    """
    Load the document corpus and build BM25 only once
    during the lifetime of this Python process.
    """
    global _cached_path, _cached_chunks, _cached_bm25

    if (
        _cached_bm25 is not None
        and _cached_path == persist_directory
    ):
        return _cached_chunks, _cached_bm25

    print("Building BM25 index...")

    client = chromadb.PersistentClient(
        path=persist_directory
    )

    collection = client.get_collection(
        name="finbase_knowledge"
    )

    corpus = collection.get(
        include=["documents", "metadatas"]
    )

    documents = corpus["documents"] or []
    metadatas = corpus["metadatas"] or []
    ids = corpus["ids"] or []

    valid_chunks = []

    for chunk_id, content, metadata in zip(
        ids, documents, metadatas
    ):
        if content and metadata:
            valid_chunks.append({
                "id": chunk_id,
                "content": content,
                "metadata": metadata,
                "distance": None
            })

    if not valid_chunks:
        return [], None

    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in valid_chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    _cached_path = persist_directory
    _cached_chunks = valid_chunks
    _cached_bm25 = bm25

    print(
        f"BM25 index ready: {len(valid_chunks)} chunks."
    )

    return _cached_chunks, _cached_bm25


def get_query_context(question: str) -> set[str]:
    """Identify important product/account context in a question."""

    question = question.lower()

    context_groups = {
        "savings": {
            "savings", "saving", "deposit account"
        },
        "credit_card": {
            "credit card", "cardholder", "credit-card"
        },
        "fixed_deposit": {
            "fd", "fixed deposit", "fixed deposits"
        },
        "loan": {
            "loan", "emi", "borrower", "foreclosure"
        }
    }

    return {
        context
        for context, terms in context_groups.items()
        if any(term in question for term in terms)
    }


def chunk_matches_context(
    chunk: dict,
    query_context: set[str]
) -> bool:
    """Check whether a chunk matches the product context."""

    if not query_context:
        return True

    content = chunk["content"].lower()

    context_terms = {
        "savings": [
            "savings account",
            "savings accounts",
            "savings"
        ],
        "credit_card": [
            "credit card",
            "credit-card",
            "cardholder"
        ],
        "fixed_deposit": [
            "fixed deposit",
            "fixed deposits",
            "fd"
        ],
        "loan": [
            "loan",
            "emi",
            "borrower"
        ]
    }

    return any(
        term in content
        for context in query_context
        for term in context_terms[context]
    )


def reciprocal_rank_fusion(
    dense_results: list[dict],
    lexical_results: list[dict],
    k: int = 60
) -> list[dict]:
    """Combine dense and BM25 rankings using RRF."""

    combined = {}

    for rank, chunk in enumerate(dense_results, start=1):
        chunk_id = chunk["id"]

        combined[chunk_id] = {
            **chunk,
            "retrieval_score": 1 / (k + rank),
            "dense_rank": rank,
            "bm25_rank": None,
            "bm25_score": None
        }

    for rank, chunk in enumerate(lexical_results, start=1):
        chunk_id = chunk["id"]

        if chunk_id not in combined:
            combined[chunk_id] = {
                **chunk,
                "retrieval_score": 0,
                "dense_rank": None,
                "bm25_rank": rank,
                "bm25_score": chunk.get("bm25_score")
            }
        else:
            combined[chunk_id]["bm25_rank"] = rank
            combined[chunk_id]["bm25_score"] = (
                chunk.get("bm25_score")
            )

        combined[chunk_id]["retrieval_score"] += (
            1 / (k + rank)
        )

    return sorted(
        combined.values(),
        key=lambda chunk: chunk["retrieval_score"],
        reverse=True
    )


def rerank_chunks(
    question: str,
    chunks: list[dict]
) -> list[dict]:
    """
    Lightweight second-stage reranking.

    Combines the original RRF score with query-term
    coverage and exact phrase matching.
    """

    if not chunks:
        return []

    query_tokens = set(tokenize(question))

    if not query_tokens:
        return chunks

    max_rrf_score = max(
        chunk.get("retrieval_score", 0)
        for chunk in chunks
    ) or 1

    for chunk in chunks:
        content = chunk["content"].lower()
        content_tokens = set(tokenize(content))

        matched_terms = query_tokens.intersection(
            content_tokens
        )

        term_coverage = (
            len(matched_terms) / len(query_tokens)
        )

        phrase_match = (
            1.0
            if question.lower().strip() in content
            else 0.0
        )

        normalized_rrf = (
            chunk.get("retrieval_score", 0) / max_rrf_score
        )

        chunk["rerank_score"] = (
            0.50 * normalized_rrf
            + 0.40 * term_coverage
            + 0.10 * phrase_match
        )

    return sorted(
        chunks,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )


def retrieve_relevant_chunks(
    question: str,
    persist_directory: str,
    top_k: int = 4
) -> list[dict]:
    """
    Memory-optimized hybrid retrieval:

    1. Dense vector retrieval
    2. BM25 lexical retrieval
    3. Reciprocal Rank Fusion
    4. Lightweight reranking
    5. Product-context filtering
    6. Duplicate-page suppression
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    question = question.strip()

    client = chromadb.PersistentClient(
        path=persist_directory
    )

    collection = client.get_collection(
        name="finbase_knowledge"
    )

    total_records = collection.count()

    if total_records == 0:
        return []

    # Load cached BM25 index.
    valid_chunks, bm25 = get_cached_bm25(
        persist_directory
    )

    if not valid_chunks or bm25 is None:
        return []

    # 1. Dense vector retrieval.
    query_embedding = generate_query_embedding(question)

    fetch_k = min(
        max(top_k * 8, 30),
        total_records
    )

    dense_response = collection.query(
        query_embeddings=[query_embedding],
        n_results=fetch_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    dense_results = []

    for chunk_id, content, metadata, distance in zip(
        dense_response["ids"][0] or [],
        dense_response["documents"][0] or [],
        dense_response["metadatas"][0] or [],
        dense_response["distances"][0] or []
    ):
        if content and metadata:
            dense_results.append({
                "id": chunk_id,
                "content": content,
                "metadata": metadata,
                "distance": distance
            })

    # 2. BM25 lexical retrieval.
    tokenized_question = tokenize(question)

    bm25_scores = bm25.get_scores(
        tokenized_question
    )

    lexical_indices = [
        index
        for index, score in enumerate(bm25_scores)
        if score > 0
    ]

    lexical_indices.sort(
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    lexical_results = []

    for index in lexical_indices[:fetch_k]:
        chunk = valid_chunks[index].copy()

        chunk["bm25_score"] = float(
            bm25_scores[index]
        )

        lexical_results.append(chunk)

    # 3. Reciprocal Rank Fusion.
    combined_results = reciprocal_rank_fusion(
        dense_results,
        lexical_results
    )

    # 4. Lightweight second-stage reranking.
    combined_results = rerank_chunks(
        question,
        combined_results
    )

    # 5. Product-context filtering.
    query_context = get_query_context(question)

    if query_context:
        matching_results = [
            chunk
            for chunk in combined_results
            if chunk_matches_context(
                chunk,
                query_context
            )
        ]

        if matching_results:
            combined_results = matching_results

    # 6. Duplicate-page suppression.
    selected = []
    selected_pages = set()

    for chunk in combined_results:
        metadata = chunk["metadata"]

        page_key = (
            metadata.get("source"),
            metadata.get("page")
        )

        if page_key in selected_pages:
            continue

        selected.append(chunk)
        selected_pages.add(page_key)

        if len(selected) == top_k:
            break

    # Fill remaining slots if necessary.
    if len(selected) < top_k:
        selected_ids = {
            chunk["id"]
            for chunk in selected
        }

        for chunk in combined_results:
            if chunk["id"] in selected_ids:
                continue

            selected.append(chunk)
            selected_ids.add(chunk["id"])

            if len(selected) == top_k:
                break

    return [
        {
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "distance": chunk.get("distance"),
            "retrieval_score": chunk["retrieval_score"],
            "bm25_score": chunk.get("bm25_score"),
            "rerank_score": chunk.get("rerank_score")
        }
        for chunk in selected
    ]
