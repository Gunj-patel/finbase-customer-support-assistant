
import re
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.services.embeddings import generate_query_embedding


# Cross-encoder configuration
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 40
MIN_RERANK_SCORE = 1.0

# Load the model only once per Python process.
_reranker = None


def get_reranker():
    global _reranker

    if _reranker is None:
        print("Loading Cross-Encoder reranker...")
        _reranker = CrossEncoder(RERANKER_MODEL)
        print("Cross-Encoder reranker loaded.")

    return _reranker


def tokenize(text: str) -> list[str]:
    """
    Tokenize text while preserving useful financial numbers.
    """
    return re.findall(
        r"[a-z0-9]+(?:[.,][a-z0-9]+)*",
        text.lower()
    )


def get_query_context(question: str) -> set[str]:
    """
    Identify important product/account context in a question.
    """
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
    """
    Check whether a chunk matches the product context
    explicitly mentioned in the question.
    """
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
    """
    Combine dense and BM25 rankings using
    Reciprocal Rank Fusion.
    """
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
    candidates: list[dict]
) -> list[dict]:
    """
    Rerank retrieved chunks using a Cross-Encoder.

    The model evaluates each question and chunk together
    to estimate their relevance.
    """
    if not candidates:
        return []

    reranker = get_reranker()

    pairs = [
        (question, chunk["content"])
        for chunk in candidates
    ]

    scores = reranker.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    for chunk, score in zip(candidates, scores):
        chunk["rerank_score"] = float(score)

    return sorted(
        candidates,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )


def retrieve_relevant_chunks(
    question: str,
    persist_directory: str,
    top_k: int = 4
) -> list[dict]:
    """
    Hybrid retrieval pipeline:

    1. Dense vector retrieval
    2. BM25 lexical retrieval
    3. Reciprocal Rank Fusion
    4. Product-context filtering
    5. Cross-Encoder reranking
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
        return []

    # 1. Dense vector retrieval
    query_embedding = generate_query_embedding(question)

    fetch_k = min(
        max(top_k * 8, 30),
        total_records
    )

    dense_response = collection.query(
        query_embeddings=[query_embedding],
        n_results=fetch_k,
        include=["documents", "metadatas", "distances"]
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

    # 2. BM25 lexical retrieval
    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in valid_chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_question = tokenize(question)
    bm25_scores = bm25.get_scores(tokenized_question)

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
        chunk["bm25_score"] = float(bm25_scores[index])
        lexical_results.append(chunk)

    # 3. Reciprocal Rank Fusion
    combined_results = reciprocal_rank_fusion(
        dense_results,
        lexical_results
    )

    # 4. Product-context filtering
    query_context = get_query_context(question)

    if query_context:
        matching_results = [
            chunk
            for chunk in combined_results
            if chunk_matches_context(chunk, query_context)
        ]

        if matching_results:
            combined_results = matching_results

    # 5. Select candidates for Cross-Encoder reranking
    rerank_candidates = combined_results[:RERANK_CANDIDATES]

    reranked_results = rerank_chunks(
        question,
        rerank_candidates
    )
    # 6. Remove chunks below the minimum relevance threshold.
    reranked_results = [
    chunk
    for chunk in reranked_results
    if chunk["rerank_score"] >= MIN_RERANK_SCORE
]

    # 6. Suppress repeated chunks from the same source and page
    selected = []
    selected_pages = set()

    for chunk in reranked_results:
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

    # Fill remaining slots if duplicate suppression leaves
    # fewer than top_k results.
    if len(selected) < top_k:
        selected_ids = {
            chunk["id"]
            for chunk in selected
        }

        for chunk in reranked_results:
            if chunk["id"] not in selected_ids:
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
