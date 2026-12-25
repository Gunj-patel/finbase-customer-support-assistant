
import re
import chromadb

from rank_bm25 import BM25Okapi
from app.services.embeddings import generate_query_embedding


def tokenize(text: str) -> list[str]:
    """
    Tokenize text while preserving useful financial numbers.
    Example: ₹1,00,000 remains a searchable token.
    """
    return re.findall(
        r"[a-z0-9]+(?:[.,][a-z0-9]+)*",
        text.lower()
    )


def reciprocal_rank_fusion(
    dense_results: list[dict],
    lexical_results: list[dict],
    k: int = 60
) -> list[dict]:
    """
    Combine dense and BM25 rankings using Reciprocal Rank Fusion.
    """

    combined = {}

    for rank, chunk in enumerate(dense_results, start=1):
        chunk_id = chunk["id"]

        combined[chunk_id] = {
            **chunk,
            "retrieval_score": 1 / (k + rank)
        }

    for rank, chunk in enumerate(lexical_results, start=1):
        chunk_id = chunk["id"]

        if chunk_id not in combined:
            combined[chunk_id] = {
                **chunk,
                "retrieval_score": 0
            }

        combined[chunk_id]["retrieval_score"] += (
            1 / (k + rank)
        )

    return sorted(
        combined.values(),
        key=lambda chunk: chunk["retrieval_score"],
        reverse=True
    )


def retrieve_relevant_chunks(
    question: str,
    persist_directory: str,
    top_k: int = 4
) -> list[dict]:
    """
    Retrieve relevant chunks using hybrid retrieval:
    Dense vector search + BM25 keyword search + RRF.
    """

    # 1. Validate input
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    question = question.strip()

    # 2. Connect to ChromaDB
    client = chromadb.PersistentClient(
        path=persist_directory
    )

    collection = client.get_collection(
        name="finbase_knowledge"
    )

    total_records = collection.count()

    if total_records == 0:
        return []

    # 3. Load all indexed documents for BM25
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

    # 4. Dense retrieval using MiniLM + ChromaDB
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

    result_ids = dense_response["ids"][0] or []
    result_documents = dense_response["documents"][0] or []
    result_metadatas = dense_response["metadatas"][0] or []
    result_distances = dense_response["distances"][0] or []

    for chunk_id, content, metadata, distance in zip(
        result_ids,
        result_documents,
        result_metadatas,
        result_distances
    ):
        if content and metadata:
            dense_results.append({
                "id": chunk_id,
                "content": content,
                "metadata": metadata,
                "distance": distance
            })

    # 5. BM25 lexical retrieval
    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in valid_chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_question = tokenize(question)

    bm25_scores = bm25.get_scores(tokenized_question)

    # Only retain chunks with an actual keyword match.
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

    # 6. Combine rankings using RRF
    combined_results = reciprocal_rank_fusion(
        dense_results,
        lexical_results
    )

    # 7. Return the final top-K chunks
    return [
        {
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "distance": chunk["distance"],
            "retrieval_score": chunk["retrieval_score"],
            "bm25_score": chunk.get("bm25_score")
        }
        for chunk in combined_results[:top_k]
    ]
