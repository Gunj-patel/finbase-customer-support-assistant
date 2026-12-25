
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.retriever import retrieve_relevant_chunks

VECTOR_STORE_DIR = BACKEND_DIR / "vector_store"

test_questions = {
    3: "What happens if a customer closes an FD prematurely?",
    16: "What fee does FinBase charge for cash withdrawals from a savings account at an ATM after the free monthly withdrawal allowance is exhausted?",
    25: "What is the date of birth of FinBase's CEO?"
}

for question_id, question in test_questions.items():

    print("\n" + "=" * 80)
    print(f"QUESTION {question_id}: {question}")
    print("=" * 80)

    chunks = retrieve_relevant_chunks(
        question=question,
        persist_directory=str(VECTOR_STORE_DIR),
        top_k=10
    )

    for rank, chunk in enumerate(chunks, start=1):
        print(f"\n--- RESULT {rank} ---")
        print("Source:", chunk["metadata"].get("source"))
        print("Page:", chunk["metadata"].get("page"))

        distance = chunk.get("distance")
        print(
            "Vector Distance:",
            round(distance, 4) if distance is not None else "BM25-only"
        )

        retrieval_score = chunk.get("retrieval_score")
        print(
            "RRF Score:",
            round(retrieval_score, 6)
            if retrieval_score is not None else "N/A"
        )

        bm25_score = chunk.get("bm25_score")
        print(
            "BM25 Score:",
            round(bm25_score, 4)
            if bm25_score is not None else "N/A"
        )

        rerank_score = chunk.get("rerank_score")
        print(
            "Cross-Encoder Score:",
            round(rerank_score, 4)
            if rerank_score is not None else "N/A"
        )

        print("Content:")
        print(chunk["content"][:1000])
        print("-" * 60)
