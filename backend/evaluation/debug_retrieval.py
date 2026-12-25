
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.retriever import retrieve_relevant_chunks

VECTOR_STORE_DIR = BACKEND_DIR / "vector_store"

test_questions = {
    3: "What happens if a customer closes an FD prematurely?",
    5: "What is the standard daily UPI payment limit?",
    16: "What fee does FinBase charge for cash withdrawals from a savings account at an ATM after the free monthly withdrawal allowance is exhausted?",
    22: "What are the monthly and annual credit limits for a Minimum KYC account?"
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
        print("Distance:", round(chunk["distance"], 4))
        print("Content:")
        print(chunk["content"][:1200])
        print("-" * 60)
