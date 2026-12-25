
from pathlib import Path

from app.services.retriever import retrieve_relevant_chunks
from app.services.answer_generator import generate_answer


BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

question = (
    "What additional interest rate is offered to senior citizens on fixed deposits?"
)

print("\n========== USER QUESTION ==========")
print(question)

print("\n========== RETRIEVING DOCUMENTS ==========")

retrieved_chunks = retrieve_relevant_chunks(
    question=question,
    persist_directory=str(VECTOR_STORE_DIR),
    top_k=4
)

print(f"Retrieved chunks: {len(retrieved_chunks)}")
print("\n========== RETRIEVAL DISTANCES ==========")

for index, chunk in enumerate(retrieved_chunks, start=1):
    print(
        f"Result {index}: "
        f"Distance = {chunk['distance']:.4f}, "
        f"Source = {chunk['metadata']['source']}, "
        f"Page = {chunk['metadata']['page']}"
    )
print("\n========== GENERATING GEMINI ANSWER ==========")

result = generate_answer(
    question=question,
    retrieved_chunks=retrieved_chunks
)

print("\n========== FINAL ANSWER ==========")
print(result["answer"])

print("\n========== SOURCES ==========")

for source in result["sources"]:
    print(
        f"[Source {source['source_id']}] "
        f"{source['document']} - Page {source['page']}"
    )
