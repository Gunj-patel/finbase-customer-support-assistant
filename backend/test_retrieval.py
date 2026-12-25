
from pathlib import Path
from app.services.retriever import retrieve_relevant_chunks

BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

question = "What additional interest rate is offered to senior citizens on fixed deposits?"

print("\n========== USER QUESTION ==========")
print(question)

print("\n========== RETRIEVED DOCUMENT CHUNKS ==========")

results = retrieve_relevant_chunks(
    question=question,
    persist_directory=str(VECTOR_STORE_DIR),
    top_k=4
)

for index, result in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print("Source:", result["metadata"]["source"])
    print("Page:", result["metadata"]["page"])
    print("Chunk:", result["metadata"]["chunk_index"])
    print("Distance:", round(result["distance"], 4))
    print("Content:")
    print(result["content"])