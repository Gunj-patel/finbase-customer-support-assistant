
from pathlib import Path

from app.services.document_loader import load_documents
from app.services.chunking import create_chunks
from app.services.embeddings import generate_embeddings
from app.services.vector_store import store_embeddings


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


print("\n========== STEP 1: LOAD PDFS ==========")

documents = load_documents(str(DATA_DIR))

print(f"Pages extracted: {len(documents)}")


print("\n========== STEP 2: CREATE CHUNKS ==========")

chunks = create_chunks(documents)

print(f"Chunks created: {len(chunks)}")


print("\n========== STEP 3: GENERATE EMBEDDINGS ==========")

embedded_chunks = generate_embeddings(chunks)

print(f"Embeddings generated: {len(embedded_chunks)}")


print("\n========== STEP 4: STORE IN CHROMADB ==========")

collection = store_embeddings(
    embedded_chunks=embedded_chunks,
    persist_directory=str(VECTOR_STORE_DIR)
)

print(f"Collection name: {collection.name}")
print(f"Total stored records: {collection.count()}")


print("\n========== STEP 5: VERIFY DATABASE ==========")

sample = collection.get(
    limit=3,
    include=["documents", "metadatas"]
)

for index in range(len(sample["ids"])):
    print(f"\nRecord {index + 1}")
    print("ID:", sample["ids"][index])
    print("Metadata:", sample["metadatas"][index])
    print("Text:", sample["documents"][index][:200])


print("\nVector database creation completed!")
