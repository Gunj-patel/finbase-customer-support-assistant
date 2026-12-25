
from pathlib import Path

from app.services.document_loader import load_documents
from app.services.chunking import create_chunks

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Step 1: Extract text from PDFs
documents = load_documents(str(DATA_DIR))

# Step 2: Convert extracted pages into chunks
chunks = create_chunks(documents)

print("\n========== CHUNKING RESULTS ==========")

print(f"Total pages: {len(documents)}")
print(f"Total chunks: {len(chunks)}")

print("\n========== FIRST 5 CHUNKS ==========")

for index, chunk in enumerate(chunks[:5]):

    print(f"\nChunk {index + 1}")

    print("Source:", chunk["metadata"]["source"])
    print("Page:", chunk["metadata"]["page"])
    print("Chunk index:", chunk["metadata"]["chunk_index"])
    print("Characters:", len(chunk["page_content"]))

    print("Text preview:")
    print(chunk["page_content"][:300])

print("\n========== CHUNKING COMPLETED ==========")