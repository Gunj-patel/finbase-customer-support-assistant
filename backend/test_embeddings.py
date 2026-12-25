
from pathlib import Path

from app.services.document_loader import load_documents
from app.services.chunking import create_chunks
from app.services.embeddings import (
    generate_embeddings,
    generate_query_embedding
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# Step 1: Load PDFs
documents = load_documents(str(DATA_DIR))

# Step 2: Create chunks
chunks = create_chunks(documents)

# Step 3: Generate embeddings for a small sample
sample_chunks = chunks[:5]

embedded_chunks = generate_embeddings(sample_chunks)

print("\n========== EMBEDDING RESULTS ==========")

print("Sample chunks:", len(embedded_chunks))

first_embedding = embedded_chunks[0]["embedding"]

print("Vector dimensions:", len(first_embedding))
print("First 10 vector values:", first_embedding[:10])

print("\nSource:", embedded_chunks[0]["metadata"]["source"])
print("Page:", embedded_chunks[0]["metadata"]["page"])

# Step 4: Test customer question embedding
question = "What is the interest rate for senior citizens?"

query_vector = generate_query_embedding(question)

print("\n========== QUERY EMBEDDING ==========")

print("Question:", question)
print("Query vector dimensions:", len(query_vector))

print("\nEmbedding test completed successfully!")
