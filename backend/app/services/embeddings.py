
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# Load the model once when this module is imported.
model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks: list[dict]) -> list[dict]:
    """
    Generate an embedding vector for every text chunk.
    """

    if not chunks:
        return []

    texts = [
        chunk["page_content"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = []

    for chunk, embedding in zip(chunks, embeddings):

        results.append({
            "page_content": chunk["page_content"],
            "metadata": chunk["metadata"],
            "embedding": embedding.tolist()
        })

    return results


def generate_query_embedding(question: str) -> list[float]:
    """
    Generate an embedding for a customer question.
    """

    embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.tolist()
