
import chromadb


def store_embeddings(
    embedded_chunks: list[dict],
    persist_directory: str,
    collection_name: str = "finbase_knowledge"
):
    """
    Store text chunks, embeddings, and metadata in ChromaDB.
    """

    client = chromadb.PersistentClient(
        path=persist_directory
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    batch_size = 100

    for start in range(0, len(embedded_chunks), batch_size):

        batch = embedded_chunks[start:start + batch_size]

        ids = []
        texts = []
        metadatas = []
        embeddings = []

        for chunk in batch:
            metadata = chunk["metadata"]

            # Create a stable ID for each source page and chunk.
            chunk_id = (
                f'{metadata["source"]}'
                f'__page_{metadata["page"]}'
                f'__chunk_{metadata["chunk_index"]}'
            )

            ids.append(chunk_id)
            texts.append(chunk["page_content"])
            metadatas.append(metadata)
            embeddings.append(chunk["embedding"])

        collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings
        )

    return collection
