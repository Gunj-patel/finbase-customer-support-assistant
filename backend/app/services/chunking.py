
from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_chunks(documents: list[dict]) -> list[dict]:
    """
    Split extracted PDF pages into smaller text chunks.

    Each chunk retains its original PDF metadata.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:
        page_text = document["page_content"]
        metadata = document["metadata"]

        split_texts = text_splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(split_texts):

            chunks.append({
                "page_content": chunk_text,
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_index
                }
            })

    return chunks