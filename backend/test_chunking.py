
from app.services.chunking import create_chunks


def test_create_chunks_returns_empty_list():
    assert create_chunks([]) == []


def test_create_chunks_preserves_metadata():
    documents = [
        {
            "page_content": "FinBase offers fixed deposits to customers.",
            "metadata": {
                "source": "sample_1.pdf",
                "page": 2,
                "total_pages": 20
            }
        }
    ]

    chunks = create_chunks(documents)

    assert len(chunks) >= 1
    assert chunks[0]["metadata"]["source"] == "sample_1.pdf"
    assert chunks[0]["metadata"]["page"] == 2
    assert chunks[0]["metadata"]["total_pages"] == 20
    assert chunks[0]["metadata"]["chunk_index"] == 0


def test_create_chunks_respects_chunk_size():
    documents = [
        {
            "page_content": "FinBase financial services information. " * 100,
            "metadata": {
                "source": "sample_1.pdf",
                "page": 1,
                "total_pages": 10
            }
        }
    ]

    chunks = create_chunks(documents)

    assert len(chunks) > 1
    assert all(len(chunk["page_content"]) <= 700 for chunk in chunks)


def test_chunk_indexes_are_sequential():
    documents = [
        {
            "page_content": "Customer banking information. " * 100,
            "metadata": {
                "source": "sample_2.pdf",
                "page": 3,
                "total_pages": 10
            }
        }
    ]

    chunks = create_chunks(documents)

    indexes = [
        chunk["metadata"]["chunk_index"]
        for chunk in chunks
    ]

    assert indexes == list(range(len(chunks)))
