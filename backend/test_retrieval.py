
from unittest.mock import MagicMock, patch

import pytest

from app.services import retriever


def make_chunk(chunk_id, content, source, page, distance=None):
    return {
        "id": chunk_id,
        "content": content,
        "metadata": {
            "source": source,
            "page": page
        },
        "distance": distance
    }


def test_tokenize_preserves_financial_numbers():
    tokens = retriever.tokenize(
        "FD investment of ₹1,00,000 at 7.5% interest"
    )

    assert "1,00" in tokens or "1,00,000" in tokens
    assert "7.5" in tokens
    assert "interest" in tokens


def test_get_query_context_identifies_fixed_deposit():
    context = retriever.get_query_context(
        "What is the interest rate on fixed deposits?"
    )

    assert "fixed_deposit" in context


def test_get_query_context_identifies_multiple_products():
    context = retriever.get_query_context(
        "Compare savings account and fixed deposit"
    )

    assert "savings" in context
    assert "fixed_deposit" in context


def test_get_query_context_returns_empty_for_general_question():
    context = retriever.get_query_context(
        "Hello, how can you help me?"
    )

    assert context == set()


def test_chunk_matches_context():
    chunk = make_chunk(
        "1",
        "Senior citizens receive additional fixed deposit interest.",
        "sample_1.pdf",
        2
    )

    assert retriever.chunk_matches_context(
        chunk,
        {"fixed_deposit"}
    )


def test_chunk_does_not_match_unrelated_context():
    chunk = make_chunk(
        "1",
        "Credit card annual fees and charges.",
        "sample_2.pdf",
        3
    )

    assert not retriever.chunk_matches_context(
        chunk,
        {"fixed_deposit"}
    )


def test_reciprocal_rank_fusion_combines_rankings():
    dense = [
        make_chunk("A", "Fixed deposit information.", "sample_1.pdf", 1),
        make_chunk("B", "Savings information.", "sample_2.pdf", 1)
    ]

    lexical = [
        make_chunk("B", "Savings information.", "sample_2.pdf", 1),
        make_chunk("C", "FD interest information.", "sample_3.pdf", 1)
    ]

    results = retriever.reciprocal_rank_fusion(
        dense,
        lexical
    )

    assert len(results) == 3
    assert results[0]["id"] == "B"
    assert results[0]["dense_rank"] == 2
    assert results[0]["bm25_rank"] == 1


def test_empty_question_raises_error():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        retriever.retrieve_relevant_chunks(
            "",
            "unused",
            4
        )


def test_invalid_top_k_raises_error():
    with pytest.raises(ValueError, match="top_k must be greater"):
        retriever.retrieve_relevant_chunks(
            "What is the FD interest rate?",
            "unused",
            0
        )


@patch("app.services.retriever.get_cached_bm25")
@patch("app.services.retriever.generate_query_embedding")
@patch("app.services.retriever.chromadb.PersistentClient")
def test_retrieve_relevant_chunks_uses_hybrid_results(
    mock_client_class,
    mock_embedding,
    mock_bm25_cache
):
    chunk_a = make_chunk(
        "A",
        "Senior citizens receive additional fixed deposit interest.",
        "sample_1.pdf",
        2
    )

    chunk_b = make_chunk(
        "B",
        "Fixed deposit interest rates depend on tenure.",
        "sample_2.pdf",
        3
    )

    mock_bm25 = MagicMock()
    mock_bm25.get_scores.return_value = [2.0, 1.0]

    mock_bm25_cache.return_value = (
        [chunk_a, chunk_b],
        mock_bm25
    )

    mock_embedding.return_value = [0.1, 0.2, 0.3]

    mock_collection = MagicMock()
    mock_collection.count.return_value = 2

    mock_collection.query.return_value = {
        "ids": [["A", "B"]],
        "documents": [[chunk_a["content"], chunk_b["content"]]],
        "metadatas": [[chunk_a["metadata"], chunk_b["metadata"]]],
        "distances": [[0.2, 0.3]]
    }

    mock_client = MagicMock()
    mock_client.get_collection.return_value = mock_collection

    mock_client_class.return_value = mock_client

    results = retriever.retrieve_relevant_chunks(
        "What is the fixed deposit interest rate?",
        "unused",
        2
    )

    assert len(results) == 2
    assert results[0]["metadata"]["source"] == "sample_1.pdf"
    assert results[0]["distance"] == 0.2
    assert results[0]["rerank_score"] is None

    mock_embedding.assert_called_once()
    mock_collection.query.assert_called_once()
