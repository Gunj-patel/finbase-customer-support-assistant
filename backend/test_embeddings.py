
import numpy as np
from unittest.mock import MagicMock, patch

# Prevent the real SentenceTransformer model from loading.
with patch("sentence_transformers.SentenceTransformer") as mock_constructor:
    mock_constructor.return_value = MagicMock()

    from app.services import embeddings


def test_generate_embeddings_returns_empty_list():
    assert embeddings.generate_embeddings([]) == []


@patch("app.services.embeddings.model")
def test_generate_embeddings_returns_vectors(mock_model):
    mock_model.encode.return_value = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ])

    chunks = [
        {
            "page_content": "Fixed deposit information.",
            "metadata": {"source": "sample_1.pdf", "page": 1}
        },
        {
            "page_content": "Savings account information.",
            "metadata": {"source": "sample_2.pdf", "page": 2}
        }
    ]

    results = embeddings.generate_embeddings(chunks)

    assert len(results) == 2
    assert results[0]["embedding"] == [0.1, 0.2, 0.3]
    assert results[1]["embedding"] == [0.4, 0.5, 0.6]
    assert results[0]["metadata"]["source"] == "sample_1.pdf"


@patch("app.services.embeddings.model")
def test_generate_query_embedding_returns_vector(mock_model):
    mock_model.encode.return_value = np.array([0.1, 0.2, 0.3])

    result = embeddings.generate_query_embedding(
        "What is the fixed deposit interest rate?"
    )

    assert result == [0.1, 0.2, 0.3]
    mock_model.encode.assert_called_once()


@patch("app.services.embeddings.model")
def test_generate_embeddings_uses_normalization(mock_model):
    mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])

    embeddings.generate_embeddings([
        {
            "page_content": "Test content.",
            "metadata": {"source": "sample_1.pdf", "page": 1}
        }
    ])

    _, kwargs = mock_model.encode.call_args

    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True
