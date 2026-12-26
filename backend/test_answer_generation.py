
from unittest.mock import MagicMock, patch

import pytest

from app.services import answer_generator


def test_empty_question_raises_error():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_generator.generate_answer("", [])


def test_whitespace_question_raises_error():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_generator.generate_answer("   ", [])


def test_empty_retrieval_returns_no_answer():
    result = answer_generator.generate_answer(
        "What is the FD interest rate?",
        []
    )

    assert result["answer"] == answer_generator.NO_ANSWER
    assert result["sources"] == []


@patch("app.services.answer_generator.genai.Client")
@patch.dict("os.environ", {"GEMINI_API_KEY": "test-api-key"})
def test_generate_answer_uses_gemini(mock_client_class):
    mock_client = MagicMock()
    mock_client_class.return_value = mock_client

    mock_response = MagicMock()
    mock_response.text = "Senior citizens receive an additional 0.50% interest. [Source 1]"

    mock_client.models.generate_content.return_value = mock_response

    chunks = [
        {
            "content": "Senior citizens receive an additional 0.50% interest.",
            "metadata": {
                "source": "sample_1.pdf",
                "page": 2
            }
        }
    ]

    result = answer_generator.generate_answer(
        "What additional interest do senior citizens receive?",
        chunks
    )

    assert "0.50%" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["document"] == "sample_1.pdf"
    assert result["sources"][0]["page"] == 2

    mock_client.models.generate_content.assert_called_once()


@patch("app.services.answer_generator.genai.Client")
@patch.dict("os.environ", {}, clear=True)
def test_missing_api_key_raises_error(mock_client_class):
    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        answer_generator.generate_answer(
            "What is the FD interest rate?",
            [
                {
                    "content": "FD information.",
                    "metadata": {
                        "source": "sample_1.pdf",
                        "page": 1
                    }
                }
            ]
        )


@patch("app.services.answer_generator.genai.Client")
@patch.dict("os.environ", {"GEMINI_API_KEY": "test-api-key"})
def test_only_top_four_chunks_are_used(mock_client_class):
    mock_client = MagicMock()
    mock_client_class.return_value = mock_client

    mock_response = MagicMock()
    mock_response.text = "Test answer."
    mock_client.models.generate_content.return_value = mock_response

    chunks = [
        {
            "content": f"Information {i}",
            "metadata": {
                "source": f"sample_{i}.pdf",
                "page": i
            }
        }
        for i in range(1, 7)
    ]

    result = answer_generator.generate_answer(
        "Test question?",
        chunks
    )

    assert len(result["sources"]) == 4
    assert len(result["sources"]) == 4
    assert result["sources"][-1]["document"] == "sample_4.pdf"
