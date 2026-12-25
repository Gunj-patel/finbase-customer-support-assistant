
from pathlib import Path
import traceback

from fastapi import APIRouter, HTTPException
from google.genai import errors

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.retriever import retrieve_relevant_chunks
from app.services.answer_generator import generate_answer


router = APIRouter()

# Locate the backend directory
BASE_DIR = Path(__file__).resolve().parents[2]
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Receive a customer question and return a grounded answer.
    """

    try:
        # 1. Retrieve relevant document chunks
        retrieved_chunks = retrieve_relevant_chunks(
            question=request.question,
            persist_directory=str(VECTOR_STORE_DIR),
            top_k=4
        )

        # 2. Generate an answer using Gemini
        result = generate_answer(
            question=request.question,
            retrieved_chunks=retrieved_chunks
        )

        # 3. Return answer and citations
        return ChatResponse(
            answer=result["answer"],
            sources=result["sources"]
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except errors.ClientError as error:
        if getattr(error, "code", None) == 429:
            raise HTTPException(
                status_code=429,
                detail=(
                    "The FinBase AI assistant has reached its Gemini API quota. "
                    "Please try again after the quota resets."
                )
            ) from error

        raise HTTPException(
            status_code=502,
            detail="The AI service is temporarily unavailable."
        ) from error

    except errors.ServerError as error:
        raise HTTPException(
            status_code=502,
            detail=(
                "The AI service is temporarily unavailable. "
                "Please try again later."
            )
        ) from error

    except Exception as error:
        print("\n========== FULL CHAT ERROR ==========")
        traceback.print_exc()
        print("=====================================\n")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question."
        ) from error

