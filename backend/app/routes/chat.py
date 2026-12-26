
import json
import traceback
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from google.genai import errors

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.retriever import retrieve_relevant_chunks
from app.services.answer_generator import (
    generate_answer,
    generate_answer_stream
)
from app.services.query_rewriter import rewrite_query


router = APIRouter()

# Locate the backend directory
BASE_DIR = Path(__file__).resolve().parents[2]
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


def get_retrieved_chunks(request: ChatRequest):
    """Rewrite the query and retrieve relevant document chunks."""

    rewritten_question = rewrite_query(
        question=request.question,
        history=request.history
    )

    return retrieve_relevant_chunks(
        question=rewritten_question,
        persist_directory=str(VECTOR_STORE_DIR),
        top_k=4
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Return a complete grounded answer with citations."""

    try:
        retrieved_chunks = get_retrieved_chunks(request)

        result = generate_answer(
            question=request.question,
            retrieved_chunks=retrieved_chunks
        )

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


@router.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """
    Stream the answer using Server-Sent Events (SSE).

    Event types:
    - sources: Retrieved source metadata
    - token: A piece of the generated answer
    - error: An error message
    """

    try:
        # Retrieve documents before starting the response.
        retrieved_chunks = get_retrieved_chunks(request)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        print("\n========== STREAM RETRIEVAL ERROR ==========")
        traceback.print_exc()
        print("============================================\n")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while retrieving documents."
        ) from error

    def event_generator():
        try:
            for event in generate_answer_stream(
                question=request.question,
                retrieved_chunks=retrieved_chunks
            ):
                yield f"data: {json.dumps(event)}\n\n"

            yield "data: {\"type\": \"done\"}\n\n"

        except errors.ClientError as error:
            if getattr(error, "code", None) == 429:
                message = (
                    "The FinBase AI assistant has reached its Gemini API quota. "
                    "Please try again after the quota resets."
                )
            else:
                message = "The AI service is temporarily unavailable."

            yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"

        except errors.ServerError:
            message = (
                "The AI service is temporarily unavailable. "
                "Please try again later."
            )

            yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"

        except Exception:
            print("\n========== STREAM GENERATION ERROR ==========")
            traceback.print_exc()
            print("==============================================\n")

            message = "An error occurred while generating the answer."

            yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
