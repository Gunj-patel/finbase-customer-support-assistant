
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routes.chat import router as chat_router

app = FastAPI(
    title="FinBase Customer Support Assistant",
    description="AI-powered FinTech customer support using RAG.",
    version="1.0.0"
)

# CORS configuration
allowed_origins = ["http://localhost:5173"]

frontend_url = os.getenv("FRONTEND_URL")

if frontend_url:
    allowed_origins.append(frontend_url.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve PDF documents
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

app.mount(
    "/documents",
    StaticFiles(directory=str(DATA_DIR)),
    name="documents"
)

# Register chat routes
app.include_router(chat_router)


@app.get("/")
def home():
    return {"message": "Welcome to FinBase Customer Support Assistant API"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}
