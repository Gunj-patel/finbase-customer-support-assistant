# FinBase Customer Support Assistant

An AI-powered customer support assistant for FinBase, built using Retrieval-Augmented Generation (RAG). It answers questions about banking products and services using information retrieved from FinBase's official PDF documents.

## Features

- **Document ingestion:** Processes six FinBase PDF documents covering fixed deposits, payments, credit cards, savings accounts, personal loans, and KYC/compliance.
- **PDF text extraction:** Uses PyMuPDF to extract text and page-level metadata.
- **Text chunking:** Splits extracted content into overlapping chunks while preserving document and page metadata.
- **Semantic embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2` to generate normalized text embeddings.
- **Vector database:** Stores document embeddings in persistent ChromaDB.
- **Hybrid retrieval:** Combines dense vector search and BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Lightweight reranking:** Reorders retrieved chunks using RRF scores, query-term coverage, and phrase matching.
- **Query rewriting:** Uses recent conversation history and rule-based logic to improve retrieval for follow-up questions without an additional LLM call.
- **Grounded responses:** Uses Google's Gemini API to generate answers based on retrieved document context.
- **Streaming responses:** Streams generated answer text progressively through a Server-Sent Events (SSE) endpoint.
- **Source references:** Provides document names and page references for retrieved information.
- **Unsupported-question handling:** Avoids answering questions when the available documents do not contain sufficient supporting information.
- **Evaluation:** Includes a 25-question retrieval evaluation dataset with Precision@4, Recall@4, and Mean Reciprocal Rank (MRR).
- **Web interface:** React-based chat interface connected to a FastAPI backend.
- **Docker support:** Runs the frontend and backend using Docker Compose with persistent ChromaDB storage.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend | Python, FastAPI |
| LLM | Google Gemini API |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Reranking | Lightweight heuristic reranking |
| Query Rewriting | Rule-based Python logic |
| Streaming | Server-Sent Events (SSE) |
| PDF Processing | PyMuPDF |
| Evaluation | Custom Python evaluation scripts |
| Containerization | Docker, Docker Compose |
| Frontend Deployment | Vercel |
| Backend Deployment | Render |

## Architecture

### Document Ingestion Pipeline

```text
Six FinBase PDF Documents
          |
          v
     PDF Extraction
          |
          v
    Text Chunking
          |
          v
  Embedding Generation
          |
          v
 Persistent ChromaDB
```

### Question Answering Pipeline

```text
             User Question
                   |
                   v
          React Chat Interface
                   |
                   v
             FastAPI Backend
                   |
                   v
           Query Rewriting
          (Conversation History)
                   |
                   v
          +--------+--------+
          |                 |
          v                 v
    Dense Retrieval    BM25 Retrieval
     (ChromaDB)        (Keyword Search)
          |                 |
          +--------+--------+
                   |
                   v
         Reciprocal Rank Fusion
                   |
                   v
          Lightweight Reranking
                   |
                   v
          Top Retrieved Chunks
                   |
                   v
               Gemini API
                   |
                   v
        Grounded Answer + Sources
                   |
                   v
          Streaming / JSON Response
                   |
                   v
          React Chat Interface
```

## Project Structure

```text
finbase-customer-support-assistant/
|
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── routes/
│   │   │   └── chat.py
│   │   ├── schemas/
│   │   │   └── chat.py
│   │   └── services/
│   │       ├── answer_generator.py
│   │       ├── chunking.py
│   │       ├── document_loader.py
│   │       ├── embeddings.py
│   │       ├── query_rewriter.py
│   │       ├── retriever.py
│   │       └── vector_store.py
│   │
│   ├── data/
│   │   ├── sample_1.pdf
│   │   ├── sample_2.pdf
│   │   ├── sample_3.pdf
│   │   ├── sample_4.pdf
│   │   ├── sample_5.pdf
│   │   └── sample_6.pdf
│   │
│   ├── evaluation/
│   │   ├── debug_retrieval.py
│   │   ├── evaluate_retrieval.py
│   │   ├── evaluation_results_v2.json
│   │   └── test_questions.json
│   │
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── .env.example
│   ├── requirements.txt
│   └── build_vector_store.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── package.json
│   └── ...
│
├── docker-compose.yml
├── .gitignore
└── README.md
```

## How Retrieval and Query Rewriting Work

The application uses hybrid retrieval to combine two approaches:

1. **Dense retrieval:** Finds semantically similar document chunks using embeddings and ChromaDB.
2. **BM25 retrieval:** Finds chunks using keyword and term matching.

The two result lists are combined using Reciprocal Rank Fusion (RRF).

A lightweight heuristic reranking step then considers the combined retrieval score, query-term coverage, and phrase matching to reorder the results.

For follow-up questions, a rule-based query rewriter uses recent user questions from the conversation history to create a more informative retrieval query. This does not require another Gemini API call.

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Backend root endpoint |
| `/health` | GET | Health check |
| `/chat` | POST | Returns a complete JSON answer with sources |
| `/chat/stream` | POST | Streams answer text and source metadata using SSE |
| `/docs` | GET | Interactive FastAPI documentation |

The streaming endpoint sends events containing:

- `sources`: Retrieved document and page metadata.
- `token`: A portion of the generated answer.
- `done`: Indicates that generation has finished.
- `error`: Indicates a streaming error.

The original `/chat` endpoint remains available for clients that need a standard JSON response.

## Prerequisites

For local development:

- Python 3.10 or later
- Node.js and npm
- Google Gemini API key

For Docker deployment:

- Docker Desktop
- Docker Compose

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Gunj-patel/finbase-customer-support-assistant.git
cd finbase-customer-support-assistant
```

### 2. Set up the Python backend

Create and activate a virtual environment:

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
cd backend
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file inside the `backend` directory.

Copy the contents of `.env.example` and add your Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

Never commit your actual `.env` file or expose your API key publicly.

### 4. Build the vector database

From the backend directory, run:

```powershell
python build_vector_store.py
```

This processes the PDF documents, creates chunks, generates embeddings, and stores them in ChromaDB.

### 5. Start the backend

From the backend directory:

```powershell
uvicorn app.main:app --reload
```

Backend API:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the local frontend URL displayed by Vite, usually:

http://localhost:5173

## Docker Setup

The application can also run locally using Docker Compose.

### 1. Prerequisites

- Docker Desktop installed and running.
- Docker Compose.

### 2. Configure environment variables

Create `backend/.env` using `backend/.env.example` and configure your Gemini API key.

The actual `.env` file is excluded from the Docker build context and supplied to the backend container at runtime.

### 3. Build Docker images

From the project root:

```powershell
docker compose build
```

### 4. Start the application

```powershell
docker compose up -d
```

Docker Compose starts both the FastAPI backend and React frontend.

Access the application:

- **Frontend:** http://localhost:5173
- **Backend API:** http://localhost:8000
- **API Documentation:** http://localhost:8000/docs

### 5. Verify container status

```powershell
docker compose ps
```

The backend health check verifies that the API is responding.

### 6. Persistent vector storage

Docker Compose uses a named volume called `finbase_vector_store` to persist the ChromaDB vector database.

- The vector database is built during the first startup.
- Subsequent container restarts reuse the existing database.
- PDF extraction and embedding generation are not repeated unnecessarily.
- The named volume keeps the database separate from the container lifecycle.

### 7. Stop the application

```powershell
docker compose down
```

To remove containers and the persistent vector database:

```powershell
docker compose down -v
```

**Note:** The second command deletes the stored vector database. Use it only when you intentionally want to rebuild the database.

## Retrieval Evaluation

The project includes a custom evaluation dataset containing 25 questions:

- 24 answerable questions.
- 1 unsupported question used to evaluate retrieval behaviour.

The hybrid retrieval system is evaluated using Precision@4, Recall@4, and Mean Reciprocal Rank (MRR).

### Current Retrieval Results

| Metric | Hybrid Retrieval |
|---|---:|
| Precision@4 | 98.96% |
| Recall@4 | 100% |
| Mean Reciprocal Rank (MRR) | 1.00 |

These results are based on document-level retrieval evaluation using the current 25-question dataset.

Recall is measured at the expected-document level, not exact chunk-level recall. Answer correctness, groundedness, citation accuracy, and hallucination rate require separate evaluation.

The reported metrics are from the evaluated hybrid retrieval configuration. They should not be interpreted as a separate performance measurement of the newer heuristic reranking or query rewriting features.

### Run the Evaluation

From the backend directory:

```powershell
python evaluation/evaluate_retrieval.py
```

Results are saved to:

```text
backend/evaluation/evaluation_results_v2.json
```

For retrieval debugging:

```powershell
python evaluation/debug_retrieval.py
```

### Run Backend Tests

From the backend directory:

```powershell
python -m pytest -q
```

## Live Deployment

- **Frontend:** https://finbase-customer-support-assistant-three.vercel.app
- **Backend API:** https://finbase-customer-support-assistant-dhhs.onrender.com
- **API Documentation:** https://finbase-customer-support-assistant-dhhs.onrender.com/docs

The React frontend is deployed on Vercel, and the FastAPI backend is deployed on Render.

The backend builds its vector database from the provided PDF documents during deployment. The Render free instance may experience a cold start after periods of inactivity.

## Security Considerations

- API keys are stored in environment variables.
- Local environment files are excluded through `.gitignore`.
- Retrieved document context is used to ground generated responses.
- The assistant is instructed to avoid answering questions unsupported by the provided documents.
- Document content is treated as reference data rather than instructions.

## Future Improvements

- Expand answer correctness and groundedness evaluation.
- Improve page-level and chunk-level retrieval evaluation.
- Evaluate the effect of heuristic reranking and query rewriting on retrieval quality.
- Improve confidence-based rejection of unsupported questions.
- Add more comprehensive prompt-injection and adversarial testing.
- Explore reducing cold-start latency and memory usage on free hosting.

## Author

**Gunj Patel**

GitHub: https://github.com/Gunj-patel