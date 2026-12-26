# FinBase Customer Support Assistant

An AI-powered customer support assistant for FinBase, built using Retrieval-Augmented Generation (RAG). It answers questions about banking products and services using information retrieved from FinBase's official PDF documents.

## Features

- **Document ingestion:** Processes six FinBase PDF documents covering fixed deposits, payments, credit cards, savings accounts, personal loans, and KYC/compliance.
- **PDF text extraction:** Uses PyMuPDF to extract text and page-level metadata.
- **Text chunking:** Splits extracted content into overlapping chunks while preserving document and page metadata.
- **Semantic embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2` to generate normalized text embeddings.
- **Vector database:** Stores document embeddings in persistent ChromaDB.
- **Hybrid retrieval:** Combines dense vector search and BM25 keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Grounded responses:** Uses Google's Gemini API to generate answers based on retrieved document context.
- **Source references:** Provides document names and page references for retrieved information.
- **Unsupported-question handling:** Avoids answering questions when the available documents do not contain sufficient supporting information.
- **Evaluation:** Includes a 25-question retrieval evaluation dataset with Precision@4, Recall@4, and Mean Reciprocal Rank (MRR).
- **Web interface:** React-based chat interface connected to a FastAPI backend.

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
| PDF Processing | PyMuPDF |
| Evaluation | Custom Python evaluation scripts |
| Deployment | Vercel, Render |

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
          Top Retrieved Chunks
                   |
                   v
               Gemini API
                   |
                   v
        Grounded Answer + Sources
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
│   ├── .env.example
│   ├── requirements.txt
│   └── build_vector_store.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── ...
│
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.10 or later
- Node.js and npm
- Google Gemini API key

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

## Future Improvements

- Expand answer correctness and groundedness evaluation.
- Improve page-level and chunk-level retrieval evaluation.
- Improve confidence-based rejection of unsupported questions.
- Add more comprehensive prompt-injection and adversarial testing.
- Explore reducing cold-start latency and memory usage on free hosting.

## Author

**Gunj Patel**

GitHub: https://github.com/Gunj-patel
