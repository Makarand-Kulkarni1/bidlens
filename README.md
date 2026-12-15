# BidLens: Agentic RAG for Tender Compliance
Part 1: upload a tender PDF and ask questions with page references.

## Setup
1. Python 3.11 or newer. Open a terminal in this folder.
2. `python -m venv .venv`
3. Windows: `.venv\Scripts\activate`   Mac/Linux: `source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and add your two keys.
6. `uvicorn app.main:app --reload`

## Try it
Open http://127.0.0.1:8000/docs
1. POST /documents, "Try it out", choose a PDF (start under 30 pages). Copy the `doc_id`.
2. POST /ask with `{"doc_id": "...", "question": "What is the last date to submit?"}`
3. Open the PDF and check the cited page.

## How it flows
PDF -> text per page -> chunks -> embeddings -> Qdrant
Question -> embedding -> closest chunks -> LLM -> answer with pages
