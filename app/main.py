"""The web API. It receives requests and calls the functions in rag.py."""
import secrets

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from app import config, rag

app = FastAPI(title="BidLens")
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)  # adds an Authorize button to /docs


def require_key(key: str | None = Depends(key_header)):
    """Block the request unless it carries the correct key."""
    expected = config.APP_API_KEY
    # If no key is configured, refuse everything (fail closed).
    if not expected or not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid or missing API key.")


class Question(BaseModel):
    doc_id: str
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")  # left open so cloud health checks work
def health():
    return {"status": "ok"}


@app.post("/documents", dependencies=[Depends(require_key)])
def upload(file: UploadFile):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    if file.size and file.size > config.MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (limit {config.MAX_MB} MB).")
    try:
        return rag.ingest_pdf(file.file, file.filename)
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.post("/ask", dependencies=[Depends(require_key)])
def ask(body: Question):
    try:
        return rag.answer(body.doc_id, body.question)
    except LookupError as error:
        raise HTTPException(404, str(error))