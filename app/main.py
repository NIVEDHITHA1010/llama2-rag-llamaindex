"""
LlamaIndex RAG Engine - Main entry point
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
from app.config import settings
from app.services.rag_engine import LlamaIndexRAG

logging.basicConfig(level=getattr(logging, settings.log_level))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="LLaMA-2 RAG using LlamaIndex",
    description="Enterprise RAG with LlamaIndex and LLaMA-2",
    version="0.1.0"
)

rag_engine = None

@app.on_event("startup")
async def startup():
    global rag_engine
    try:
        rag_engine = LlamaIndexRAG()
        logger.info("RAG engine initialized")
    except Exception as e:
        logger.error(f"Failed to initialize RAG engine: {e}")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class QueryResponse(BaseModel):
    answer: str
    sources: list
    latency_ms: float

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/v1/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the RAG system"""
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not ready")
    
    try:
        result = rag_engine.query(request.query, request.top_k)
        return result
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
