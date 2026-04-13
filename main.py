import logging

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from config import settings
from rag.embeddings import ChineseEmbeddingFunction
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.llm import ClaudeLLM
from rag.pipeline import RAGPipeline
from corpus.loader import ingest_corpus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global instances
embedding_fn = None
vector_store = None
retriever = None
llm = None
pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedding_fn, vector_store, retriever, llm, pipeline

    # Load embedding model
    logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME}")
    embedding_fn = ChineseEmbeddingFunction(settings.EMBEDDING_MODEL_NAME)
    logger.info("Embedding model loaded")

    # Initialize vector store
    vector_store = VectorStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_fn=embedding_fn,
    )

    # Auto-ingest corpus if empty
    if vector_store.count() == 0:
        logger.info("Vector store is empty, ingesting FAQ corpus...")
        ingest_corpus(vector_store)

    logger.info(f"Vector store ready with {vector_store.count()} documents")

    # Initialize LLM
    if settings.LLM_API_KEY:
        llm = ClaudeLLM(
            api_key=settings.LLM_API_KEY,
            model=settings.LLM_MODEL,
            base_url=settings.LLM_API_BASE,
        )
        logger.info(f"LLM initialized with model: {settings.LLM_MODEL}")
    else:
        logger.warning("LLM_API_KEY not set, LLM features disabled")

    # Initialize retriever and pipeline
    retriever = Retriever(
        vector_store=vector_store,
        similarity_threshold=settings.SIMILARITY_THRESHOLD,
    )

    if llm:
        pipeline = RAGPipeline(
            retriever=retriever,
            llm=llm,
            max_context_length=settings.MAX_CONTEXT_LENGTH,
        )

    logger.info(f"Server ready at http://localhost:{settings.PORT}")
    yield


app = FastAPI(title="钢贸智能客服 RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/Response Models ---


class ChatRequest(BaseModel):
    message: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


# --- API Routes ---


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "documents_count": vector_store.count() if vector_store else 0,
        "model_loaded": embedding_fn is not None,
        "llm_configured": llm is not None,
    }


@app.post("/api/chat")
async def chat_stream(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if not pipeline:
        raise HTTPException(status_code=503, detail="LLM not configured. Set LLM_API_KEY in .env")

    async def event_generator():
        async for event in pipeline.process_query_stream(
            req.message, top_k=settings.TOP_K
        ):
            yield event

    return EventSourceResponse(event_generator())


@app.post("/api/chat/sync")
async def chat_sync(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if not pipeline:
        raise HTTPException(status_code=503, detail="LLM not configured. Set LLM_API_KEY in .env")

    result = await pipeline.process_query_sync(req.message, top_k=settings.TOP_K)
    return result


@app.get("/api/corpus/stats")
async def corpus_stats():
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    return vector_store.get_stats()


@app.post("/api/corpus/reload")
async def corpus_reload():
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    vector_store.clear()
    count = ingest_corpus(vector_store)
    return {"status": "reloaded", "documents_count": count}


@app.post("/api/corpus/search")
async def corpus_search(req: SearchRequest):
    if not retriever:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    results = retriever.search(req.query, top_k=req.top_k)
    return {"query": req.query, "results": results}


# Mount static files LAST (after API routes)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
