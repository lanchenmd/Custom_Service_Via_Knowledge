import logging
import time
import uuid

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Any
from sse_starlette.sse import EventSourceResponse

from config import settings
from rag.logging_config import setup_logging, get_logger_with_context, generate_request_id
from rag.embeddings import ChineseEmbeddingFunction
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.llm import ClaudeLLM
from rag.pipeline import RAGPipeline
from rag.intent import IntentClassifier
from rag.filter import SensitiveFilter
from rag.cache import ResponseCache
from rag.reranker import Reranker
from rag.config_manager import config_manager
from corpus.loader import ingest_corpus

# Setup structured JSON logging
setup_logging(level="INFO", json_format=True)
logger = logging.getLogger(__name__)

# Global instances
embedding_fn = None
vector_store = None
retriever = None
llm = None
pipeline = None
intent_classifier = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedding_fn, vector_store, retriever, llm, pipeline, intent_classifier

    logger.info("Starting steel RAG chatbot server", extra={"event": "startup"})
    logger.info(f"Embedding model: {settings.EMBEDDING_MODEL_NAME}")
    logger.info(f"LLM model: {settings.LLM_MODEL}", extra={"llm_configured": bool(settings.LLM_API_KEY)})

    # Load embedding model
    logger.info("Loading embedding model...")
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

    logger.info(f"Vector store ready with {vector_store.count()} documents",
                extra={"document_count": vector_store.count()})

    # Initialize LLM
    if settings.LLM_API_KEY:
        llm = ClaudeLLM(
            api_key=settings.LLM_API_KEY,
            model=settings.LLM_MODEL,
            base_url=settings.LLM_API_BASE,
        )
        logger.info(f"LLM initialized with model: {settings.LLM_MODEL}")

        # Initialize intent classifier (uses same LLM)
        intent_classifier = IntentClassifier(llm=llm)
        logger.info("Intent classifier initialized")
    else:
        logger.warning("LLM_API_KEY not set, LLM features disabled")

    # Initialize reranker if enabled
    reranker = None
    if settings.ENABLE_RERANK:
        logger.info(f"Initializing reranker with model: {settings.RERANK_MODEL}")
        reranker = Reranker(model_name=settings.RERANK_MODEL)
        logger.info("Reranker initialized")

    # Initialize retriever and pipeline
    retriever = Retriever(
        vector_store=vector_store,
        similarity_threshold=settings.SIMILARITY_THRESHOLD,
        reranker=reranker,
    )

    if llm:
        pipeline = RAGPipeline(
            retriever=retriever,
            llm=llm,
            max_context_length=settings.MAX_CONTEXT_LENGTH,
            intent_classifier=intent_classifier,
            sensitive_filter=SensitiveFilter(),
            response_cache=ResponseCache(max_size=100, ttl_seconds=3600),
        )

    logger.info(f"Server ready at http://localhost:{settings.PORT}", extra={"port": settings.PORT})
    yield


app = FastAPI(
    title="钢贸智能客服 RAG 系统",
    description="基于 RAG 的钢贸行业智能客服，支持多轮对话、意图路由、敏感信息过滤",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/Response Models ---


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []  # [{role: "user"|"assistant", content: str}]


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class ConfigUpdateRequest(BaseModel):
    key: str
    value: Any
    reason: str = ""


class ConfigBatchUpdateRequest(BaseModel):
    updates: list[dict]  # [{"key": "...", "value": ..., "reason": "..."}]


# --- API Routes ---


@app.get("/api/health", summary="健康检查", tags=["系统"])
async def health():
    return {
        "status": "ok",
        "documents_count": vector_store.count() if vector_store else 0,
        "model_loaded": embedding_fn is not None,
        "llm_configured": llm is not None,
    }


@app.post("/api/chat", summary="流式聊天（SSE）", tags=["聊天"])
async def chat_stream(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if not pipeline:
        raise HTTPException(status_code=503, detail="LLM not configured. Set LLM_API_KEY in .env")

    request_id = generate_request_id()
    start_time = time.time()

    logger.info(f"Chat request started", extra={
        "request_id": request_id,
        "message_length": len(req.message),
        "history_length": len(req.history),
        "event": "chat_start"
    })

    async def event_generator():
        try:
            async for event in pipeline.process_query_stream(
                req.message, top_k=settings.TOP_K, history=req.history
            ):
                yield event
        finally:
            latency_ms = (time.time() - start_time) * 1000
            logger.info(f"Chat request completed", extra={
                "request_id": request_id,
                "latency_ms": round(latency_ms, 1),
                "event": "chat_end"
            })

    return EventSourceResponse(event_generator())


@app.post("/api/chat/sync", summary="同步聊天", tags=["聊天"])
async def chat_sync(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if not pipeline:
        raise HTTPException(status_code=503, detail="LLM not configured. Set LLM_API_KEY in .env")

    request_id = generate_request_id()
    start_time = time.time()

    logger.info(f"Chat sync request started", extra={
        "request_id": request_id,
        "message_length": len(req.message),
        "event": "chat_sync_start"
    })

    result = await pipeline.process_query_sync(req.message, top_k=settings.TOP_K, history=req.history)

    latency_ms = (time.time() - start_time) * 1000
    logger.info(f"Chat sync request completed", extra={
        "request_id": request_id,
        "latency_ms": round(latency_ms, 1),
        "route_type": result.get("route_type"),
        "event": "chat_sync_end"
    })

    return result


@app.get("/api/corpus/stats", summary="语料库统计", tags=["语料"])
async def corpus_stats():
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    return vector_store.get_stats()


@app.post("/api/corpus/reload", summary="重载语料库", tags=["语料"])
async def corpus_reload():
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    vector_store.clear()
    count = ingest_corpus(vector_store)
    logger.info(f"Corpus reloaded", extra={"document_count": count, "event": "corpus_reload"})
    return {"status": "reloaded", "documents_count": count}


@app.post("/api/corpus/search", summary="语料库搜索", tags=["语料"])
async def corpus_search(req: SearchRequest):
    if not retriever:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    results = retriever.search(req.query, top_k=req.top_k)
    return {"query": req.query, "results": results}


# --- Config Management APIs ---


@app.get("/api/config", summary="获取所有配置", tags=["配置管理"])
async def get_config():
    """获取当前所有配置"""
    return {
        "config": config_manager.get_all(),
        "history": config_manager.get_history(limit=20)
    }


@app.get("/api/config/{key}", summary="获取指定配置项", tags=["配置管理"])
async def get_config_key(key: str):
    """获取指定配置项"""
    value = config_manager.get(key)
    if value is None:
        raise HTTPException(status_code=404, detail=f"Config key '{key}' not found")
    return {"key": key, "value": value}


@app.post("/api/config", summary="更新单个配置项", tags=["配置管理"])
async def update_config(req: ConfigUpdateRequest):
    """更新单个配置项"""
    old_value = config_manager.get(req.key)
    config_manager.set(req.key, req.value, req.reason)
    logger.info(f"Config updated", extra={
        "event": "config_update",
        "config_key": req.key,
        "old_value": str(old_value),
        "new_value": str(req.value),
        "reason": req.reason
    })
    return {
        "status": "updated",
        "key": req.key,
        "old_value": old_value,
        "new_value": req.value
    }


@app.post("/api/config/batch", summary="批量更新配置", tags=["配置管理"])
async def batch_update_config(req: ConfigBatchUpdateRequest):
    """批量更新配置项"""
    results = []
    for update in req.updates:
        old_value = config_manager.get(update["key"])
        config_manager.set(update["key"], update["value"], update.get("reason", ""))
        results.append({
            "key": update["key"],
            "old_value": old_value,
            "new_value": update["value"]
        })
    logger.info(f"Config batch updated", extra={
        "event": "config_batch_update",
        "keys": [u["key"] for u in req.updates]
    })
    return {"status": "batch_updated", "results": results}


@app.get("/api/config/history", summary="配置变更历史", tags=["配置管理"])
async def get_config_history(limit: int = 20):
    """获取配置变更历史"""
    return {"history": config_manager.get_history(limit=limit)}


@app.post("/api/config/cache/clear", summary="清空回答缓存", tags=["配置管理"])
async def clear_cache():
    """清空回答缓存"""
    if pipeline:
        pipeline.response_cache.clear()
        logger.info("Response cache cleared", extra={"event": "cache_clear"})
        return {"status": "cache_cleared", "size": 0}
    return {"status": "no_cache"}


# Mount static files LAST (after API routes)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
