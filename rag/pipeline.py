import json
import logging
from typing import AsyncGenerator

from config import settings
from .retriever import Retriever
from .llm import ClaudeLLM
from .intent import IntentClassifier, IntentRouter
from .filter import SensitiveFilter
from .cache import ResponseCache

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = """你是一位专业的钢贸行业客服助手，服务于一家钢铁贸易公司。你的职责是根据公司的知识库信息，准确、友好地回答客户的问题。

请遵循以下原则：
1. 仅基于提供的参考资料回答问题，不要编造信息
2. 如果参考资料中没有相关信息，请诚实告知客户并建议联系人工客服
3. 回答要专业但易懂，避免过度使用行业术语
4. 语气要友好、耐心，体现良好的服务态度
5. 如果问题涉及具体价格，请提醒客户价格随市场波动，建议联系销售人员获取最新报价
6. 回答用中文

以下是相关的参考资料：
---
{context}
---

请根据以上参考资料回答客户的问题。如果参考资料与问题无关，请说明你无法找到相关信息。

回答完成后，请生成3个客户可能追问的问题，格式如下（不要其他解释）：

【追问建议】
1. [问题1]
2. [问题2]
3. [问题3]"""

NO_CONTEXT_PROMPT = """你是一位专业的钢贸行业客服助手。客户提了一个问题，但在公司知识库中没有找到相关信息。

请友好地告知客户你暂时无法回答该问题，并建议他们：
1. 换一种方式描述问题
2. 联系人工客服获取帮助（电话：400-XXX-XXXX）

回答用中文，语气友好。

回答完成后，请生成3个客户可能追问的问题，格式如下（不要其他解释）：

【追问建议】
1. [问题1]
2. [问题2]
3. [问题3]"""


class RAGPipeline:
    """RAG orchestration with intent routing, caching and sensitive info filtering."""

    # 缓存命中阈值（相似度 >= 此值则使用缓存）
    CACHE_SIMILARITY_THRESHOLD = 0.95

    def __init__(
        self,
        retriever: Retriever,
        llm: ClaudeLLM,
        max_context_length: int = 4000,
        intent_classifier: IntentClassifier = None,
        sensitive_filter: SensitiveFilter = None,
        response_cache: ResponseCache = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.max_context_length = max_context_length
        self.intent_classifier = intent_classifier
        self.intent_router = IntentRouter(intent_classifier) if intent_classifier else None
        self.sensitive_filter = sensitive_filter or SensitiveFilter()
        self.enable_sensitive_filter = settings.ENABLE_SENSITIVE_FILTER
        self.response_cache = response_cache or ResponseCache()
        logger.info(f"RAGPipeline initialized with cache (max_size={self.response_cache.max_size}, ttl={self.response_cache.ttl_seconds}s)")

    def _build_context(self, results: list[dict]) -> str:
        """Format retrieved documents into context string."""
        parts = []
        total_length = 0
        for r in results:
            entry = f"【问题】{r['question']}\n【回答】{r['answer']}\n"
            if total_length + len(entry) > self.max_context_length:
                break
            parts.append(entry)
            total_length += len(entry)
        return "\n".join(parts)

    def _build_messages(self, query: str, results: list[dict], history: list[dict]) -> list[dict]:
        """Build messages list including history for multi-turn conversation."""
        if results:
            context = self._build_context(results)
            system_content = SYSTEM_PROMPT_TEMPLATE.format(context=context)
        else:
            system_content = NO_CONTEXT_PROMPT

        messages = [{"role": "system", "content": system_content}]

        # Add history (limit to last 10 turns to avoid token overflow)
        for msg in history[-20:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        # Add current query
        messages.append({"role": "user", "content": query})

        return messages

    def _select_model(self, intent: str) -> str:
        """根据意图选择合适的模型"""
        if settings.LLM_USE_LIGHT_FOR_SIMPLE and intent in ['chitchat', 'unknown']:
            return settings.LLM_MODEL_LIGHT
        return settings.LLM_MODEL_PRIMARY

    def _filter_answer(self, answer: str) -> str:
        """对回答进行敏感信息过滤"""
        if self.enable_sensitive_filter:
            return self.sensitive_filter.filter(answer)
        return answer

    async def process_query_stream(
        self, query: str, top_k: int = 5, history: list[dict] = None
    ) -> AsyncGenerator[dict, None]:
        """Streaming RAG pipeline with intent routing. Yields SSE event dicts."""
        if history is None:
            history = []

        # 0. Intent routing (if classifier is available)
        intent = None
        if self.intent_router:
            route_result = self.intent_router.route(query)
            intent = route_result.intent
            logger.info(f"Intent routing: {intent}, route_type: {route_result.route_type}")

            if route_result.is_transfer():
                # 转人工客服 - 提前发送intent
                yield {"event": "intent", "data": json.dumps({"intent": intent}, ensure_ascii=False)}
                yield {"event": "sources", "data": json.dumps({"sources": []}, ensure_ascii=False)}
                for char in route_result.message:
                    yield {"event": "token", "data": json.dumps({"content": char}, ensure_ascii=False)}
                yield {"event": "done", "data": "{}"}
                return

            elif route_result.is_chitchat():
                # 闲聊回复 - 提前发送intent
                yield {"event": "intent", "data": json.dumps({"intent": intent}, ensure_ascii=False)}
                yield {"event": "sources", "data": json.dumps({"sources": []}, ensure_ascii=False)}
                for char in route_result.message:
                    yield {"event": "token", "data": json.dumps({"content": char}, ensure_ascii=False)}
                yield {"event": "done", "data": "{}"}
                return

        # 1. Retrieve
        results = self.retriever.search(query, top_k=top_k, use_rerank=settings.ENABLE_RERANK)

        # 2. Build messages with history
        messages = self._build_messages(query, results, history)

        # 3. Select model based on intent
        model = self._select_model(intent) if intent else settings.LLM_MODEL_PRIMARY

        # 4. 提前发送元数据（减少等待时间）
        sources = [
            {"question": r["question"], "score": r["score"], "category": r["category"]}
            for r in results
        ]
        yield {"event": "intent", "data": json.dumps({"intent": intent}, ensure_ascii=False)}
        yield {"event": "sources", "data": json.dumps({"sources": sources}, ensure_ascii=False)}

        # 5. Stream LLM response
        try:
            full_response = ""
            async for token in self.llm.stream_messages(messages, model=model):
                full_response += token
                yield {"event": "token", "data": json.dumps({"content": token}, ensure_ascii=False)}

            # 6. Filter sensitive info from the complete response
            if full_response and self.enable_sensitive_filter:
                filtered_response = self._filter_answer(full_response)
                logger.debug(f"Sensitive filter applied: {len(full_response)} -> {len(filtered_response)} chars")

            # 7. Done
            yield {"event": "done", "data": "{}"}

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            yield {
                "event": "error",
                "data": json.dumps({"message": str(e)}, ensure_ascii=False),
            }

    async def process_query_sync(self, query: str, top_k: int = 5, history: list[dict] = None) -> dict:
        """Non-streaming RAG pipeline with intent routing and caching. Returns complete response."""
        if history is None:
            history = []

        # 0. Intent routing (if classifier is available)
        intent = None
        if self.intent_router:
            route_result = self.intent_router.route(query)
            intent = route_result.intent

            if route_result.is_transfer():
                return {
                    "answer": route_result.message,
                    "sources": [],
                    "intent": intent,
                    "route_type": "transfer"
                }

            elif route_result.is_chitchat():
                return {
                    "answer": route_result.message,
                    "sources": [],
                    "intent": intent,
                    "route_type": "chitchat"
                }

        # 1. Check cache first (only for first query in conversation)
        if not history and self.response_cache:
            cached_answer = self.response_cache.get(query)
            if cached_answer:
                logger.info(f"Cache hit for query: {query[:30]}...")
                return {
                    "answer": cached_answer,
                    "sources": [],
                    "intent": intent,
                    "route_type": "cached"
                }

        # 2. Retrieve
        results = self.retriever.search(query, top_k=top_k, use_rerank=settings.ENABLE_RERANK)

        # 3. Build messages with history
        messages = self._build_messages(query, results, history)

        # 4. Select model based on intent
        model = self._select_model(intent) if intent else settings.LLM_MODEL_PRIMARY

        # 5. Generate response
        answer = await self.llm.generate_response_from_messages(messages, model=model)

        # 6. Filter sensitive info
        answer = self._filter_answer(answer)

        # 7. Cache all first-query answers (相同问题直接命中)
        if not history and self.response_cache:
            self.response_cache.set(query, answer)
            logger.info(f"Cached answer for query: {query[:30]}...")

        sources = [
            {"question": r["question"], "score": r["score"], "category": r["category"]}
            for r in results
        ]

        return {
            "answer": answer,
            "sources": sources,
            "intent": intent,
            "route_type": "rag"
        }
