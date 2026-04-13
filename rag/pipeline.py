import json
import logging
from typing import AsyncGenerator

from .retriever import Retriever
from .llm import ClaudeLLM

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

请根据以上参考资料回答客户的问题。如果参考资料与问题无关，请说明你无法找到相关信息。"""

NO_CONTEXT_PROMPT = """你是一位专业的钢贸行业客服助手。客户提了一个问题，但在公司知识库中没有找到相关信息。

请友好地告知客户你暂时无法回答该问题，并建议他们：
1. 换一种方式描述问题
2. 联系人工客服获取帮助（电话：400-XXX-XXXX）

回答用中文，语气友好。"""


class RAGPipeline:
    """RAG orchestration: retrieve -> build prompt -> generate."""

    def __init__(
        self,
        retriever: Retriever,
        llm: ClaudeLLM,
        max_context_length: int = 4000,
    ):
        self.retriever = retriever
        self.llm = llm
        self.max_context_length = max_context_length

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

    async def process_query_stream(
        self, query: str, top_k: int = 5
    ) -> AsyncGenerator[dict, None]:
        """Streaming RAG pipeline. Yields SSE event dicts."""
        # 1. Retrieve
        results = self.retriever.search(query, top_k=top_k)

        # 2. Build prompt
        if results:
            context = self._build_context(results)
            system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
        else:
            system_prompt = NO_CONTEXT_PROMPT

        # 3. Stream LLM response
        try:
            async for token in self.llm.stream_response(system_prompt, query):
                yield {"event": "token", "data": json.dumps({"content": token}, ensure_ascii=False)}

            # 4. Send sources
            sources = [
                {"question": r["question"], "score": r["score"], "category": r["category"]}
                for r in results
            ]
            yield {"event": "sources", "data": json.dumps({"sources": sources}, ensure_ascii=False)}

            # 5. Done
            yield {"event": "done", "data": "{}"}

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            yield {
                "event": "error",
                "data": json.dumps({"message": str(e)}, ensure_ascii=False),
            }

    async def process_query_sync(self, query: str, top_k: int = 5) -> dict:
        """Non-streaming RAG pipeline. Returns complete response."""
        results = self.retriever.search(query, top_k=top_k)

        if results:
            context = self._build_context(results)
            system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
        else:
            system_prompt = NO_CONTEXT_PROMPT

        answer = await self.llm.generate_response(system_prompt, query)

        sources = [
            {"question": r["question"], "score": r["score"], "category": r["category"]}
            for r in results
        ]

        return {"answer": answer, "sources": sources}
