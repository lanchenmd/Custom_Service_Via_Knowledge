"""
RAG Pipeline 测试
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from rag.pipeline import RAGPipeline
from rag.filter import SensitiveFilter
from rag.cache import ResponseCache
from rag.intent import IntentClassifier


class TestRAGPipeline:
    """测试 RAGPipeline 类"""

    def setup_method(self):
        """每个测试方法前执行"""
        self.mock_retriever = Mock()
        self.mock_llm = Mock()

        # 配置 mock retriever
        self.mock_retriever.search.return_value = [
            {"id": "1", "question": "问题1", "answer": "回答1", "score": 0.8, "category": "产品知识"}
        ]

        # 配置 mock llm
        self.mock_llm.default_model = "MiniMax-M2.7"
        self.mock_llm.generate_response_from_messages = AsyncMock(return_value="这是一个测试回答")

    def test_build_context(self):
        """测试 context 构建"""
        pipeline = RAGPipeline(
            retriever=self.mock_retriever,
            llm=self.mock_llm,
        )

        results = [
            {"question": "Q1", "answer": "A1", "score": 0.8},
            {"question": "Q2", "answer": "A2", "score": 0.6},
        ]

        context = pipeline._build_context(results)
        assert "Q1" in context
        assert "A1" in context
        assert "Q2" in context
        assert "A2" in context

    def test_build_context_truncation(self):
        """测试 context 长度限制"""
        pipeline = RAGPipeline(
            retriever=self.mock_retriever,
            llm=self.mock_llm,
            max_context_length=50,  # 很小的限制
        )

        results = [
            {"question": "Q" * 100, "answer": "A" * 100, "score": 0.8},
        ]

        context = pipeline._build_context(results)
        # 应该被截断
        assert len(context) <= 100

    def test_filter_answer(self):
        """测试敏感信息过滤"""
        pipeline = RAGPipeline(
            retriever=self.mock_retriever,
            llm=self.mock_llm,
            sensitive_filter=SensitiveFilter(),
        )

        answer = "联系电话：13812345678"
        filtered = pipeline._filter_answer(answer)
        assert "138****5678" in filtered
        assert "13812345678" not in filtered

    def test_select_model_light(self):
        """测试轻量模型选择"""
        pipeline = RAGPipeline(
            retriever=self.mock_retriever,
            llm=self.mock_llm,
        )

        with patch('rag.pipeline.settings') as mock_settings:
            mock_settings.LLM_USE_LIGHT_FOR_SIMPLE = True
            mock_settings.LLM_MODEL_LIGHT = "MiniMax-Haiku"
            mock_settings.LLM_MODEL_PRIMARY = "MiniMax-M2.7"

            model = pipeline._select_model("chitchat")
            assert model == "MiniMax-Haiku"

    def test_select_model_primary(self):
        """测试主力模型选择"""
        pipeline = RAGPipeline(
            retriever=self.mock_retriever,
            llm=self.mock_llm,
        )

        with patch('rag.pipeline.settings') as mock_settings:
            mock_settings.LLM_USE_LIGHT_FOR_SIMPLE = True
            mock_settings.LLM_MODEL_LIGHT = "MiniMax-Haiku"
            mock_settings.LLM_MODEL_PRIMARY = "MiniMax-M2.7"

            model = pipeline._select_model("product")
            assert model == "MiniMax-M2.7"

    def test_intent_classifier_init(self):
        """测试意图分类器初始化"""
        classifier = IntentClassifier()
        # 纯规则，不需要 LLM
        assert classifier.classify("你好") == "chitchat"
        assert classifier.classify("报价多少") == "price"


class TestRAGPipelineProcessQuerySync:
    """测试 RAGPipeline.process_query_sync 方法"""

    @pytest.mark.asyncio
    async def test_chitchat_route(self):
        """测试闲聊路由（不走 LLM）"""
        mock_retriever = Mock()
        mock_llm = Mock()
        mock_llm.default_model = "MiniMax-M2.7"

        pipeline = RAGPipeline(
            retriever=mock_retriever,
            llm=mock_llm,
            intent_classifier=IntentClassifier(),
        )

        result = await pipeline.process_query_sync("你好")

        assert result["route_type"] == "chitchat"
        assert result["intent"] == "chitchat"
        # 闲聊不需要调用 retriever
        mock_retriever.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_complaint_route(self):
        """测试投诉路由（转人工）"""
        mock_retriever = Mock()
        mock_llm = Mock()

        pipeline = RAGPipeline(
            retriever=mock_retriever,
            llm=mock_llm,
            intent_classifier=IntentClassifier(),
        )

        result = await pipeline.process_query_sync("太差了，投诉")

        assert result["route_type"] == "transfer"
        assert result["intent"] == "complaint"
        assert "400" in result["answer"]
