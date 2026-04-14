"""
检索器测试
"""

import pytest
from rag.retriever import Retriever


class TestRetriever:
    """测试 Retriever 类"""

    def test_search_basic(self, mock_vector_store):
        """测试基本搜索功能"""
        # 修改 mock 返回值，使所有结果都高于默认阈值 0.3
        mock_vector_store.query.return_value = [
            {"id": "1", "question": "问题1", "answer": "回答1", "score": 0.8, "category": "产品知识"},
            {"id": "2", "question": "问题2", "answer": "回答2", "score": 0.6, "category": "价格报价"},
            {"id": "3", "question": "问题3", "answer": "回答3", "score": 0.5, "category": "订单交货"},
        ]
        retriever = Retriever(mock_vector_store, similarity_threshold=0.3)
        results = retriever.search("测试查询")

        # 应该返回所有结果（因为都高于0.3阈值）
        assert len(results) == 3
        assert results[0]["question"] == "问题1"

    def test_search_threshold_filter(self, mock_vector_store):
        """测试相似度阈值过滤"""
        retriever = Retriever(mock_vector_store, similarity_threshold=0.5)
        results = retriever.search("测试查询")

        # 应该只返回score >= 0.5的结果
        assert len(results) == 2
        assert all(r["score"] >= 0.5 for r in results)

    def test_search_no_results(self, mock_vector_store):
        """测试无结果情况"""
        mock_vector_store.query.return_value = [
            {"id": "1", "question": "问题", "answer": "回答", "score": 0.1, "category": "测试"}
        ]
        retriever = Retriever(mock_vector_store, similarity_threshold=0.3)
        results = retriever.search("测试查询")

        assert len(results) == 0

    def test_search_high_threshold(self, mock_vector_store):
        """测试高阈值无结果"""
        retriever = Retriever(mock_vector_store, similarity_threshold=0.9)
        results = retriever.search("测试查询")

        assert len(results) == 0

    def test_search_top_k(self, mock_vector_store):
        """测试 top_k 参数"""
        # Mock 应该根据 top_k 返回对应数量的结果
        def mock_query(query, top_k):
            all_items = [
                {"id": "1", "question": "问题1", "answer": "回答1", "score": 0.8, "category": "产品知识"},
                {"id": "2", "question": "问题2", "answer": "回答2", "score": 0.6, "category": "价格报价"},
                {"id": "3", "question": "问题3", "answer": "回答3", "score": 0.5, "category": "订单交货"},
            ]
            return all_items[:top_k]

        mock_vector_store.query.side_effect = mock_query
        retriever = Retriever(mock_vector_store, similarity_threshold=0.0)
        results = retriever.search("测试查询", top_k=2)

        # 验证 top_k 被正确传递
        mock_vector_store.query.assert_called_with("测试查询", top_k=2)
        # 返回2条结果
        assert len(results) == 2
