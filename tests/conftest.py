"""
pytest 配置和共享 fixtures
"""

import pytest
from unittest.mock import Mock, MagicMock


@pytest.fixture
def mock_vector_store():
    """创建 Mock VectorStore"""
    store = Mock()
    store.query.return_value = [
        {"id": "1", "question": "问题1", "answer": "回答1", "score": 0.8, "category": "产品知识"},
        {"id": "2", "question": "问题2", "answer": "回答2", "score": 0.6, "category": "价格报价"},
        {"id": "3", "question": "问题3", "answer": "回答3", "score": 0.2, "category": "订单交货"},
    ]
    store.count.return_value = 42
    return store


@pytest.fixture
def mock_llm():
    """创建 Mock LLM"""
    llm = Mock()
    llm.default_model = "MiniMax-M2.7"
    return llm
