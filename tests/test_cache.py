"""
回答缓存测试
"""

import pytest
import time
from rag.cache import ResponseCache


class TestResponseCache:
    """测试 ResponseCache 类"""

    def setup_method(self):
        """每个测试方法前执行"""
        self.cache = ResponseCache(max_size=3, ttl_seconds=1)

    def test_set_and_get(self):
        """测试基本存取"""
        self.cache.set("问题1", "回答1")
        assert self.cache.get("问题1") == "回答1"

    def test_cache_miss(self):
        """测试缓存未命中"""
        assert self.cache.get("不存在的问题") is None

    def test_same_query(self):
        """测试相同问题"""
        self.cache.set("问题", "回答")
        assert self.cache.get("问题") == "回答"
        # MD5哈希应该一致
        assert self.cache.get("问题") == self.cache.get("问题")

    def test_eviction(self):
        """测试缓存淘汰（max_size=3）"""
        self.cache.set("问题1", "回答1")
        self.cache.set("问题2", "回答2")
        self.cache.set("问题3", "回答3")
        # 缓存已满，再添加会淘汰最老的
        self.cache.set("问题4", "回答4")
        # 问题1应该被淘汰
        assert self.cache.get("问题1") is None
        # 问题2和问题3应该还在
        assert self.cache.get("问题2") == "回答2"
        assert self.cache.get("问题3") == "回答3"

    def test_ttl_expiration(self):
        """测试 TTL 过期"""
        self.cache.set("问题", "回答")
        assert self.cache.get("问题") == "回答"
        # 等待1秒以上
        time.sleep(1.1)
        assert self.cache.get("问题") is None

    def test_clear(self):
        """测试清空缓存"""
        self.cache.set("问题1", "回答1")
        self.cache.set("问题2", "回答2")
        assert self.cache.size() == 2
        self.cache.clear()
        assert self.cache.size() == 0

    def test_size(self):
        """测试缓存大小"""
        assert self.cache.size() == 0
        self.cache.set("问题1", "回答1")
        assert self.cache.size() == 1
        self.cache.set("问题2", "回答2")
        assert self.cache.size() == 2

    def test_different_queries(self):
        """测试不同问题不同缓存"""
        self.cache.set("问题A", "回答A")
        self.cache.set("问题B", "回答B")
        assert self.cache.get("问题A") == "回答A"
        assert self.cache.get("问题B") == "回答B"
