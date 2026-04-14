"""
回答缓存模块
对热点问题（高相似度匹配）缓存回答，降低 API 调用
"""

import logging
import hashlib
import time
from typing import Optional

logger = logging.getLogger(__name__)


class ResponseCache:
    """回答缓存 - 基于问题文本哈希"""

    def __init__(self, max_size: int = 100, ttl_seconds: int = 3600):
        """
        Args:
            max_size: 最大缓存条目数
            ttl_seconds: 缓存有效期（秒）
        """
        self._cache = {}
        self._timestamps = {}
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds

    def _make_key(self, query: str) -> str:
        """生成缓存键（问题的MD5哈希）"""
        return hashlib.md5(query.encode('utf-8')).hexdigest()

    def get(self, query: str) -> Optional[str]:
        """获取缓存的回答"""
        key = self._make_key(query)
        entry = self._cache.get(key)

        if entry is None:
            logger.debug(f"Cache miss: {query[:20]}...")
            return None

        # 检查是否过期
        if time.time() - self._timestamps.get(key, 0) > self.ttl_seconds:
            logger.debug(f"Cache expired: {query[:20]}...")
            self._cache.pop(key, None)
            self._timestamps.pop(key, None)
            return None

        logger.info(f"Cache hit: {query[:20]}...")
        return entry

    def set(self, query: str, answer: str) -> None:
        """设置缓存"""
        key = self._make_key(query)

        # 如果缓存已满，删除最老的条目
        if len(self._cache) >= self.max_size:
            oldest_key = min(self._timestamps, key=self._timestamps.get)
            self._cache.pop(oldest_key, None)
            self._timestamps.pop(oldest_key, None)
            logger.debug(f"Cache full, evicted: {oldest_key}")

        self._cache[key] = answer
        self._timestamps[key] = time.time()
        logger.debug(f"Cache set: {query[:20]}...")

    def clear(self) -> None:
        """清空缓存"""
        self._cache.clear()
        self._timestamps.clear()
        logger.info("Cache cleared")

    def size(self) -> int:
        """获取缓存大小"""
        return len(self._cache)
