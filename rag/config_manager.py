"""
配置管理器
支持运行时动态调整配置参数
"""

import logging
import threading
from typing import Any, Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    配置管理器 - 支持运行时动态调整配置
    使用线程锁保证并发安全
    """

    _instance: Optional['ConfigManager'] = None
    _lock = threading.Lock()

    def __new__(cls):
        """单例模式"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, '_initialized'):
            self._config: Dict[str, Any] = {}
            self._history: list[Dict[str, Any]] = []  # 配置变更历史
            self._initialized = True
            logger.info("ConfigManager initialized")

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        return self._config.get(key, default)

    def set(self, key: str, value: Any, reason: str = "") -> None:
        """
        设置配置值并记录变更历史

        Args:
            key: 配置键
            value: 配置值
            reason: 变更原因（可选）
        """
        old_value = self._config.get(key)
        if old_value == value:
            return  # 值未变化，不记录

        self._config[key] = value
        self._history.append({
            "timestamp": datetime.now().isoformat(),
            "key": key,
            "old_value": old_value,
            "new_value": value,
            "reason": reason
        })
        logger.info(f"Config updated: {key} = {value} (reason: {reason})")

    def get_all(self) -> Dict[str, Any]:
        """获取所有配置"""
        return self._config.copy()

    def get_history(self, limit: int = 10) -> list:
        """获取配置变更历史"""
        return self._history[-limit:]

    def reset(self) -> None:
        """重置所有配置"""
        self._config.clear()
        self._history.append({
            "timestamp": datetime.now().isoformat(),
            "action": "reset_all",
            "reason": "Configuration reset"
        })
        logger.info("ConfigManager reset")


# 全局配置管理器实例
config_manager = ConfigManager()
