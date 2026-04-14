"""
敏感信息过滤器测试
"""

import pytest
from rag.filter import SensitiveFilter


class TestSensitiveFilter:
    """测试 SensitiveFilter 类"""

    def setup_method(self):
        """每个测试方法前执行"""
        self.filter = SensitiveFilter()

    def test_phone_mask(self):
        """测试手机号脱敏"""
        text = "联系电话：13812345678"
        result = self.filter.filter(text)
        assert result == "联系电话：138****5678"
        assert "13812345678" not in result

    def test_tel_mask(self):
        """测试座机脱敏"""
        text = "座机：021-12345678"
        result = self.filter.filter(text)
        assert "****" in result
        assert "12345678" not in result

    def test_email_mask(self):
        """测试邮箱脱敏"""
        text = "邮箱：test@example.com"
        result = self.filter.filter(text)
        # 邮箱被脱敏，但保留前缀文字
        assert "t****@example.com" in result
        assert "test" not in result

    def test_id_mask(self):
        """测试身份证脱敏"""
        text = "身份证：310101199001011234"
        result = self.filter.filter(text)
        assert "****" in result
        assert "1234" in result

    def test_multiple_sensitive(self):
        """测试多个敏感信息"""
        text = "手机：13912345678，座机：021-12345678，邮箱：test@example.com"
        result = self.filter.filter(text)
        assert "139****5678" in result
        assert "****" in result
        assert "t****@example.com" in result

    def test_no_sensitive(self):
        """测试无敏感信息"""
        text = "这是普通文本"
        result = self.filter.filter(text)
        assert result == text

    def test_empty_text(self):
        """测试空文本"""
        assert self.filter.filter("") == ""
        assert self.filter.filter(None) is None

    def test_has_sensitive_info(self):
        """测试敏感信息检测"""
        assert self.filter.has_sensitive_info("手机：13812345678") is True
        assert self.filter.has_sensitive_info("普通文本") is False
        assert self.filter.has_sensitive_info("") is False
        assert self.filter.has_sensitive_info(None) is False
