"""
意图识别与路由测试
"""

import pytest
from rag.intent import IntentClassifier, IntentRouter, RouteResult


class TestIntentClassifier:
    """测试 IntentClassifier 类"""

    def setup_method(self):
        """每个测试方法前执行"""
        self.classifier = IntentClassifier()

    def test_product_intent(self):
        """测试产品咨询意图"""
        assert self.classifier.classify("你们卖什么钢材") == "product"
        assert self.classifier.classify("螺纹钢有哪些规格") == "product"
        assert self.classifier.classify("产品有哪些") == "product"

    def test_price_intent(self):
        """测试价格咨询意图"""
        # 使用不含"钢"的价格关键词
        assert self.classifier.classify("报价多少") == "price"
        assert self.classifier.classify("吨价") == "price"
        assert self.classifier.classify("多少钱") == "price"

    def test_order_intent(self):
        """测试订单相关意图"""
        assert self.classifier.classify("怎么下单") == "order"
        assert self.classifier.classify("有现货吗") == "order"
        assert self.classifier.classify("交货周期") == "order"

    def test_quality_intent(self):
        """测试质量标准意图"""
        assert self.classifier.classify("质量怎么样") == "quality"
        assert self.classifier.classify("执行什么标准") == "quality"
        assert self.classifier.classify("有合格证吗") == "quality"

    def test_logistics_intent(self):
        """测试物流运输意图"""
        assert self.classifier.classify("运费多少") == "logistics"
        assert self.classifier.classify("物流") == "logistics"
        assert self.classifier.classify("送货上门吗") == "logistics"

    def test_complaint_intent(self):
        """测试投诉建议意图"""
        assert self.classifier.classify("太差了，投诉") == "complaint"
        assert self.classifier.classify("要退货") == "complaint"
        assert self.classifier.classify("投诉你们") == "complaint"

    def test_chitchat_intent(self):
        """测试闲聊问候意图"""
        assert self.classifier.classify("你好") == "chitchat"
        assert self.classifier.classify("谢谢") == "chitchat"
        assert self.classifier.classify("再见") == "chitchat"

    def test_unknown_intent(self):
        """测试无法识别意图"""
        result = self.classifier.classify("今天天气不错")
        assert result == "unknown"


class TestIntentRouter:
    """测试 IntentRouter 类"""

    def setup_method(self):
        """每个测试方法前执行"""
        self.classifier = IntentClassifier()
        self.router = IntentRouter(self.classifier)

    def test_route_transfer(self):
        """测试投诉转人工"""
        result = self.router.route("太差了，投诉")
        assert result.is_transfer() is True
        assert result.intent == "complaint"
        assert "400" in result.message

    def test_route_chitchat(self):
        """测试闲聊路由"""
        result = self.router.route("你好")
        assert result.is_chitchat() is True
        assert result.intent == "chitchat"
        assert result.message != ""

    def test_route_rag(self):
        """测试RAG路由"""
        result = self.router.route("报价多少")
        assert result.is_rag() is True
        assert result.intent == "price"


class TestRouteResult:
    """测试 RouteResult 类"""

    def test_is_rag(self):
        """测试 is_rag 方法"""
        result = RouteResult(route_type="rag", intent="product")
        assert result.is_rag() is True
        assert result.is_transfer() is False
        assert result.is_chitchat() is False

    def test_is_transfer(self):
        """测试 is_transfer 方法"""
        result = RouteResult(route_type="transfer", intent="complaint")
        assert result.is_transfer() is True
        assert result.is_rag() is False

    def test_is_chitchat(self):
        """测试 is_chitchat 方法"""
        result = RouteResult(route_type="chitchat", intent="chitchat")
        assert result.is_chitchat() is True
        assert result.is_rag() is False
