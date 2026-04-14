"""
意图识别与路由模块
根据用户问题判断意图类型，分流到不同处理流程
"""

import logging
import re

from .llm import ClaudeLLM

logger = logging.getLogger(__name__)

# 意图关键词映射（纯规则，无需 LLM）
INTENT_KEYWORDS = {
    "product": [
        "钢材", "产品", "规格", "型号", "材质", "牌号", "分类", "种类", "经营", "有哪些", "什么钢",
        "螺纹钢", "线材", "盘螺", "热轧", "冷轧", "中厚板", "花纹板", "镀锌板",
        "H型钢", "工字钢", "槽钢", "角钢", "无缝管", "焊管", "方矩管",
        "不锈钢", "特种钢", "碳钢", "合金钢", "你们卖", "你们有", "你们经营"
    ],
    "price": [
        "价格", "多少钱", "报价", "价位", "吨价", "单价", "成本", "贵不贵", "便宜",
        "多少钱一吨", "报价多少", "价格多少", "出厂价", "批发价", "市场价"
    ],
    "order": [
        "订单", "下单", "订购", "购买", "采购", "交货", "发货", "库存", "现货", "起订量",
        "怎么买", "如何订购", "能订吗", "有货吗", "库存", "交期", "货期", "什么时候能发"
    ],
    "quality": [
        "质量", "标准", "证书", "合格证", "质检", "材质证明", "国标", "GB",
        "检测", "检验", "认证", "质保", "质量怎么样", "合格吗", "保证"
    ],
    "logistics": [
        "物流", "运输", "运费", "送货", "配送", "到货", "自提", "车队",
        "怎么发货", "能送货吗", "运费多少", "几天到", "什么时候到", "送货上门"
    ],
    "complaint": [
        "投诉", "差评", "太差", "不满意", "质量问题", "退货", "退款", "索赔",
        "不行", "垃圾", "烂", "坏", "破", "锈", "有问题", "不达标", "要投诉"
    ],
    "chitchat": [
        "你好", "您好", "谢谢", "辛苦了", "拜拜", "再见", "好的", "知道了",
        "hi", "hello", "thanks", "thank", "bye", "好的好的", "好嘞", "行", "嗯"
    ],
}

INTENT_PROMPT = """你是一个意图分类器。判断用户问题的意图类型，只能返回以下一个词：
- product: 产品咨询（如"螺纹钢规格"、"有哪些钢材"）
- price: 价格咨询（如"螺纹钢多少钱"、"报价"）
- order: 订单相关（如"下单"、"交货周期"）
- quality: 质量标准（如"质量标准"、"合格证"）
- logistics: 物流运输（如"发货"、"运费"）
- complaint: 投诉建议（如"投诉"、"太差了"）
- chitchat: 闲聊问候（如"你好"、"谢谢"）
- unknown: 无法识别

用户问题：{query}

只输出意图类型，不要解释。"""

CHITCHAT_PROMPT = """你是一位友好的钢贸客服助手。客户只是简单的问候或闲聊，请简短友好地回复，不要过长。

客户说：{query}

简短友好地回复："""

# 闲聊回复规则（无需调用 LLM）
CHITCHAT_RESPONSES = {
    "你好": "您好！很高兴为您服务，请问有什么关于钢材的问题可以帮您解答？",
    "您好": "您好！很高兴为您服务，请问有什么关于钢材的问题可以帮您解答？",
    "hello": "Hello! How can I help you today?",
    "hi": "Hi there! What can I assist you with today?",
    "谢谢": "不客气！请问还有其他问题吗？",
    "thanks": "You're welcome! Is there anything else I can help you with?",
    "辛苦了": "不辛苦，为您服务是我们的荣幸！请问还有什么需要帮忙的？",
    "拜拜": "再见！祝您工作顺利，如有需要随时联系我们。",
    "再见": "再见！祝您工作顺利，如有需要随时联系我们。",
    "好的": "好的！请问还有其他问题吗？",
    "知道了": "好的！请问还有其他问题吗？",
}

CHITCHAT_GENERIC = "您好！很高兴为您服务。请问有什么关于钢材产品、价格、订单等问题可以帮您解答？"


class IntentClassifier:
    """意图分类器 - 纯规则匹配，无需 LLM"""

    def __init__(self, llm: ClaudeLLM = None):
        # llm 参数保留但不再使用（兼容旧代码）
        pass

    def classify(self, query: str) -> str:
        """纯规则判断意图类型"""
        query_lower = query.lower().strip()

        # 关键词快速匹配
        for intent, keywords in INTENT_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query_lower:
                    logger.info(f"Intent classified: {intent} (keyword: {keyword})")
                    return intent

        # 无法识别，默认走 RAG
        logger.info("Intent: unknown, defaulting to rag")
        return "unknown"

    def classify_chitchat_response(self, query: str) -> str:
        """生成闲聊回复（规则匹配，无需 LLM 调用）"""
        query_lower = query.lower().strip()

        # 精确匹配
        if query_lower in CHITCHAT_RESPONSES:
            return CHITCHAT_RESPONSES[query_lower]

        # 包含匹配
        for key, response in CHITCHAT_RESPONSES.items():
            if key in query_lower:
                return response

        # 默认回复
        return CHITCHAT_GENERIC


# 意图路由处理结果
class RouteResult:
    def __init__(self, route_type: str, intent: str = None, message: str = None, context: str = None):
        self.route_type = route_type  # "rag", "transfer", "chitchat"
        self.intent = intent
        self.message = message
        self.context = context

    def is_rag(self) -> bool:
        return self.route_type == "rag"

    def is_transfer(self) -> bool:
        return self.route_type == "transfer"

    def is_chitchat(self) -> bool:
        return self.route_type == "chitchat"


class IntentRouter:
    """意图路由器 - 根据意图类型分流"""

    TRANSFER_MESSAGE = """感谢您的反馈，您的问题我们已经记录。

为更好地解决您的问题，请您拨打客服热线：400-XXX-XXXX（工作时间：周一至周五 9:00-18:00）

我们会在第一时间处理您的问题，感谢您的理解与支持！"""

    def __init__(self, classifier: IntentClassifier):
        self.classifier = classifier

    def route(self, query: str, results: list = None) -> RouteResult:
        """
        根据意图类型路由到不同处理流程

        Args:
            query: 用户问题
            results: RAG 检索结果

        Returns:
            RouteResult: 包含路由类型和处理所需信息
        """
        intent = self.classifier.classify(query)
        logger.info(f"Routed intent: {intent}")

        if intent == "complaint":
            # 投诉类转人工
            return RouteResult(
                route_type="transfer",
                intent=intent,
                message=self.TRANSFER_MESSAGE
            )

        elif intent == "chitchat":
            # 闲聊类
            return RouteResult(
                route_type="chitchat",
                intent=intent,
                message=self.classifier.classify_chitchat_response(query)
            )

        else:
            # 产品、价格、订单、质量、物流等，都走 RAG
            return RouteResult(
                route_type="rag",
                intent=intent
            )
