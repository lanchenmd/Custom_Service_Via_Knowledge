"""
敏感信息过滤模块
对回答中的电话号码、地址、身份证等进行脱敏处理
"""

import re


class SensitiveFilter:
    """敏感信息过滤器"""

    # 手机号：1开头的11位数字
    PHONE_PATTERN = re.compile(r'1[3-9]\d{9}')

    # 座机：区号+号码
    TEL_PATTERN = re.compile(r'0\d{2,3}-?\d{7,8}')

    # 身份证号：18位
    ID_PATTERN = re.compile(r'\d{17}[\dXx]')

    # 邮箱
    EMAIL_PATTERN = re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')

    def filter(self, text: str) -> str:
        """
        对文本中的敏感信息进行脱敏

        Args:
            text: 原始文本

        Returns:
            脱敏后的文本
        """
        if not text:
            return text

        # 手机号脱敏：138****5678
        text = self.PHONE_PATTERN.sub(self._mask_phone, text)

        # 座机脱敏：021-****7890
        text = self.TEL_PATTERN.sub(self._mask_tel, text)

        # 身份证脱敏：310***********1234
        text = self.ID_PATTERN.sub(self._mask_id, text)

        # 邮箱脱敏：a****@example.com
        text = self.EMAIL_PATTERN.sub(self._mask_email, text)

        return text

    def _mask_phone(self, match: re.Match) -> str:
        """手机号脱敏：保留前3位和后4位"""
        phone = match.group()
        if len(phone) == 11:
            return phone[:3] + '****' + phone[-4:]
        return '****'

    def _mask_tel(self, match: re.Match) -> str:
        """座机脱敏：隐藏后4位"""
        tel = match.group()
        if len(tel) >= 4:
            # 保留区号部分，隐藏号码后4位
            visible_len = len(tel) - 4
            return tel[:visible_len] + '****'
        return '****'

    def _mask_id(self, match: re.Match) -> str:
        """身份证脱敏：保留前3位和后4位"""
        id_num = match.group()
        if len(id_num) == 18:
            return id_num[:3] + '***********' + id_num[-4:]
        return '****'

    def _mask_email(self, match: re.Match) -> str:
        """邮箱脱敏：保留首字符和域名"""
        email = match.group()
        at_idx = email.find('@')
        if at_idx > 1:
            username = email[:1] + '****'
            domain = email[at_idx:]
            return username + domain
        return '****'

    def has_sensitive_info(self, text: str) -> bool:
        """检查文本是否包含敏感信息"""
        if not text:
            return False
        return bool(
            self.PHONE_PATTERN.search(text) or
            self.TEL_PATTERN.search(text) or
            self.ID_PATTERN.search(text) or
            self.EMAIL_PATTERN.search(text)
        )
