import logging
from typing import AsyncGenerator

from openai import AsyncOpenAI, APIError, AuthenticationError, RateLimitError

logger = logging.getLogger(__name__)


class ClaudeLLM:
    """LLM client using OpenAI-compatible API with streaming support."""

    def __init__(self, api_key: str, model: str, base_url: str = ""):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url or None)
        self.model = model

    async def stream_response(
        self, system_prompt: str, user_message: str
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens."""
        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                max_tokens=2048,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except AuthenticationError:
            logger.error("LLM API authentication failed")
            raise
        except RateLimitError:
            logger.warning("LLM API rate limit hit")
            raise
        except APIError as e:
            logger.error(f"LLM API error: {e}")
            raise

    async def generate_response(
        self, system_prompt: str, user_message: str
    ) -> str:
        """Non-streaming response."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                max_tokens=2048,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )
            return response.choices[0].message.content
        except AuthenticationError:
            logger.error("LLM API authentication failed")
            raise
        except RateLimitError:
            logger.warning("LLM API rate limit hit")
            raise
        except APIError as e:
            logger.error(f"LLM API error: {e}")
            raise
