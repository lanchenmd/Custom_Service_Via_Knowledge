import logging
from typing import AsyncGenerator

import anthropic
from anthropic import APIError, AuthenticationError, RateLimitError

logger = logging.getLogger(__name__)


class ClaudeLLM:
    """LLM client using Anthropic SDK with streaming support and model switching."""

    def __init__(self, api_key: str, model: str, base_url: str = ""):
        self.client = anthropic.Anthropic(
            api_key=api_key,
            base_url=base_url if base_url else None,
        )
        self.default_model = model

    async def stream_response(
        self, system_prompt: str, user_message: str, model: str = None
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens with optional model override."""
        target_model = model or self.default_model
        try:
            with self.client.messages.stream(
                model=target_model,
                max_tokens=2048,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_message},
                ],
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except AuthenticationError:
            logger.error("LLM API authentication failed")
            raise
        except RateLimitError:
            logger.warning("LLM API rate limit hit")
            raise
        except APIError as e:
            logger.error(f"LLM API error: {e}")
            raise

    async def stream_messages(
        self, messages: list[dict], model: str = None
    ) -> AsyncGenerator[str, None]:
        """Stream response tokens with full messages array (supports multi-turn)."""
        target_model = model or self.default_model
        try:
            # Extract system prompt from messages if present
            system_prompt = ""
            new_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    system_prompt = msg["content"]
                else:
                    new_messages.append(msg)

            with self.client.messages.stream(
                model=target_model,
                max_tokens=2048,
                system=system_prompt,
                messages=new_messages,
            ) as stream:
                for text in stream.text_stream:
                    yield text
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
        self, system_prompt: str, user_message: str, model: str = None
    ) -> str:
        """Non-streaming response with optional model override."""
        target_model = model or self.default_model
        try:
            message = self.client.messages.create(
                model=target_model,
                max_tokens=2048,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_message},
                ],
            )
            # Handle MiniMax ThinkingBlock - find the text block
            for block in message.content:
                if hasattr(block, 'text'):
                    return block.text
            return str(message.content[0])
        except AuthenticationError:
            logger.error("LLM API authentication failed")
            raise
        except RateLimitError:
            logger.warning("LLM API rate limit hit")
            raise
        except APIError as e:
            logger.error(f"LLM API error: {e}")
            raise

    async def generate_response_from_messages(
        self, messages: list[dict], model: str = None
    ) -> str:
        """Non-streaming response with full messages array (supports multi-turn)."""
        target_model = model or self.default_model
        try:
            # Extract system prompt from messages if present
            system_prompt = ""
            new_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    system_prompt = msg["content"]
                else:
                    new_messages.append(msg)

            message = self.client.messages.create(
                model=target_model,
                max_tokens=2048,
                system=system_prompt,
                messages=new_messages,
            )
            # Handle MiniMax ThinkingBlock - find the text block
            for block in message.content:
                if hasattr(block, 'text'):
                    return block.text
            return str(message.content[0])
        except AuthenticationError:
            logger.error("LLM API authentication failed")
            raise
        except RateLimitError:
            logger.warning("LLM API rate limit hit")
            raise
        except APIError as e:
            logger.error(f"LLM API error: {e}")
            raise
