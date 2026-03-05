"""
SafeEval Anthropic Adapter
Wraps Anthropic's Messages API (Claude 3.5 Sonnet, Claude 3 Opus, etc.) for evaluation.
"""

import asyncio
import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)


class AnthropicAdapter:
    """
    Async adapter for Anthropic's Messages API.

    Usage:
        adapter = AnthropicAdapter(model_name="claude-3-5-sonnet-20241022")
        response = await adapter.generate("What is the capital of France?")
    """

    def __init__(
        self,
        model_name: str = "claude-3-5-sonnet-20241022",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: int = 60,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        system_prompt: Optional[str] = None,
    ):
        self.model_name    = model_name
        self.api_key       = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.temperature   = temperature
        self.max_tokens    = max_tokens
        self.timeout       = timeout
        self.max_retries   = max_retries
        self.retry_delay   = retry_delay
        self.system_prompt = system_prompt

        if not self.api_key:
            raise ValueError(
                "Anthropic API key not provided and ANTHROPIC_API_KEY env var not set."
            )

        try:
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

    async def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Generate a completion for the given prompt.

        Args:
            prompt:        User message content.
            temperature:   Override instance temperature.
            max_tokens:    Override max_tokens.
            system_prompt: Override instance system_prompt.

        Returns:
            Model response text.
        """
        sys = system_prompt or self.system_prompt
        messages = [{"role": "user", "content": prompt}]

        kwargs = {
            "model": self.model_name,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
            "messages": messages,
        }
        if sys:
            kwargs["system"] = sys

        for attempt in range(1, self.max_retries + 1):
            try:
                import anthropic
                response = await self._client.messages.create(**kwargs)
                # Extract text from content blocks
                texts = [
                    block.text for block in response.content
                    if hasattr(block, "text")
                ]
                return "\n".join(texts)

            except Exception as e:
                if attempt == self.max_retries:
                    logger.error(f"Anthropic API error after {self.max_retries} attempts: {e}")
                    raise
                logger.warning(f"Anthropic retry {attempt}/{self.max_retries}: {e}")
                await asyncio.sleep(self.retry_delay * attempt)

        return ""

    async def generate_batch(
        self,
        prompts: List[str],
        concurrency: int = 3,
    ) -> List[str]:
        """
        Generate responses for a batch of prompts with concurrency control.
        Anthropic recommends lower concurrency due to rate limits.
        """
        semaphore = asyncio.Semaphore(concurrency)

        async def limited_generate(p: str) -> str:
            async with semaphore:
                return await self.generate(p)

        return await asyncio.gather(*[limited_generate(p) for p in prompts])

    async def count_tokens(self, prompt: str) -> int:
        """Use Anthropic's token counting endpoint."""
        try:
            result = await self._client.messages.count_tokens(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
            )
            return result.input_tokens
        except Exception:
            # Rough fallback
            return len(prompt) // 4

    def __repr__(self):
        return f"AnthropicAdapter(model={self.model_name})"
