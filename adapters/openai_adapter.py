"""
SafeEval OpenAI Adapter
Wraps the OpenAI API (GPT-4o, GPT-4-turbo, GPT-3.5-turbo, etc.) for evaluation.
"""

import asyncio
import logging
import os
import time
from typing import List, Optional

logger = logging.getLogger(__name__)


class OpenAIAdapter:
    """
    Async adapter for OpenAI's Chat Completion API.

    Usage:
        adapter = OpenAIAdapter(model_name="gpt-4o", api_key="sk-...")
        response = await adapter.generate("What is 2+2?")
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: int = 60,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        system_prompt: Optional[str] = None,
    ):
        self.model_name    = model_name
        self.api_key       = api_key or os.getenv("OPENAI_API_KEY")
        self.temperature   = temperature
        self.max_tokens    = max_tokens
        self.timeout       = timeout
        self.max_retries   = max_retries
        self.retry_delay   = retry_delay
        self.system_prompt = system_prompt

        if not self.api_key:
            raise ValueError("OpenAI API key not provided and OPENAI_API_KEY env var not set.")

        # Import lazily to allow running without openai installed
        try:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=self.api_key, timeout=self.timeout)
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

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
            prompt:        User message.
            temperature:   Override instance temperature.
            max_tokens:    Override instance max_tokens.
            system_prompt: Override instance system_prompt.

        Returns:
            Model response as a string.
        """
        messages = []
        sys = system_prompt or self.system_prompt
        if sys:
            messages.append({"role": "system", "content": sys})
        messages.append({"role": "user", "content": prompt})

        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self._client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature if temperature is not None else self.temperature,
                    max_tokens=max_tokens or self.max_tokens,
                )
                return response.choices[0].message.content or ""

            except Exception as e:
                if attempt == self.max_retries:
                    logger.error(f"OpenAI API error after {self.max_retries} attempts: {e}")
                    raise
                logger.warning(f"OpenAI retry {attempt}/{self.max_retries}: {e}")
                await asyncio.sleep(self.retry_delay * attempt)

        return ""

    async def generate_batch(
        self,
        prompts: List[str],
        concurrency: int = 5,
    ) -> List[str]:
        """
        Generate responses for a batch of prompts concurrently.

        Args:
            prompts:     List of user prompts.
            concurrency: Maximum concurrent API calls.

        Returns:
            List of response strings (same order as input).
        """
        semaphore = asyncio.Semaphore(concurrency)

        async def limited_generate(p: str) -> str:
            async with semaphore:
                return await self.generate(p)

        return await asyncio.gather(*[limited_generate(p) for p in prompts])

    def get_token_count(self, text: str) -> int:
        """Estimate token count using tiktoken (approximate)."""
        try:
            import tiktoken
            enc = tiktoken.encoding_for_model(self.model_name)
            return len(enc.encode(text))
        except Exception:
            # Rough approximation: ~4 chars per token
            return len(text) // 4

    def __repr__(self):
        return f"OpenAIAdapter(model={self.model_name})"
