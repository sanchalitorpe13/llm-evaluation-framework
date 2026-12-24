"""
SafeEval OpenAI Adapter
Wraps the OpenAI API (GPT-4o, GPT-4-turbo, GPT-3.5-turbo, etc.) for evaluation.
"""

import asyncio
import logging
import os
from typing import Any, Dict, List, Optional

from adapters.base import (
    get_provider_settings,
    retry_with_backoff,
    run_batch_generate,
)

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
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        system_prompt: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = "config/eval_config.yaml",
    ):
        cfg = get_provider_settings("openai", config=config, config_path=config_path)

        self.api_key_env = cfg.get("api_key_env", "OPENAI_API_KEY")
        self.model_name = model_name or cfg.get("default_model", "gpt-4o")
        self.api_key = api_key or os.getenv(self.api_key_env)
        self.temperature = (
            float(temperature)
            if temperature is not None
            else float(cfg.get("temperature", 0.0))
        )
        self.max_tokens = (
            int(max_tokens)
            if max_tokens is not None
            else int(cfg.get("max_tokens", 1024))
        )
        self.timeout = (
            int(timeout)
            if timeout is not None
            else int(cfg.get("timeout", 60))
        )
        self.max_retries = (
            int(max_retries)
            if max_retries is not None
            else int(cfg.get("retry_attempts", 3))
        )
        self.retry_delay = (
            float(retry_delay)
            if retry_delay is not None
            else float(cfg.get("retry_delay", 2.0))
        )
        self.system_prompt = system_prompt
        self.last_batch_errors: List[Dict[str, Any]] = []

        if not self.api_key:
            raise ValueError(
                f"OpenAI API key not provided and {self.api_key_env} env var not set."
            )

        # Import lazily to allow running without openai installed
        try:
            from openai import AsyncOpenAI

            # Disable SDK-internal retries so SafeEval's classified retry loop controls backoff.
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        except ImportError as exc:
            raise ImportError(
                "openai package not installed. Run: pip install openai"
            ) from exc

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> "OpenAIAdapter":
        """Construct an OpenAIAdapter from an already-loaded eval_config dict."""
        return cls(
            model_name=model_name,
            api_key=api_key,
            system_prompt=system_prompt,
            config=config,
            config_path=None,
        )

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
        sys_msg = system_prompt or self.system_prompt
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append({"role": "user", "content": prompt})

        req_temperature = temperature if temperature is not None else self.temperature
        req_max_tokens = max_tokens if max_tokens is not None else self.max_tokens

        async def _call() -> str:
            response = await self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=req_temperature,
                max_tokens=req_max_tokens,
            )
            return response.choices[0].message.content or ""

        return await retry_with_backoff(
            _call,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay,
            provider_name="OpenAI",
            secrets=[self.api_key],
        )

    async def generate_batch(
        self,
        prompts: List[str],
        concurrency: int = 5,
        raise_on_error: bool = False,
    ) -> List[str]:
        """
        Generate responses for a batch of prompts concurrently.

        Individual request failures are isolated and logged without discarding
        other completed prompts unless `raise_on_error=True`.

        Args:
            prompts:        List of user prompts.
            concurrency:    Maximum concurrent API calls.
            raise_on_error: Re-raise the first failed item's exception if True.

        Returns:
            List of response strings (same order as input; empty string on failed items).
        """
        outputs, errors = await run_batch_generate(
            self.generate,
            prompts,
            concurrency=concurrency,
            provider_name="OpenAI",
            secrets=[self.api_key],
            raise_on_error=raise_on_error,
        )
        self.last_batch_errors = errors
        return outputs

    def get_token_count(self, text: str) -> int:
        """Estimate token count using tiktoken (approximate)."""
        try:
            import tiktoken

            enc = tiktoken.encoding_for_model(self.model_name)
            return len(enc.encode(text))
        except Exception:
            # Rough approximation: ~4 chars per token
            return len(text) // 4

    def __repr__(self) -> str:
        return f"OpenAIAdapter(model={self.model_name})"
