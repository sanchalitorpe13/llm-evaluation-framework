"""
SafeEval Anthropic Adapter
Wraps Anthropic's Messages API (Claude 3.5 Sonnet, Claude 3 Opus, etc.) for evaluation.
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


class AnthropicAdapter:
    """
    Async adapter for Anthropic's Messages API.

    Usage:
        adapter = AnthropicAdapter(model_name="claude-3-5-sonnet-20241022")
        response = await adapter.generate("What is the capital of France?")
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
        cfg = get_provider_settings("anthropic", config=config, config_path=config_path)

        self.api_key_env = cfg.get("api_key_env", "ANTHROPIC_API_KEY")
        self.model_name = model_name or cfg.get(
            "default_model", "claude-3-5-sonnet-20241022"
        )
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
                f"Anthropic API key not provided and {self.api_key_env} env var not set."
            )

        try:
            import anthropic

            # Pass timeout explicitly and disable SDK-internal retries so SafeEval's
            # classified retry loop handles exponential backoff consistently.
            self._client = anthropic.AsyncAnthropic(
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        except ImportError as exc:
            raise ImportError(
                "anthropic package not installed. Run: pip install anthropic"
            ) from exc

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> "AnthropicAdapter":
        """Construct an AnthropicAdapter from an already-loaded eval_config dict."""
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
            prompt:        User message content.
            temperature:   Override instance temperature.
            max_tokens:    Override max_tokens.
            system_prompt: Override instance system_prompt.

        Returns:
            Model response text.
        """
        sys_msg = system_prompt or self.system_prompt
        messages = [{"role": "user", "content": prompt}]

        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
            "messages": messages,
        }
        if sys_msg:
            kwargs["system"] = sys_msg

        async def _call() -> str:
            response = await self._client.messages.create(**kwargs)
            texts = [
                block.text
                for block in response.content
                if hasattr(block, "text")
            ]
            return "\n".join(texts)

        return await retry_with_backoff(
            _call,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay,
            provider_name="Anthropic",
            secrets=[self.api_key],
        )

    async def generate_batch(
        self,
        prompts: List[str],
        concurrency: int = 3,
        raise_on_error: bool = False,
    ) -> List[str]:
        """
        Generate responses for a batch of prompts with concurrency control.
        Individual request failures are isolated and logged without discarding
        other completed prompts unless `raise_on_error=True`.
        """
        outputs, errors = await run_batch_generate(
            self.generate,
            prompts,
            concurrency=concurrency,
            provider_name="Anthropic",
            secrets=[self.api_key],
            raise_on_error=raise_on_error,
        )
        self.last_batch_errors = errors
        return outputs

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

    def __repr__(self) -> str:
        return f"AnthropicAdapter(model={self.model_name})"
