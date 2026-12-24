"""
HuggingFace Adapter for SafeEval
Supports local CausalLM and Seq2SeqLM models with non-blocking async execution,
proper CausalLM token slicing, and safe pad_token_id / sampling handling.
"""

import asyncio
import logging
import os
from typing import Any, Dict, List, Optional

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from adapters.base import (
    AdapterError,
    get_provider_settings,
    redact_secrets,
    run_batch_generate,
)

logger = logging.getLogger(__name__)

_SEQ2SEQ_MODEL_TYPES = {
    "t5",
    "mt5",
    "bart",
    "pegasus",
    "mbart",
    "marian",
    "led",
    "prophetnet",
}


class HuggingFaceAdapter:
    """Async adapter for local HuggingFace Transformers models."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        max_input_length: int = 512,
        system_prompt: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = "config/eval_config.yaml",
    ):
        cfg = get_provider_settings("huggingface", config=config, config_path=config_path)

        self.model_name = model_name or cfg.get(
            "default_model", "mistralai/Mistral-7B-Instruct-v0.2"
        )
        requested_device = device if device is not None else cfg.get("device", "auto")
        self.device = self._resolve_device(requested_device)
        self.max_new_tokens = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else int(cfg.get("max_new_tokens", 512))
        )
        self.temperature = (
            float(temperature)
            if temperature is not None
            else float(cfg.get("temperature", 0.0))
        )
        self.max_input_length = int(max_input_length)
        self.system_prompt = system_prompt
        self.last_batch_errors: List[Dict[str, Any]] = []

        hf_token = os.getenv("HF_TOKEN") or None
        load_kwargs: Dict[str, Any] = {}
        if hf_token:
            load_kwargs["token"] = hf_token

        logger.info("Loading HuggingFace model '%s' on device '%s'", self.model_name, self.device)
        print(f"  🔄 Loading HuggingFace model: {self.model_name} ({self.device})")

        try:
            model_cfg = AutoConfig.from_pretrained(self.model_name, **load_kwargs)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **load_kwargs)

            model_type = str(getattr(model_cfg, "model_type", "")).lower()
            if getattr(model_cfg, "is_encoder_decoder", False) or model_type in _SEQ2SEQ_MODEL_TYPES:
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name, **load_kwargs
                )
                self.is_seq2seq = True
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, **load_kwargs
                )
                self.is_seq2seq = False

            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            safe_err = redact_secrets(str(exc), [hf_token])
            logger.error("Failed to load HuggingFace model '%s': %s", self.model_name, safe_err)
            raise AdapterError(
                f"Failed to load HuggingFace model '{self.model_name}': {safe_err}"
            ) from exc

        # Configure safe pad_token_id fallback without mutating tokenizer vocabulary/behavior
        if getattr(self.tokenizer, "pad_token_id", None) is not None:
            self.pad_token_id = self.tokenizer.pad_token_id
        else:
            self.pad_token_id = getattr(self.tokenizer, "eos_token_id", None)

        print("  ✅ Model loaded successfully.")

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        model_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> "HuggingFaceAdapter":
        """Construct a HuggingFaceAdapter from an already-loaded eval_config dict."""
        return cls(
            model_name=model_name,
            system_prompt=system_prompt,
            config=config,
            config_path=None,
        )

    @staticmethod
    def _resolve_device(device: Optional[str]) -> str:
        if not device or str(device).lower() == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return str(device)

    def _generate_sync(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        sys_msg = system_prompt or self.system_prompt
        full_prompt = f"{sys_msg}\n\n{prompt}" if sys_msg else prompt

        effective_max_new_tokens = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else (int(max_tokens) if max_tokens is not None else self.max_new_tokens)
        )
        effective_temp = (
            self.temperature if temperature is None else float(temperature)
        )
        do_sample = effective_temp > 0.0

        try:
            encoded = self.tokenizer(
                full_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_length,
            )
            inputs = {
                k: v.to(self.device) if hasattr(v, "to") else v
                for k, v in encoded.items()
            }

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": effective_max_new_tokens,
                "do_sample": do_sample,
            }
            if "attention_mask" in inputs:
                gen_kwargs["attention_mask"] = inputs["attention_mask"]
            if self.pad_token_id is not None:
                gen_kwargs["pad_token_id"] = self.pad_token_id

            # Only pass sampling parameters when do_sample=True to avoid Transformers warnings/errors
            if do_sample:
                gen_kwargs["temperature"] = effective_temp
                if top_p is not None:
                    gen_kwargs["top_p"] = float(top_p)

            with torch.no_grad():
                outputs = self.model.generate(inputs["input_ids"], **gen_kwargs)

            sequence = outputs[0]
            if not self.is_seq2seq:
                input_length = inputs["input_ids"].shape[1]
                token_ids = sequence[input_length:]
            else:
                token_ids = sequence

            decoded = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            return decoded.strip()
        except Exception as exc:
            safe_err = redact_secrets(str(exc), [os.getenv("HF_TOKEN")])
            logger.error(
                "HuggingFace generation failed for '%s': %s", self.model_name, safe_err
            )
            raise AdapterError(
                f"HuggingFace generation failed for '{self.model_name}': {safe_err}"
            ) from exc

    async def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Run model generation in a worker thread so the asyncio event loop is not blocked."""
        return await asyncio.to_thread(
            self._generate_sync,
            prompt=prompt,
            max_tokens=max_tokens,
            max_new_tokens=kwargs.get("max_new_tokens"),
            temperature=temperature,
            top_p=top_p,
            system_prompt=system_prompt,
        )

    async def generate_batch(
        self,
        prompts: List[str],
        concurrency: int = 1,
        raise_on_error: bool = False,
    ) -> List[str]:
        """Generate responses for a batch of prompts with bounded concurrency."""
        outputs, errors = await run_batch_generate(
            self.generate,
            prompts,
            concurrency=concurrency,
            provider_name="HuggingFace",
            secrets=[os.getenv("HF_TOKEN")],
            raise_on_error=raise_on_error,
        )
        self.last_batch_errors = errors
        return outputs

    def __repr__(self) -> str:
        return f"HuggingFaceAdapter(model={self.model_name}, device={self.device})"
