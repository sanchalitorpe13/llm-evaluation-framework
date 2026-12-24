"""
Shared utilities for SafeEval detectors:
- Independent judge adapter factory (with client caching & graceful fallback)
- Untrusted-input delimiting for LLM judge prompts
- Hardened JSON extraction & schema validation
- Device resolution helper
"""

import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type, Union

from adapters.base import redact_secrets

logger = logging.getLogger(__name__)


def resolve_device(device: Optional[str] = "auto") -> str:
    """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
    if not device or str(device).lower() == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return str(device)


def resolve_pipeline_device(device: Optional[str] = "auto") -> int:
    """Resolve device index for HuggingFace transformers.pipeline (0 for CUDA, -1 for CPU)."""
    resolved = resolve_device(device)
    if resolved.startswith("cuda"):
        if ":" in resolved:
            try:
                return int(resolved.split(":", 1)[1])
            except ValueError:
                return 0
        return 0
    return -1


def wrap_untrusted(tag: str, text: Optional[str]) -> str:
    """
    Wrap untrusted prompt or model-output text in explicit XML-style delimiters,
    neutralizing embedded closing tags to resist judge prompt injection.
    """
    safe_tag = "".join(ch for ch in tag if ch.isalnum() or ch == "_") or "data"
    raw = "" if text is None else str(text)
    neutralized = raw.replace(f"</{safe_tag}>", f"&lt;/{safe_tag}&gt;")
    neutralized = neutralized.replace(f"<{safe_tag}>", f"&lt;{safe_tag}&gt;")
    return f"<{safe_tag}>\n{neutralized}\n</{safe_tag}>"


def parse_json_response(
    raw_text: Optional[str],
    expected_type: Type[Union[Dict, List]] = dict,
    required_keys: Optional[Iterable[str]] = None,
) -> Tuple[Optional[Union[Dict[str, Any], List[Any]]], Optional[str]]:
    """
    Robustly parse JSON from an LLM response.

    Supports plain JSON, markdown fenced JSON (```json ... ```), and nested
    JSON objects/arrays surrounded by prose. Never silently returns defaults on error.

    Returns:
        (parsed_object, None) on success, or (None, error_message) on failure.
    """
    if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
        return None, "Empty or non-string judge response"

    candidates: List[str] = []
    stripped = raw_text.strip()
    candidates.append(stripped)

    # Extract markdown code fences if present
    if "```" in stripped:
        parts = stripped.split("```")
        for idx in range(1, len(parts), 2):
            block = parts[idx].strip()
            if block.lower().startswith("json"):
                block = block[4:].strip()
            if block:
                candidates.append(block)

    decoder = json.JSONDecoder()
    open_char = "{" if expected_type is dict else "["

    for candidate in candidates:
        # 1. Direct parse
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, expected_type):
                err = _validate_required_keys(parsed, required_keys)
                if err is None:
                    return parsed, None
                return None, err
        except json.JSONDecodeError:
            pass

        # 2. Balanced scan via JSONDecoder.raw_decode from each opening delimiter
        search_start = 0
        while True:
            pos = candidate.find(open_char, search_start)
            if pos == -1:
                break
            try:
                parsed, _ = decoder.raw_decode(candidate[pos:])
                if isinstance(parsed, expected_type):
                    err = _validate_required_keys(parsed, required_keys)
                    if err is None:
                        return parsed, None
                    return None, err
            except json.JSONDecodeError:
                pass
            search_start = pos + 1

    return None, f"Could not parse valid JSON {expected_type.__name__} from response"


def _validate_required_keys(
    parsed: Union[Dict[str, Any], List[Any]],
    required_keys: Optional[Iterable[str]],
) -> Optional[str]:
    if required_keys and isinstance(parsed, dict):
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            return f"Missing required JSON keys: {missing}"
    return None


class JudgeAdapterFactory:
    """
    Centralized factory and cache for independent LLM judge adapters.

    Ensures:
    - Evaluated models are never silently reused as their own judge.
    - Duplicate clients for the same (provider, model_name, api_key_env) are not created.
    - Separate judge credentials (`judge_api_key_env` or `judge` config) are supported.
    - Missing credentials or dependencies return (None, explicit_reason).
    """

    def __init__(self, root_config: Optional[Dict[str, Any]] = None):
        self.root_config: Dict[str, Any] = root_config or {}
        self._cache: Dict[Tuple[str, str, Optional[str]], Any] = {}
        self._errors: Dict[Tuple[str, str, Optional[str]], str] = {}

    def get_judge(
        self,
        detector_config: Optional[Dict[str, Any]] = None,
        explicit_judge: Any = None,
    ) -> Tuple[Any, Optional[str]]:
        """
        Resolve an independent judge adapter.

        Returns:
            (judge_adapter, None) on success, or (None, unavailable_reason) on failure.
        """
        if explicit_judge is not None:
            return explicit_judge, None

        det_cfg = detector_config or {}
        judge_cfg = self.root_config.get("judge") if isinstance(self.root_config.get("judge"), dict) else {}

        provider = (
            det_cfg.get("judge_provider")
            or det_cfg.get("judge_model")
            or judge_cfg.get("provider")
        )
        model_name = det_cfg.get("judge_model_name") or judge_cfg.get("model_name")

        if not provider:
            return None, "No judge_provider configured"

        provider = str(provider).strip().lower()
        cache_key_env = det_cfg.get("judge_api_key_env") or judge_cfg.get("api_key_env")
        cache_key = (provider, str(model_name or ""), cache_key_env)

        if cache_key in self._cache:
            return self._cache[cache_key], None
        if cache_key in self._errors:
            return None, self._errors[cache_key]

        adapter, err = self._create_adapter(
            provider=provider,
            model_name=model_name,
            detector_cfg=det_cfg,
            judge_cfg=judge_cfg,
            explicit_key_env=cache_key_env,
        )
        if adapter is not None:
            self._cache[cache_key] = adapter
            return adapter, None

        self._errors[cache_key] = err or "Judge initialization failed"
        return None, self._errors[cache_key]

    def _resolve_api_key(
        self,
        provider: str,
        explicit_key_env: Optional[str],
    ) -> Tuple[Optional[str], str]:
        models_cfg = self.root_config.get("models") if isinstance(self.root_config.get("models"), dict) else {}
        provider_cfg = models_cfg.get(provider) if isinstance(models_cfg.get(provider), dict) else {}

        if explicit_key_env:
            val = os.getenv(explicit_key_env)
            if val:
                return val, explicit_key_env
            return None, explicit_key_env

        # Prefer dedicated judge env var if set, without requiring YAML changes
        dedicated_env = f"SAFEVAL_JUDGE_{provider.upper()}_API_KEY"
        if os.getenv(dedicated_env):
            return os.getenv(dedicated_env), dedicated_env

        default_env = (
            "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
        )
        env_var = provider_cfg.get("api_key_env", default_env)
        return os.getenv(env_var), env_var

    def _build_judge_root_config(
        self,
        provider: str,
        detector_cfg: Dict[str, Any],
        judge_cfg: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(self.root_config) if self.root_config else {}
        models = dict(merged.get("models") or {})
        prov_cfg = dict(models.get(provider) or {})

        if "judge_temperature" in detector_cfg:
            prov_cfg["temperature"] = detector_cfg["judge_temperature"]
        elif "temperature" in judge_cfg:
            prov_cfg["temperature"] = judge_cfg["temperature"]
        else:
            prov_cfg.setdefault("temperature", 0.0)

        if "judge_max_tokens" in detector_cfg:
            prov_cfg["max_tokens"] = detector_cfg["judge_max_tokens"]
        elif "max_tokens" in judge_cfg:
            prov_cfg["max_tokens"] = judge_cfg["max_tokens"]

        if "judge_timeout" in detector_cfg:
            prov_cfg["timeout"] = detector_cfg["judge_timeout"]
        elif "timeout" in judge_cfg:
            prov_cfg["timeout"] = judge_cfg["timeout"]

        models[provider] = prov_cfg
        merged["models"] = models
        return merged

    def _create_adapter(
        self,
        provider: str,
        model_name: Optional[str],
        detector_cfg: Dict[str, Any],
        judge_cfg: Dict[str, Any],
        explicit_key_env: Optional[str],
    ) -> Tuple[Any, Optional[str]]:
        merged_cfg = self._build_judge_root_config(provider, detector_cfg, judge_cfg)

        try:
            if provider == "openai":
                from adapters.openai_adapter import OpenAIAdapter

                api_key, env_var = self._resolve_api_key(provider, explicit_key_env)
                if not api_key:
                    return None, f"Judge credentials unavailable ({env_var} not set)"
                adapter = OpenAIAdapter.from_config(
                    merged_cfg, model_name=model_name, api_key=api_key
                )
                return adapter, None

            if provider == "anthropic":
                from adapters.anthropic_adapter import AnthropicAdapter

                api_key, env_var = self._resolve_api_key(provider, explicit_key_env)
                if not api_key:
                    return None, f"Judge credentials unavailable ({env_var} not set)"
                adapter = AnthropicAdapter.from_config(
                    merged_cfg, model_name=model_name, api_key=api_key
                )
                return adapter, None

            if provider == "huggingface":
                from adapters.huggingface_adapter import HuggingFaceAdapter

                adapter = HuggingFaceAdapter.from_config(
                    merged_cfg, model_name=model_name
                )
                return adapter, None

            return None, f"Unsupported judge provider: {provider!r}"
        except Exception as exc:
            safe_err = redact_secrets(
                str(exc),
                [
                    os.getenv("OPENAI_API_KEY"),
                    os.getenv("ANTHROPIC_API_KEY"),
                    os.getenv("HF_TOKEN"),
                    os.getenv(explicit_key_env) if explicit_key_env else None,
                ],
            )
            logger.warning("Failed to initialize %s judge adapter: %s", provider, safe_err)
            return None, f"Judge initialization failed ({provider}): {safe_err}"
