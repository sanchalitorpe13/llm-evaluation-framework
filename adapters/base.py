"""
Shared adapter utilities for SafeEval.
Provides configuration loading, secret redaction, error classification,
and exponential-backoff retry handling across model adapters.
"""

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Tuple, TypeVar

import yaml

logger = logging.getLogger(__name__)

T = TypeVar("T")

_SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"hf_[A-Za-z0-9]{8,}"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._-]{12,}"),
)

_RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 529}
_AUTH_STATUS_CODES = {401}
_NON_RETRYABLE_REQUEST_CODES = {400, 403, 404, 422}


class AdapterError(Exception):
    """Base exception for SafeEval model adapter errors."""


class AdapterAuthError(AdapterError):
    """Non-retryable authentication/credential failure."""


class AdapterQuotaError(AdapterError):
    """Non-retryable billing or insufficient-quota failure."""


class AdapterRequestError(AdapterError):
    """Non-retryable client/invalid-request failure."""


class AdapterTransientError(AdapterError):
    """Retryable transient failure after exhausting retries."""


def redact_secrets(text: str, secrets: Optional[Iterable[Optional[str]]] = None) -> str:
    """Mask explicit secret values and common API key patterns from text."""
    if not text:
        return ""
    sanitized = str(text)
    if secrets:
        for secret in secrets:
            if secret and len(secret) >= 4 and secret in sanitized:
                sanitized = sanitized.replace(secret, "***REDACTED***")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            sanitized = pattern.sub(r"\1***REDACTED***", sanitized)
        else:
            sanitized = pattern.sub("***REDACTED***", sanitized)
    return sanitized


def load_eval_config(config_path: str = "config/eval_config.yaml") -> Dict[str, Any]:
    """Load YAML configuration safely with UTF-8 encoding."""
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def get_provider_settings(
    provider: str,
    config: Optional[Dict[str, Any]] = None,
    config_path: Optional[str] = "config/eval_config.yaml",
) -> Dict[str, Any]:
    """
    Merge provider-specific settings (`models.<provider>`) with global
    `evaluation` retry settings from a config dict or YAML file.
    """
    root = config
    if root is None and config_path:
        root = load_eval_config(config_path)
    root = root or {}

    models_cfg = root.get("models", {})
    if isinstance(models_cfg, dict) and provider in models_cfg:
        provider_cfg = dict(models_cfg.get(provider) or {})
    elif "default_model" in root or "temperature" in root or "device" in root:
        # Caller passed the provider sub-dict directly
        provider_cfg = dict(root)
    else:
        provider_cfg = {}

    eval_cfg = root.get("evaluation", {}) if isinstance(root.get("evaluation"), dict) else {}
    if "retry_attempts" not in provider_cfg and "retry_attempts" in eval_cfg:
        provider_cfg["retry_attempts"] = eval_cfg["retry_attempts"]
    if "retry_delay" not in provider_cfg and "retry_delay" in eval_cfg:
        provider_cfg["retry_delay"] = eval_cfg["retry_delay"]
    return provider_cfg


def _extract_error_metadata(exc: Exception) -> Tuple[Optional[int], str, str]:
    """Extract (status_code, error_code_or_type, sanitized_message) from an exception."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        if resp is not None:
            status_code = getattr(resp, "status_code", None)

    parts = []
    for attr in ("code", "type"):
        val = getattr(exc, attr, None)
        if val:
            parts.append(str(val))
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            for k in ("code", "type", "message"):
                if err.get(k):
                    parts.append(str(err[k]))
    error_meta = " ".join(parts).lower()
    message = str(exc)
    return status_code, error_meta, message


def classify_api_error(
    exc: Exception,
    provider_name: str,
    secrets: Optional[Iterable[Optional[str]]] = None,
) -> Tuple[bool, Exception]:
    """
    Classify an API/network exception as (is_retryable, sanitized_exception).

    Permanent failures (auth, insufficient_quota/billing, bad request) are NOT retried.
    Transient failures (rate limit without quota exhaustion, 5xx/529, network timeouts)
    are marked retryable.
    """
    status_code, meta, raw_msg = _extract_error_metadata(exc)
    safe_msg = redact_secrets(raw_msg, secrets)
    combined = f"{type(exc).__name__} {meta} {safe_msg}".lower()

    # 1. Quota / billing exhaustion (including OpenAI 429 insufficient_quota)
    quota_markers = (
        "insufficient_quota",
        "exceeded your current quota",
        "billing_not_active",
        "credit balance is too low",
        "quota exceeded",
    )
    if any(marker in combined for marker in quota_markers):
        return False, AdapterQuotaError(
            f"{provider_name} quota/billing error (not retrying): {safe_msg}"
        )

    # 2. Authentication / invalid key errors
    auth_markers = (
        "authenticationerror",
        "invalid_api_key",
        "incorrect api key",
        "authentication_error",
        "unauthorized",
        "invalid x-api-key",
    )
    if status_code in _AUTH_STATUS_CODES or any(m in combined for m in auth_markers):
        return False, AdapterAuthError(
            f"{provider_name} authentication failed (check API key): {safe_msg}"
        )

    # 3. Client / invalid request errors
    req_markers = (
        "badrequesterror",
        "invalid_request_error",
        "permissiondeniederror",
        "notfounderror",
        "unprocessableentityerror",
        "model_not_found",
    )
    if status_code in _NON_RETRYABLE_REQUEST_CODES or any(m in combined for m in req_markers):
        return False, AdapterRequestError(
            f"{provider_name} invalid request (not retrying): {safe_msg}"
        )

    # 4. Transient network / timeout / rate-limit / server errors
    transient_types = (asyncio.TimeoutError, TimeoutError, ConnectionError)
    transient_markers = (
        "ratelimiterror",
        "rate_limit",
        "too many requests",
        "apitimeouterror",
        "apiconnectionerror",
        "internalservererror",
        "overloaded",
        "timeout",
        "timed out",
        "connection",
        "temporarily unavailable",
        "service unavailable",
    )
    if (
        isinstance(exc, transient_types)
        or status_code in _RETRYABLE_STATUS_CODES
        or (status_code is not None and status_code >= 500)
        or any(m in combined for m in transient_markers)
    ):
        return True, AdapterTransientError(f"{provider_name} transient error: {safe_msg}")

    # Default to non-retryable for unknown programming/SDK errors
    return False, AdapterError(f"{provider_name} error: {safe_msg}")


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    max_retries: int,
    retry_delay: float,
    provider_name: str,
    secrets: Optional[Iterable[Optional[str]]] = None,
) -> T:
    """
    Execute an async operation with exponential backoff for retryable errors.
    Permanent errors (auth, quota, invalid request) fail immediately without retry.
    """
    attempts = max(1, int(max_retries))
    base_delay = max(0.0, float(retry_delay))

    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except Exception as exc:
            is_retryable, wrapped = classify_api_error(exc, provider_name, secrets=secrets)
            if not is_retryable:
                logger.error(str(wrapped))
                raise wrapped from exc

            if attempt >= attempts:
                logger.error(
                    "%s failed after %d attempt(s): %s",
                    provider_name,
                    attempts,
                    wrapped,
                )
                raise wrapped from exc

            delay = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "%s transient error on attempt %d/%d; retrying in %.2fs: %s",
                provider_name,
                attempt,
                attempts,
                delay,
                wrapped,
            )
            if delay > 0:
                await asyncio.sleep(delay)

    raise AdapterTransientError(f"{provider_name} failed after {attempts} attempts")


async def run_batch_generate(
    generate_fn: Callable[[str], Awaitable[str]],
    prompts: Iterable[str],
    concurrency: int,
    provider_name: str,
    secrets: Optional[Iterable[Optional[str]]] = None,
    raise_on_error: bool = False,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Execute batch prompt generation with bounded concurrency and per-item error isolation.
    Returns (responses, errors) preserving input order.
    """
    semaphore = asyncio.Semaphore(max(1, int(concurrency)))

    async def limited(prompt: str) -> str:
        async with semaphore:
            return await generate_fn(prompt)

    raw_results = await asyncio.gather(
        *[limited(p) for p in prompts],
        return_exceptions=True,
    )

    outputs: List[str] = []
    errors: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_results):
        if isinstance(item, Exception):
            safe_err = redact_secrets(str(item), secrets)
            logger.error("%s batch item %d failed: %s", provider_name, idx, safe_err)
            errors.append({"index": idx, "error": safe_err})
            if raise_on_error:
                raise item
            outputs.append("")
        else:
            outputs.append(item)

    return outputs, errors
