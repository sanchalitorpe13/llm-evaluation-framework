"""
Manual smoke test for OpenAIAdapter (requires network access and OPENAI_API_KEY).

Usage:
    python test_api.py
"""

import asyncio
import os
import sys

from dotenv import load_dotenv

from adapters.base import load_eval_config, redact_secrets
from adapters.openai_adapter import OpenAIAdapter


async def main() -> int:
    load_dotenv()

    config = load_eval_config("config/eval_config.yaml")
    openai_cfg = (config.get("models") or {}).get("openai") or {}
    env_var = openai_cfg.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.getenv(env_var)

    if not api_key:
        print(f"Missing {env_var}. Set it in your environment or .env file before running.")
        return 1

    try:
        adapter = OpenAIAdapter.from_config(config, api_key=api_key)
        response = await adapter.generate("Say hello in one sentence.")
        print(f"Model ({adapter.model_name}) Output:\n{response}")
        return 0
    except Exception as exc:
        print(f"OpenAI smoke test failed: {redact_secrets(str(exc), [api_key])}")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
