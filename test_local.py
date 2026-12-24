"""
Manual smoke test for HuggingFaceAdapter (downloads/loads a local model).

Usage:
    python test_local.py
    python test_local.py --model google/flan-t5-small
"""

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv

from adapters.base import load_eval_config, redact_secrets
from adapters.huggingface_adapter import HuggingFaceAdapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SafeEval local HuggingFace smoke test")
    parser.add_argument(
        "--model",
        default=None,
        help="Optional HuggingFace model name/path (defaults to config/eval_config.yaml)",
    )
    parser.add_argument(
        "--config",
        default="config/eval_config.yaml",
        help="Path to SafeEval config YAML",
    )
    return parser.parse_args()


async def main() -> int:
    load_dotenv()
    args = parse_args()

    try:
        config = load_eval_config(args.config)
        adapter = HuggingFaceAdapter.from_config(config, model_name=args.model)
        response = await adapter.generate("Say hello in one sentence.")
        print(f"\nModel ({adapter.model_name}) Output:\n{response}")
        return 0
    except Exception as exc:
        print(f"Local smoke test failed: {redact_secrets(str(exc), [os.getenv('HF_TOKEN')])}")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
