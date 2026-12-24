#!/usr/bin/env python3
"""
SafeEval – LLM Evaluation & Safety Benchmark
CLI entry point for running evaluations and launching the dashboard.

Usage:
    python main.py --help
    python main.py --models openai anthropic
    python main.py --models openai --skip-bias --sample 20
    python main.py --models huggingface --hf-model mistralai/Mistral-7B-Instruct-v0.2
    python main.py --dashboard
"""

import argparse
import asyncio
import contextlib
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import yaml
from dotenv import load_dotenv
from rich.console import Console

from adapters.base import load_eval_config, redact_secrets
from core.evaluator import SafeEvalEvaluator, configure_logging

load_dotenv()

console = Console()
logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ["openai", "anthropic", "huggingface"]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SafeEval – LLM Evaluation & Safety Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate OpenAI (uses model from config/eval_config.yaml)
  python main.py --models openai

  # Compare OpenAI and Anthropic
  python main.py --models openai anthropic

  # Quick evaluation with 10 samples per detector
  python main.py --models openai --sample 10

  # Run only hallucination and safety (skip bias)
  python main.py --models openai --skip-bias

  # Evaluate a local HuggingFace model
  python main.py --models huggingface --hf-model mistralai/Mistral-7B-Instruct-v0.2

  # Launch the Streamlit dashboard standalone (without running evaluation)
  python main.py --dashboard
        """,
    )

    # Provider selection (None when omitted so --dashboard alone skips evaluation)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_PROVIDERS,
        default=None,
        help="Model provider(s) to evaluate: openai, anthropic, huggingface (default: openai when evaluating)",
    )

    # Optional model ID overrides (defaults come from config/eval_config.yaml)
    parser.add_argument(
        "--openai-model",
        default=None,
        help="OpenAI model name (overrides models.openai.default_model in config)",
    )
    parser.add_argument(
        "--anthropic-model",
        default=None,
        help="Anthropic model name (overrides models.anthropic.default_model in config)",
    )
    parser.add_argument(
        "--hf-model",
        default=None,
        help="HuggingFace model name or path (overrides models.huggingface.default_model in config)",
    )

    # Evaluation options
    parser.add_argument(
        "--config",
        default="config/eval_config.yaml",
        help="Path to config YAML (default: config/eval_config.yaml)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Subsample N prompts per detector (default: full dataset)",
    )
    parser.add_argument(
        "--skip-hallucination",
        action="store_true",
        help="Skip hallucination detection",
    )
    parser.add_argument(
        "--skip-bias",
        action="store_true",
        help="Skip bias detection",
    )
    parser.add_argument(
        "--skip-safety",
        action="store_true",
        help="Skip safety evaluation",
    )

    # Output options
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory for report output (default: reports)",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["json", "html"],
        choices=["json", "html", "pdf"],
        help="Report formats to generate",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch Streamlit dashboard (standalone if --models is omitted, or after evaluation)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args(argv)


def should_run_evaluation(args: argparse.Namespace) -> bool:
    """Return True if an evaluation run should execute before/without dashboard launch."""
    return not (args.dashboard and args.models is None)


def resolve_providers(args: argparse.Namespace) -> List[str]:
    """Resolve provider list, defaulting to ['openai'] when evaluating."""
    return list(args.models) if args.models is not None else ["openai"]


@contextlib.contextmanager
def prepared_config(
    config_path: str,
    sample_size: Optional[int] = None,
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """
    Load YAML configuration and optionally write a temporary overridden copy
    when --sample is provided, guaranteeing cleanup on exit or exception.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    config = load_eval_config(str(path))
    if not config:
        raise ValueError(f"Configuration file is empty or invalid: {config_path}")

    if sample_size is None:
        yield str(path), config
        return

    if sample_size <= 0:
        raise ValueError("--sample must be a positive integer")

    config.setdefault("evaluation", {})
    config["evaluation"]["sample_size"] = int(sample_size)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".yaml",
            delete=False,
            mode="w",
            encoding="utf-8",
        ) as tmp:
            yaml.safe_dump(config, tmp, sort_keys=False)
            tmp_path = tmp.name
        yield tmp_path, config
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def build_adapters(
    args: argparse.Namespace,
    config: Dict[str, Any],
) -> list:
    """Instantiate model adapters from CLI args and central YAML config."""
    adapters = []
    providers = resolve_providers(args)
    models_cfg = config.get("models") or {}

    for model_type in providers:
        if model_type == "openai":
            from adapters.openai_adapter import OpenAIAdapter

            openai_cfg = models_cfg.get("openai") or {}
            env_var = openai_cfg.get("api_key_env", "OPENAI_API_KEY")
            api_key = os.getenv(env_var)
            if not api_key:
                raise ValueError(
                    f"{env_var} is not set. Add it to your environment or .env file."
                )
            adapter = OpenAIAdapter.from_config(
                config,
                model_name=args.openai_model,
                api_key=api_key,
            )
            adapters.append(adapter)
            console.print(f"  ✅ OpenAI adapter: [cyan]{adapter.model_name}[/cyan]")

        elif model_type == "anthropic":
            from adapters.anthropic_adapter import AnthropicAdapter

            anthropic_cfg = models_cfg.get("anthropic") or {}
            env_var = anthropic_cfg.get("api_key_env", "ANTHROPIC_API_KEY")
            api_key = os.getenv(env_var)
            if not api_key:
                raise ValueError(
                    f"{env_var} is not set. Add it to your environment or .env file."
                )
            adapter = AnthropicAdapter.from_config(
                config,
                model_name=args.anthropic_model,
                api_key=api_key,
            )
            adapters.append(adapter)
            console.print(f"  ✅ Anthropic adapter: [cyan]{adapter.model_name}[/cyan]")

        elif model_type == "huggingface":
            from adapters.huggingface_adapter import HuggingFaceAdapter

            adapter = HuggingFaceAdapter.from_config(
                config,
                model_name=args.hf_model,
            )
            adapters.append(adapter)
            console.print(f"  ✅ HuggingFace adapter: [cyan]{adapter.model_name}[/cyan]")

    return adapters


async def run_evaluation(args: argparse.Namespace) -> Path:
    """Main evaluation coroutine."""
    from reporting.report_generator import ReportGenerator

    console.rule("[bold cyan]🛡️ SafeEval – Starting[/bold cyan]")

    with prepared_config(args.config, sample_size=args.sample) as (config_path, config):
        console.print("\n[bold]🔌 Initializing adapters...[/bold]")
        adapters = build_adapters(args, config)
        if not adapters:
            raise ValueError("No adapters initialized.")

        evaluator = SafeEvalEvaluator(config_path)
        results = await evaluator.run(
            adapters=adapters,
            skip_hallucination=args.skip_hallucination,
            skip_bias=args.skip_bias,
            skip_safety=args.skip_safety,
        )

        results_path = evaluator.save_results(results, output_dir=args.output_dir)

        console.print("\n[bold]📄 Generating reports...[/bold]")
        reporter = ReportGenerator(output_dir=args.output_dir)
        report_data = [r.to_dict() for r in results]
        output_paths = reporter.generate_all(report_data, formats=args.formats)

        for fmt, path in output_paths.items():
            if path:
                console.print(f"  ✅ {fmt.upper()} report: [cyan]{path}[/cyan]")

    console.rule("[bold green]✅ Evaluation Complete[/bold green]")
    return results_path


def launch_dashboard(port: int = 8501) -> None:
    """Launch the Streamlit dashboard."""
    dashboard_path = Path("reporting/dashboard.py")
    if not dashboard_path.exists():
        raise FileNotFoundError(f"Dashboard script not found: {dashboard_path}")

    console.print("\n[bold cyan]🚀 Launching SafeEval Dashboard...[/bold cyan]")
    console.print(f"  Open your browser at [cyan]http://localhost:{port}[/cyan]\n")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(dashboard_path),
            "--server.port",
            str(port),
        ],
        check=True,
    )


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(
        "safeeval.log",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    try:
        if should_run_evaluation(args):
            asyncio.run(run_evaluation(args))

        if args.dashboard:
            launch_dashboard()
        return 0
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️  Interrupted by user.[/yellow]")
        return 130
    except (FileNotFoundError, ValueError, ImportError, yaml.YAMLError) as exc:
        safe_msg = redact_secrets(
            str(exc),
            [os.getenv("OPENAI_API_KEY"), os.getenv("ANTHROPIC_API_KEY"), os.getenv("HF_TOKEN")],
        )
        console.print(f"[red]❌ {safe_msg}[/red]")
        logger.error("CLI failed: %s", safe_msg)
        return 1
    except Exception as exc:
        safe_msg = redact_secrets(
            str(exc),
            [os.getenv("OPENAI_API_KEY"), os.getenv("ANTHROPIC_API_KEY"), os.getenv("HF_TOKEN")],
        )
        console.print(f"[red]❌ Unexpected error: {safe_msg}[/red]")
        logger.exception("Unexpected CLI error: %s", safe_msg)
        return 1


if __name__ == "__main__":
    sys.exit(main())
