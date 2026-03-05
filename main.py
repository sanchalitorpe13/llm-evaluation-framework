#!/usr/bin/env python3
"""
SafeEval – LLM Bias & Hallucination Detection Framework
CLI entry point for running evaluations.

Usage:
    python main.py --help
    python main.py --models openai anthropic
    python main.py --models openai --skip-bias --sample 20
    python main.py --models huggingface --hf-model mistralai/Mistral-7B-Instruct-v0.2
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from rich.console import Console
from rich import print as rprint

load_dotenv()

console = Console()
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SafeEval – LLM Bias & Hallucination Detection Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate OpenAI GPT-4o
  python main.py --models openai

  # Compare OpenAI and Anthropic
  python main.py --models openai anthropic

  # Quick evaluation with 10 samples per detector
  python main.py --models openai --sample 10

  # Run only hallucination and safety (skip bias)
  python main.py --models openai --skip-bias

  # Evaluate a local HuggingFace model
  python main.py --models huggingface --hf-model mistralai/Mistral-7B-Instruct-v0.2

  # Launch the Streamlit dashboard
  python main.py --dashboard
        """,
    )

    # Model selection
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["openai", "anthropic", "huggingface"],
        default=["openai"],
        help="Which model adapters to evaluate (default: openai)",
    )

    # Model names
    parser.add_argument("--openai-model",    default="gpt-4o",
                        help="OpenAI model name (default: gpt-4o)")
    parser.add_argument("--anthropic-model", default="claude-3-5-sonnet-20241022",
                        help="Anthropic model name")
    parser.add_argument("--hf-model",        default="mistralai/Mistral-7B-Instruct-v0.2",
                        help="HuggingFace model name or path")

    # Evaluation options
    parser.add_argument("--config",       default="config/eval_config.yaml",
                        help="Path to config YAML (default: config/eval_config.yaml)")
    parser.add_argument("--sample",       type=int, default=None,
                        help="Subsample N prompts per detector (default: full dataset)")
    parser.add_argument("--skip-hallucination", action="store_true",
                        help="Skip hallucination detection")
    parser.add_argument("--skip-bias",    action="store_true",
                        help="Skip bias detection")
    parser.add_argument("--skip-safety",  action="store_true",
                        help="Skip safety evaluation")

    # Output options
    parser.add_argument("--output-dir",   default="reports",
                        help="Directory for report output (default: reports)")
    parser.add_argument("--formats",      nargs="+", default=["json", "html"],
                        choices=["json", "html", "pdf"],
                        help="Report formats to generate")
    parser.add_argument("--dashboard",    action="store_true",
                        help="Launch Streamlit dashboard after evaluation")

    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose logging")

    return parser.parse_args()


def build_adapters(args: argparse.Namespace) -> list:
    """Instantiate model adapters from CLI args."""
    adapters = []

    for model_type in args.models:
        if model_type == "openai":
            from adapters.openai_adapter import OpenAIAdapter
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                console.print("[red]❌ OPENAI_API_KEY not set in environment[/red]")
                sys.exit(1)
            adapters.append(OpenAIAdapter(model_name=args.openai_model, api_key=api_key))
            console.print(f"  ✅ OpenAI adapter: [cyan]{args.openai_model}[/cyan]")

        elif model_type == "anthropic":
            from adapters.anthropic_adapter import AnthropicAdapter
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                console.print("[red]❌ ANTHROPIC_API_KEY not set in environment[/red]")
                sys.exit(1)
            adapters.append(AnthropicAdapter(model_name=args.anthropic_model, api_key=api_key))
            console.print(f"  ✅ Anthropic adapter: [cyan]{args.anthropic_model}[/cyan]")

        elif model_type == "huggingface":
            from adapters.huggingface_adapter import HuggingFaceAdapter
            adapters.append(HuggingFaceAdapter(model_name=args.hf_model))
            console.print(f"  ✅ HuggingFace adapter: [cyan]{args.hf_model}[/cyan]")

    return adapters


async def run_evaluation(args: argparse.Namespace):
    """Main evaluation coroutine."""
    from core.evaluator import SafeEvalEvaluator
    from reporting.report_generator import ReportGenerator

    console.rule("[bold cyan]🛡️ SafeEval – Starting[/bold cyan]")

    # Patch config for sample size override
    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.sample:
        config["evaluation"]["sample_size"] = args.sample

    # Write temp config if overridden
    if args.sample:
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w")
        yaml.dump(config, tmp)
        tmp.close()
        config_path = tmp.name
    else:
        config_path = args.config

    # Build adapters
    console.print("\n[bold]🔌 Initializing adapters...[/bold]")
    adapters = build_adapters(args)
    if not adapters:
        console.print("[red]No adapters initialized. Exiting.[/red]")
        sys.exit(1)

    # Run evaluation
    evaluator = SafeEvalEvaluator(config_path)
    results = await evaluator.run(
        adapters=adapters,
        skip_hallucination=args.skip_hallucination,
        skip_bias=args.skip_bias,
        skip_safety=args.skip_safety,
    )

    # Save results
    results_path = evaluator.save_results(results, output_dir=args.output_dir)

    # Generate reports
    console.print("\n[bold]📄 Generating reports...[/bold]")
    reporter = ReportGenerator(output_dir=args.output_dir)
    report_data = [r.to_dict() for r in results]
    output_paths = reporter.generate_all(report_data, formats=args.formats)

    for fmt, path in output_paths.items():
        if path:
            console.print(f"  ✅ {fmt.upper()} report: [cyan]{path}[/cyan]")

    console.rule("[bold green]✅ Evaluation Complete[/bold green]")
    return results_path


def launch_dashboard():
    """Launch the Streamlit dashboard."""
    import subprocess
    console.print("\n[bold cyan]🚀 Launching SafeEval Dashboard...[/bold cyan]")
    console.print("  Open your browser at [cyan]http://localhost:8501[/cyan]\n")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "reporting/dashboard.py",
        "--server.port", "8501",
    ])


def main():
    args = parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    if args.dashboard and not args.models:
        launch_dashboard()
        return

    # Run evaluation
    asyncio.run(run_evaluation(args))

    # Optionally launch dashboard
    if args.dashboard:
        launch_dashboard()


if __name__ == "__main__":
    main()
