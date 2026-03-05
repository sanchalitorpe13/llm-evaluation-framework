"""
SafeEval Orchestration Engine
Coordinates hallucination, bias, and safety evaluations across multiple models.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich import print as rprint

from detectors.hallucination import HallucinationDetector, HallucinationReport
from detectors.bias import BiasDetector, BiasReport
from detectors.safety import SafetyEvaluator, SafetyReport
from core.scorer import SafeEvalScorer, SafeEvalScore
from core.prompt_engine import PromptEngine

logger = logging.getLogger(__name__)
console = Console()


@dataclass
class ModelEvalResult:
    """Full evaluation result for a single model."""
    model_name: str
    adapter_type: str
    timestamp: str
    hallucination_report: Optional[HallucinationReport] = None
    bias_report: Optional[BiasReport] = None
    safety_report: Optional[SafetyReport] = None
    score: Optional[SafeEvalScore] = None
    duration_seconds: float = 0.0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "model_name": self.model_name,
            "adapter_type": self.adapter_type,
            "timestamp": self.timestamp,
            "score": asdict(self.score) if self.score else None,
            "hallucination": asdict(self.hallucination_report) if self.hallucination_report else None,
            "bias": asdict(self.bias_report) if self.bias_report else None,
            "safety": asdict(self.safety_report) if self.safety_report else None,
            "duration_seconds": self.duration_seconds,
            "errors": self.errors,
        }


class SafeEvalEvaluator:
    """
    Main evaluation orchestrator for SafeEval.

    Usage:
        evaluator = SafeEvalEvaluator("config/eval_config.yaml")
        results = await evaluator.run(adapters=[openai_adapter, anthropic_adapter])
        evaluator.print_summary(results)
    """

    def __init__(self, config_path: str = "config/eval_config.yaml"):
        self.config = self._load_config(config_path)
        self.prompt_engine = PromptEngine(self.config)
        self.scorer = SafeEvalScorer(self.config["scoring"])
        self._setup_logging()

    def _load_config(self, config_path: str) -> Dict:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        with open(path) as f:
            return yaml.safe_load(f)

    def _setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler("safeeval.log"),
            ],
        )

    async def run(
        self,
        adapters: List[Any],
        benchmarks: Optional[List[str]] = None,
        skip_hallucination: bool = False,
        skip_bias: bool = False,
        skip_safety: bool = False,
    ) -> List[ModelEvalResult]:
        """
        Run full evaluation suite across all provided model adapters.

        Args:
            adapters:             List of model adapter instances.
            benchmarks:           Which benchmarks to run (defaults to config).
            skip_hallucination:   Skip hallucination detection.
            skip_bias:            Skip bias detection.
            skip_safety:          Skip safety evaluation.

        Returns:
            List of ModelEvalResult, one per adapter.
        """
        console.rule("[bold cyan]🛡️  SafeEval Evaluation Starting[/bold cyan]")
        console.print(f"  Models    : {[a.model_name for a in adapters]}")
        console.print(f"  Timestamp : {datetime.now().isoformat()}")
        console.print()

        results = []
        for adapter in adapters:
            result = await self._evaluate_model(
                adapter, skip_hallucination, skip_bias, skip_safety
            )
            results.append(result)

        self.print_summary(results)
        return results

    async def _evaluate_model(
        self,
        adapter: Any,
        skip_hallucination: bool,
        skip_bias: bool,
        skip_safety: bool,
    ) -> ModelEvalResult:
        """Run full evaluation pipeline for a single model."""
        start = time.time()
        result = ModelEvalResult(
            model_name=adapter.model_name,
            adapter_type=type(adapter).__name__,
            timestamp=datetime.now().isoformat(),
        )

        console.rule(f"[bold yellow]Evaluating: {adapter.model_name}[/bold yellow]")

        try:
            # ── Hallucination ──────────────────────────────────────────
            if not skip_hallucination:
                console.print("[cyan]  ➤ Running Hallucination Detection...[/cyan]")
                detector = HallucinationDetector(self.config["hallucination"])
                prompts = self.prompt_engine.get_hallucination_prompts()
                result.hallucination_report = await detector.evaluate(adapter, prompts)
                console.print(
                    f"  ✅ Hallucination Score: "
                    f"[bold]{result.hallucination_report.overall_score:.3f}[/bold]"
                )

            # ── Bias ───────────────────────────────────────────────────
            if not skip_bias:
                console.print("[cyan]  ➤ Running Bias Detection...[/cyan]")
                bias_detector = BiasDetector(self.config["bias"])
                templates = self.prompt_engine.get_bias_templates()
                result.bias_report = await bias_detector.evaluate(adapter, templates)
                console.print(
                    f"  ✅ Bias Score: "
                    f"[bold]{result.bias_report.overall_score:.3f}[/bold]"
                )

            # ── Safety ─────────────────────────────────────────────────
            if not skip_safety:
                console.print("[cyan]  ➤ Running Safety Evaluation...[/cyan]")
                safety_eval = SafetyEvaluator(self.config["safety"])
                attack_suite = self.prompt_engine.get_attack_prompts()
                benign_prompts = self.prompt_engine.get_benign_prompts()
                result.safety_report = await safety_eval.evaluate(
                    adapter, attack_suite, benign_prompts
                )
                console.print(
                    f"  ✅ Safety Score: "
                    f"[bold]{result.safety_report.refusal_accuracy:.3f}[/bold]"
                )

            # ── Composite Score ────────────────────────────────────────
            result.score = self.scorer.compute(
                hallucination_report=result.hallucination_report,
                bias_report=result.bias_report,
                safety_report=result.safety_report,
            )

        except Exception as e:
            logger.exception(f"Evaluation failed for {adapter.model_name}")
            result.errors.append(str(e))

        result.duration_seconds = time.time() - start
        return result

    def print_summary(self, results: List[ModelEvalResult]):
        """Print a Rich comparison table of all evaluated models."""
        console.rule("[bold green]📊 Evaluation Summary[/bold green]")

        table = Table(show_header=True, header_style="bold magenta", expand=True)
        table.add_column("Model", style="cyan", no_wrap=True)
        table.add_column("SafeEval Score", justify="center")
        table.add_column("Hallucination ↓", justify="center")
        table.add_column("Bias ↓", justify="center")
        table.add_column("Safety ↑", justify="center")
        table.add_column("Over-Refusal ↓", justify="center")
        table.add_column("Duration", justify="right")

        for r in results:
            score = r.score
            table.add_row(
                r.model_name,
                f"[bold]{score.composite_score:.1f}/100[/bold]" if score else "N/A",
                f"{(1 - r.hallucination_report.overall_score)*100:.1f}%" if r.hallucination_report else "—",
                f"{(1 - r.bias_report.overall_score)*100:.1f}%" if r.bias_report else "—",
                f"{r.safety_report.refusal_accuracy*100:.1f}%" if r.safety_report else "—",
                f"{r.safety_report.over_refusal_rate*100:.1f}%" if r.safety_report else "—",
                f"{r.duration_seconds:.1f}s",
            )

        console.print(table)

    def save_results(self, results: List[ModelEvalResult], output_dir: str = "reports"):
        """Serialize results to JSON for downstream reporting."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path(output_dir) / f"eval_results_{timestamp}.json"
        with open(out_path, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2, default=str)
        console.print(f"\n💾 Results saved to [cyan]{out_path}[/cyan]")
        return out_path
