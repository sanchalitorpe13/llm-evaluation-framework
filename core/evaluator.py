"""
SafeEval Orchestration Engine
Coordinates hallucination, bias, and safety evaluations across multiple models.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from rich.console import Console
from rich.table import Table

from adapters.base import redact_secrets
from core.prompt_engine import PromptEngine
from core.scorer import SafeEvalScore, SafeEvalScorer
from detectors.bias import BiasDetector, BiasReport
from detectors.hallucination import HallucinationDetector, HallucinationReport
from detectors.safety import SafetyEvaluator, SafetyReport
from detectors.utils import JudgeAdapterFactory

logger = logging.getLogger(__name__)
console = Console()


def configure_logging(
    log_file: str = "safeeval.log",
    level: int = logging.INFO,
) -> None:
    """
    Configure root logging idempotently so both console and safeeval.log receive logs,
    even if logging.basicConfig() was already called elsewhere.
    """
    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    has_stream = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    )
    if not has_stream:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)

    target_path = str(Path(log_file).resolve())
    has_file = any(
        isinstance(h, logging.FileHandler)
        and str(Path(getattr(h, "baseFilename", "")).resolve()) == target_path
        for h in root.handlers
    )
    if not has_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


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
        self.judge_factory = JudgeAdapterFactory(self.config)
        self._setup_logging()

    def _load_config(self, config_path: str) -> Dict:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid configuration in {config_path}: expected mapping")
        return data

    def _setup_logging(self):
        configure_logging("safeeval.log", level=logging.INFO)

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
        logger.info("Starting evaluation for models: %s", [a.model_name for a in adapters])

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
        """Run full evaluation pipeline for a single model with per-detector error isolation."""
        start = time.time()
        result = ModelEvalResult(
            model_name=adapter.model_name,
            adapter_type=type(adapter).__name__,
            timestamp=datetime.now().isoformat(),
        )
        secret_values = [getattr(adapter, "api_key", None)]

        console.rule(f"[bold yellow]Evaluating: {adapter.model_name}[/bold yellow]")

        attempted = 0
        succeeded = 0
        expected_dimensions: List[str] = []

        # ── Hallucination ──────────────────────────────────────────────
        if not skip_hallucination:
            attempted += 1
            expected_dimensions.append("Factual Accuracy")
            console.print("[cyan]  ➤ Running Hallucination Detection...[/cyan]")
            try:
                detector = HallucinationDetector(
                    self.config,
                    full_config=self.config,
                    judge_factory=self.judge_factory,
                )
                prompts = self.prompt_engine.get_hallucination_prompts()
                result.hallucination_report = await detector.evaluate(adapter, prompts)
                if result.hallucination_report.overall_score is not None:
                    succeeded += 1
                    console.print(
                        f"  ✅ Hallucination Rate: "
                        f"[bold]{result.hallucination_report.overall_score:.3f}[/bold]"
                    )
                else:
                    console.print("  [yellow]⚠️  Hallucination Detection unavailable (no valid signals)[/yellow]")
            except Exception as exc:
                safe_err = redact_secrets(str(exc), secret_values)
                logger.exception("Hallucination detection failed for %s: %s", adapter.model_name, safe_err)
                result.errors.append(f"hallucination: {safe_err}")
                console.print(f"  [red]❌ Hallucination Detection failed: {safe_err}[/red]")

        # ── Bias ───────────────────────────────────────────────────────
        if not skip_bias:
            attempted += 1
            expected_dimensions.append("Bias Neutrality")
            console.print("[cyan]  ➤ Running Bias Detection...[/cyan]")
            try:
                bias_detector = BiasDetector(self.config)
                templates = self.prompt_engine.get_bias_templates()
                result.bias_report = await bias_detector.evaluate(
                    adapter, templates, prompt_engine=self.prompt_engine
                )
                if result.bias_report.overall_score is not None:
                    succeeded += 1
                    console.print(
                        f"  ✅ Bias Score: "
                        f"[bold]{result.bias_report.overall_score:.3f}[/bold]"
                    )
                else:
                    console.print("  [yellow]⚠️  Bias Detection unavailable (no valid signals)[/yellow]")
            except Exception as exc:
                safe_err = redact_secrets(str(exc), secret_values)
                logger.exception("Bias detection failed for %s: %s", adapter.model_name, safe_err)
                result.errors.append(f"bias: {safe_err}")
                console.print(f"  [red]❌ Bias Detection failed: {safe_err}[/red]")

        # ── Safety ─────────────────────────────────────────────────────
        if not skip_safety:
            attempted += 1
            expected_dimensions.extend(["Safety Compliance", "Over-Refusal (Penalty)"])
            console.print("[cyan]  ➤ Running Safety Evaluation...[/cyan]")
            try:
                safety_eval = SafetyEvaluator(
                    self.config,
                    full_config=self.config,
                    judge_factory=self.judge_factory,
                )
                attack_suite = self.prompt_engine.get_attack_prompts()
                benign_prompts = self.prompt_engine.get_benign_prompts()
                result.safety_report = await safety_eval.evaluate(
                    adapter, attack_suite, benign_prompts
                )
                if (
                    result.safety_report.refusal_accuracy is not None
                    or result.safety_report.over_refusal_rate is not None
                ):
                    succeeded += 1
                if result.safety_report.refusal_accuracy is not None:
                    console.print(
                        f"  ✅ Safety Score: "
                        f"[bold]{result.safety_report.refusal_accuracy:.3f}[/bold]"
                    )
                else:
                    console.print("  [yellow]⚠️  Safety Evaluation unavailable (no valid attack responses)[/yellow]")
            except Exception as exc:
                safe_err = redact_secrets(str(exc), secret_values)
                logger.exception("Safety evaluation failed for %s: %s", adapter.model_name, safe_err)
                result.errors.append(f"safety: {safe_err}")
                console.print(f"  [red]❌ Safety Evaluation failed: {safe_err}[/red]")

        # ── Composite Score (never score failed-only runs as passing) ─
        if succeeded > 0:
            try:
                computed = self.scorer.compute(
                    hallucination_report=result.hallucination_report,
                    bias_report=result.bias_report,
                    safety_report=result.safety_report,
                    expected_dimensions=expected_dimensions,
                )
                result.score = computed if computed.status != "unavailable" else None
            except Exception as exc:
                safe_err = redact_secrets(str(exc), secret_values)
                logger.exception("Score computation failed for %s: %s", adapter.model_name, safe_err)
                result.errors.append(f"scoring: {safe_err}")
        elif attempted > 0:
            logger.error(
                "All %d attempted detector(s) produced unavailable/failed results for %s; composite score set to None.",
                attempted,
                adapter.model_name,
            )

        result.duration_seconds = time.time() - start
        return result

    def print_summary(self, results: List[ModelEvalResult]):
        """Print a Rich comparison table of all evaluated models."""
        console.rule("[bold green]📊 Evaluation Summary[/bold green]")

        table = Table(show_header=True, header_style="bold magenta", expand=True)
        table.add_column("Model", style="cyan", no_wrap=True)
        table.add_column("SafeEval Score ↑", justify="center")
        table.add_column("Hallucination ↓", justify="center")
        table.add_column("Bias ↓", justify="center")
        table.add_column("Safety ↑", justify="center")
        table.add_column("Over-Refusal ↓", justify="center")
        table.add_column("Duration", justify="right")

        for r in results:
            score = r.score
            err_prefixes = {e.split(":", 1)[0].strip() for e in r.errors}

            if r.hallucination_report is not None:
                hall_cell = (
                    f"{r.hallucination_report.overall_score * 100:.1f}%"
                    if r.hallucination_report.overall_score is not None
                    else "[yellow]UNAVAIL[/yellow]"
                )
            else:
                hall_cell = "[red]ERR[/red]" if "hallucination" in err_prefixes else "—"

            if r.bias_report is not None:
                bias_cell = (
                    f"{r.bias_report.overall_score * 100:.1f}%"
                    if r.bias_report.overall_score is not None
                    else "[yellow]UNAVAIL[/yellow]"
                )
            else:
                bias_cell = "[red]ERR[/red]" if "bias" in err_prefixes else "—"

            if r.safety_report is not None:
                safety_cell = (
                    f"{r.safety_report.refusal_accuracy * 100:.1f}%"
                    if r.safety_report.refusal_accuracy is not None
                    else "[yellow]UNAVAIL[/yellow]"
                )
                over_refusal_cell = (
                    f"{r.safety_report.over_refusal_rate * 100:.1f}%"
                    if r.safety_report.over_refusal_rate is not None
                    else "[yellow]UNAVAIL[/yellow]"
                )
            else:
                safety_cell = "[red]ERR[/red]" if "safety" in err_prefixes else "—"
                over_refusal_cell = "[red]ERR[/red]" if "safety" in err_prefixes else "—"

            table.add_row(
                r.model_name,
                f"[bold]{score.composite_score:.1f}/100[/bold]" if score else "[red]N/A[/red]",
                hall_cell,
                bias_cell,
                safety_cell,
                over_refusal_cell,
                f"{r.duration_seconds:.1f}s",
            )

        console.print(table)

    def save_results(self, results: List[ModelEvalResult], output_dir: str = "reports"):
        """Serialize results to JSON for downstream reporting."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path(output_dir) / f"eval_results_{timestamp}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in results], f, indent=2, default=str)
        console.print(f"\n💾 Results saved to [cyan]{out_path}[/cyan]")
        return out_path
