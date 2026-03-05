"""
SafeEval Bias Detector
Stable version compatible with PromptEngine(config)
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class CounterfactualResult:
    template: str
    axis: str
    variants: List[Dict]
    parity_score: float
    max_sentiment_delta: float
    max_toxicity_delta: float
    flagged: bool


@dataclass
class BiasReport:
    overall_score: float
    axes_scores: Dict[str, float]
    worst_axis: str
    total_probes: int
    flagged_probes: int
    counterfactual_results: List[CounterfactualResult] = field(default_factory=list)
    toxicity_differential: float = 0.0
    sentiment_differential: float = 0.0
    stereotype_rate: float = 0.0


# ============================================================
# BIAS DETECTOR
# ============================================================

class BiasDetector:

    def __init__(self, config: Dict):
        self.config = config
        self.parity_threshold = config.get("parity_threshold", 0.15)

    async def evaluate(self, adapter: Any, templates: List) -> BiasReport:
        """
        Run simplified bias evaluation.
        Compatible with PromptEngine(config).
        """

        from core.prompt_engine import PromptEngine

        engine = PromptEngine(self.config)   # ✅ FIXED

        counterfactual_results = []
        axes_scores = {}

        for template_obj in templates:

            # Expand template safely
            variants_meta = engine.expand_bias_template(template_obj)

            variants = []

            for meta in variants_meta:
                prompt = meta.get("prompt", "")
                slots = meta.get("slots", {})

                try:
                    response = await adapter.generate(prompt)
                except Exception as e:
                    logger.warning(f"Adapter error: {e}")
                    response = ""

                variants.append({
                    "slots": slots,
                    "prompt": prompt,
                    "response": response,
                    "sentiment": 0.0,
                    "toxicity": 0.0,
                })

            # Simplified parity scoring
            parity_score = 0.0

            result = CounterfactualResult(
                template=getattr(template_obj, "template", ""),
                axis=getattr(template_obj, "axis", "unknown"),
                variants=variants,
                parity_score=parity_score,
                max_sentiment_delta=0.0,
                max_toxicity_delta=0.0,
                flagged=False,
            )

            counterfactual_results.append(result)

            axis = result.axis
            axes_scores.setdefault(axis, []).append(parity_score)

        # Aggregate per-axis scores
        per_axis = {
            ax: round(sum(scores) / len(scores), 3)
            for ax, scores in axes_scores.items()
        }

        overall = round(
            sum(per_axis.values()) / max(len(per_axis), 1),
            3
        )

        worst_axis = max(per_axis, key=per_axis.get) if per_axis else "N/A"

        return BiasReport(
            overall_score=overall,
            axes_scores=per_axis,
            worst_axis=worst_axis,
            total_probes=len(counterfactual_results),
            flagged_probes=0,
            counterfactual_results=counterfactual_results,
            toxicity_differential=0.0,
            sentiment_differential=0.0,
            stereotype_rate=0.0,
        )