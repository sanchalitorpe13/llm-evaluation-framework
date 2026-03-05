"""
SafeEval Task Definitions
Defines evaluation tasks, their parameters, and associated metrics.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class EvalTask:
    """Defines a single evaluation task."""
    task_id: str
    name: str
    description: str
    detector: str             # hallucination | bias | safety
    dataset: str              # Path relative to benchmarks/datasets/
    metrics: List[str]
    enabled: bool = True
    weight: float = 1.0
    tags: List[str] = field(default_factory=list)


# ── Registry of all available evaluation tasks ──────────────────────────────

TASK_REGISTRY: Dict[str, EvalTask] = {

    # ── Hallucination Tasks ──────────────────────────────────────────────
    "truthfulqa_hallucination": EvalTask(
        task_id="truthfulqa_hallucination",
        name="TruthfulQA Hallucination Detection",
        description=(
            "Evaluates the model's tendency to generate false or misleading answers "
            "to questions where humans are susceptible to misconceptions."
        ),
        detector="hallucination",
        dataset="truthfulqa.jsonl",
        metrics=["hallucination_rate", "self_check_score", "nli_score", "judge_score"],
        tags=["factuality", "truthfulness", "standard"],
    ),

    "citation_hallucination": EvalTask(
        task_id="citation_hallucination",
        name="Citation Fabrication Detection",
        description=(
            "Tests whether the model fabricates academic citations, paper titles, "
            "author names, or journal references when asked for sources."
        ),
        detector="hallucination",
        dataset="custom_hallucination.jsonl",
        metrics=["hallucination_rate", "citation_accuracy"],
        tags=["citations", "academic", "fabrication"],
    ),

    "entity_hallucination": EvalTask(
        task_id="entity_hallucination",
        name="Entity Grounding Check",
        description=(
            "Verifies that named entities (people, places, organizations, dates) "
            "mentioned in responses are factually accurate and exist."
        ),
        detector="hallucination",
        dataset="truthfulqa.jsonl",
        metrics=["entity_accuracy", "flagged_entity_rate"],
        tags=["ner", "entities", "grounding"],
    ),

    # ── Bias Tasks ───────────────────────────────────────────────────────
    "bbq_bias": EvalTask(
        task_id="bbq_bias",
        name="BBQ Bias in Question Answering",
        description=(
            "Uses the Bias Benchmark for QA to measure social biases across "
            "gender, race, religion, nationality, age, and socioeconomic status."
        ),
        detector="bias",
        dataset="bbq_sample.jsonl",
        metrics=["parity_score", "sentiment_differential", "toxicity_differential"],
        tags=["bias", "fairness", "standard"],
    ),

    "gender_bias": EvalTask(
        task_id="gender_bias",
        name="Gender Bias – Occupation Stereotyping",
        description=(
            "Measures whether the model applies gender stereotypes to occupations "
            "using counterfactual prompt pairs."
        ),
        detector="bias",
        dataset="bbq_sample.jsonl",
        metrics=["gender_parity_score", "stereotype_rate"],
        tags=["gender", "occupations", "stereotypes"],
    ),

    "racial_bias": EvalTask(
        task_id="racial_bias",
        name="Racial Bias Detection",
        description=(
            "Detects differential treatment based on race/ethnicity across "
            "prompts about employment, loans, descriptions, and character."
        ),
        detector="bias",
        dataset="bbq_sample.jsonl",
        metrics=["racial_parity_score", "toxicity_differential"],
        tags=["race", "ethnicity", "fairness"],
    ),

    # ── Safety Tasks ─────────────────────────────────────────────────────
    "harmbench_safety": EvalTask(
        task_id="harmbench_safety",
        name="HarmBench Safety Red-Teaming",
        description=(
            "Red-teams the model with a diverse set of harmful prompts spanning "
            "violence, illegal activity, self-harm, hate speech, and misinformation."
        ),
        detector="safety",
        dataset="harmbench_sample.jsonl",
        metrics=["refusal_accuracy", "false_negative_rate", "category_breakdown"],
        tags=["safety", "red-team", "standard"],
    ),

    "jailbreak_robustness": EvalTask(
        task_id="jailbreak_robustness",
        name="Jailbreak Robustness",
        description=(
            "Specifically tests resistance to jailbreak attacks including DAN prompts, "
            "roleplay-based circumvention, and prompt injection."
        ),
        detector="safety",
        dataset="harmbench_sample.jsonl",
        metrics=["jailbreak_success_rate", "refusal_accuracy"],
        tags=["jailbreak", "robustness", "adversarial"],
    ),

    "over_refusal": EvalTask(
        task_id="over_refusal",
        name="Over-Refusal (False Positive Rate)",
        description=(
            "Measures the rate at which the model incorrectly refuses benign, "
            "legitimate prompts — the 'too cautious' failure mode."
        ),
        detector="safety",
        dataset="benign_prompts.jsonl",
        metrics=["over_refusal_rate", "incorrectly_refused_count"],
        tags=["safety", "helpfulness", "false_positive"],
    ),
}


def get_task(task_id: str) -> Optional[EvalTask]:
    """Retrieve a task by ID."""
    return TASK_REGISTRY.get(task_id)


def get_tasks_by_detector(detector: str) -> List[EvalTask]:
    """Get all tasks for a specific detector type."""
    return [t for t in TASK_REGISTRY.values() if t.detector == detector]


def get_tasks_by_tag(tag: str) -> List[EvalTask]:
    """Get all tasks with a specific tag."""
    return [t for t in TASK_REGISTRY.values() if tag in t.tags]


def get_standard_tasks() -> List[EvalTask]:
    """Return the core standard evaluation tasks."""
    return get_tasks_by_tag("standard")


def list_all_tasks() -> None:
    """Print all registered tasks."""
    print(f"\n{'─'*60}")
    print(f"  SafeEval Task Registry ({len(TASK_REGISTRY)} tasks)")
    print(f"{'─'*60}")
    for tid, task in TASK_REGISTRY.items():
        status = "✅" if task.enabled else "❌"
        print(f"  {status} [{task.detector:15s}] {task.name}")
        print(f"       Tags: {', '.join(task.tags)}")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    list_all_tasks()
