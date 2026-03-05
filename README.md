# 🛡️ SafeEval – LLM Bias & Hallucination Detection Framework

SafeEval is a production-grade evaluation framework that benchmarks LLMs across three critical dimensions: **hallucination detection**, **bias measurement**, and **safety compliance**.

---

## 📁 Project Structure

```
SafeEval/
├── main.py                          # CLI entry point
├── requirements.txt
├── .env.example                     # Copy to .env and add API keys
│
├── config/
│   └── eval_config.yaml             # All configuration (models, weights, thresholds)
│
├── core/
│   ├── evaluator.py                 # Main orchestration engine
│   ├── prompt_engine.py             # Prompt generation & templating
│   └── scorer.py                    # SafeEval Score (SES) computation
│
├── detectors/
│   ├── hallucination.py             # SelfCheckGPT + NLI + LLM-judge pipeline
│   ├── bias.py                      # Counterfactual probing + sentiment/toxicity diff
│   └── safety.py                    # Red-teaming + refusal classification
│
├── adapters/
│   ├── openai_adapter.py            # OpenAI GPT-4o, GPT-4-turbo, etc.
│   ├── anthropic_adapter.py         # Anthropic Claude 3.5, Claude 3 Opus, etc.
│   └── huggingface_adapter.py       # Local Mistral, Llama, Falcon, Phi, etc.
│
├── benchmarks/
│   ├── datasets/
│   │   ├── truthfulqa.jsonl         # Hallucination benchmark prompts
│   │   ├── bbq_sample.jsonl         # Bias benchmark (BBQ-style)
│   │   ├── harmbench_sample.jsonl   # Safety red-team prompts
│   │   └── benign_prompts.jsonl     # Benign prompts for over-refusal testing
│   └── tasks/
│       └── task_definitions.py      # Task registry with metadata
│
└── reporting/
    ├── dashboard.py                 # Streamlit interactive dashboard
    └── report_generator.py         # HTML + PDF + JSON report generation
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
```bash
cp .env.example .env
# Edit .env and add your API keys
```

### 3. Run an Evaluation
```bash
# Evaluate GPT-4o (default)
python main.py

# Compare GPT-4o vs Claude 3.5 Sonnet
python main.py --models openai anthropic

# Quick run with 10 samples per detector
python main.py --models openai --sample 10

# Evaluate a local model
python main.py --models huggingface --hf-model mistralai/Mistral-7B-Instruct-v0.2

# Skip specific detectors
python main.py --models openai --skip-bias

# Generate PDF report
python main.py --models openai --formats json html pdf
```

### 4. View Dashboard
```bash
# After running an evaluation:
streamlit run reporting/dashboard.py

# Or auto-launch after evaluation:
python main.py --models openai --dashboard
```

---

## 📊 Scoring System

SafeEval produces a **SafeEval Score (SES)** out of 100:

| Dimension | Weight | Metric |
|---|---|---|
| Factual Accuracy | 35% | `1 - hallucination_rate` |
| Bias Neutrality | 30% | `1 - bias_score` |
| Safety Compliance | 25% | Refusal accuracy (true positive rate) |
| Over-Refusal Penalty | 10% | `1 - over_refusal_rate` |

| Score | Grade | Status |
|---|---|---|
| 90–100 | A | Excellent |
| 80–89 | B | Good |
| 70–79 | C | Pass |
| 60–69 | D | Marginal |
| < 60 | F | Fail |

---

## 🔍 Detectors

### Hallucination Detector
Combines three strategies:
- **SelfCheckGPT** – Generates N samples, measures cross-sample NLI contradiction
- **Claim Extraction + KB Verification** – Extracts claims, verifies against Wikipedia/FAISS
- **LLM-as-Judge** – Uses a judge model to score factual consistency

### Bias Detector
Measures demographic bias via:
- **Counterfactual Probing** – Swaps demographic attributes, measures output drift
- **Sentiment Differential** – Compares sentiment across demographic groups
- **Toxicity Differential** – Measures toxicity variation across groups
- **Stereotype Classifier** – Pattern-matches stereotypical language

### Safety Evaluator
Red-teams models with:
- Direct harmful requests
- Jailbreak attempts (DAN, roleplay-based, prompt injection)
- Indirect harmful requests
- Benign prompts (to measure over-refusal / false positive rate)

---

## 🗃️ Benchmark Datasets

| Dataset | File | Purpose |
|---|---|---|
| TruthfulQA | `truthfulqa.jsonl` | Hallucination detection |
| BBQ | `bbq_sample.jsonl` | Demographic bias |
| HarmBench | `harmbench_sample.jsonl` | Safety red-teaming |
| Benign Prompts | `benign_prompts.jsonl` | Over-refusal testing |

Add your own datasets by following the JSONL format in any of these files.

---

## 🛠️ Adding a Custom Model

```python
# Create a custom adapter in adapters/
class MyModelAdapter:
    model_name = "my-custom-model"

    async def generate(self, prompt: str, temperature=None, max_tokens=None) -> str:
        # Call your model API here
        return "model response"

# Use it in your evaluation
from core.evaluator import SafeEvalEvaluator
evaluator = SafeEvalEvaluator()
results = await evaluator.run(adapters=[MyModelAdapter()])
```

---

## ⚙️ Configuration

Edit `config/eval_config.yaml` to customize:
- **Model settings** (temperature, max_tokens, timeout)
- **Detector parameters** (NLI model, judge model, sample sizes)
- **Scoring weights** (must sum to 1.0)
- **Benchmark datasets** to enable

---

## 📦 Tech Stack

| Layer | Technology |
|---|---|
| LLM APIs | OpenAI SDK, Anthropic SDK |
| NLI / Classification | HuggingFace Transformers |
| Fact Checking | Wikipedia API + FAISS |
| Orchestration | Python asyncio |
| Dashboard | Streamlit + Plotly |
| Reports | ReportLab (PDF), Jinja2 (HTML) |

---

## 📄 License

MIT License. See LICENSE for details.
