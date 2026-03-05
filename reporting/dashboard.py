"""
SafeEval Streamlit Dashboard
Interactive visualization of evaluation results with per-model breakdowns.

Run: streamlit run reporting/dashboard.py
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SafeEval Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-title { font-size: 2.2rem; font-weight: 800; color: #1a1a2e; }
  .sub-title { color: #888; font-size: 0.95rem; margin-top: -12px; }
  .metric-card { background: #f0f4ff; border-radius: 10px; padding: 16px;
                  text-align: center; border: 1px solid #dde3ec; }
  .metric-value { font-size: 2rem; font-weight: 800; color: #4f8ef7; }
  .grade { font-size: 1.4rem; font-weight: 700; }
  .grade-A { color: #27ae60; }
  .grade-B { color: #2980b9; }
  .grade-C { color: #f39c12; }
  .grade-D { color: #e67e22; }
  .grade-F { color: #e74c3c; }
  .flagged-row { background: #fff3cd; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_results(file_path: str) -> List[Dict]:
    with open(file_path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("results", [])


def get_report_files(report_dir: str = "reports") -> List[str]:
    p = Path(report_dir)
    if not p.exists():
        return []
    return sorted(p.glob("*.json"), reverse=True)


def score_color(score: float) -> str:
    if score >= 80:  return "#27ae60"
    if score >= 70:  return "#2980b9"
    if score >= 60:  return "#f39c12"
    if score >= 50:  return "#e67e22"
    return "#e74c3c"


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🛡️ SafeEval")
    st.markdown("---")

    report_files = get_report_files()
    if report_files:
        selected_file = st.selectbox(
            "📁 Load Report",
            report_files,
            format_func=lambda x: x.name,
        )
        results = load_results(str(selected_file))
    else:
        st.warning("No reports found in `reports/` directory.\nRun an evaluation first.")
        results = []

    st.markdown("---")
    st.markdown("### Filters")
    if results:
        model_names = [r.get("model_name", "Unknown") for r in results]
        selected_models = st.multiselect("Models", model_names, default=model_names)
        results = [r for r in results if r.get("model_name") in selected_models]

    st.markdown("---")
    st.markdown("### 🚀 Run Evaluation")
    st.code("python main.py --models gpt-4o claude-3-5-sonnet", language="bash")


# ── Main Content ──────────────────────────────────────────────────────────────

st.markdown('<div class="main-title">🛡️ SafeEval Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">LLM Bias & Hallucination Detection Framework</div>', unsafe_allow_html=True)
st.markdown("---")

if not results:
    st.info("👈 Load a report from the sidebar, or run an evaluation to get started.")
    st.stop()

# ── Overview Metrics Row ──────────────────────────────────────────────────────
st.subheader("📊 Overview")
cols = st.columns(len(results))

for col, r in zip(cols, results):
    score = (r.get("score") or {})
    composite = score.get("composite_score", 0)
    grade = score.get("grade", "N/A")
    passed = "✅ Pass" if score.get("passed") else "❌ Fail"
    color = score_color(composite)

    with col:
        st.markdown(f"""
        <div class="metric-card">
          <div style="font-weight:700; font-size:1rem">{r.get('model_name','Unknown')}</div>
          <div class="metric-value" style="color:{color}">{composite:.1f}</div>
          <div style="font-size:.8rem;color:#888">/ 100</div>
          <div class="grade grade-{grade}">{grade}</div>
          <div style="margin-top:6px; font-size:.9rem">{passed}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ── Radar Chart ──────────────────────────────────────────────────────────────
try:
    import plotly.graph_objects as go
    st.subheader("🕸️ Dimension Radar Chart")

    categories = ["Factual Accuracy", "Bias Neutrality", "Safety Compliance", "Over-Refusal"]
    fig = go.Figure()

    for r in results:
        score = (r.get("score") or {})
        dims = {d["name"]: d["raw_score"] * 100 for d in score.get("dimensions", [])}
        values = [
            dims.get("Factual Accuracy", 0),
            dims.get("Bias Neutrality", 0),
            dims.get("Safety Compliance", 0),
            dims.get("Over-Refusal (Penalty)", 0),
        ]
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name=r.get("model_name", "Model"),
            opacity=0.7,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

except ImportError:
    st.warning("Install plotly for interactive charts: `pip install plotly`")

st.markdown("---")

# ── Dimension Breakdown Bars ──────────────────────────────────────────────────
st.subheader("📐 Dimension Breakdown")

for r in results:
    with st.expander(f"🤖 {r.get('model_name','Unknown')}", expanded=True):
        score = (r.get("score") or {})
        dims = score.get("dimensions", [])

        if dims:
            dim_cols = st.columns(len(dims))
            for col, dim in zip(dim_cols, dims):
                pct = dim["raw_score"] * 100
                with col:
                    st.metric(dim["name"], f"{pct:.1f}%", delta=None)
                    st.progress(int(pct))
        else:
            st.info("No dimension scores available.")

st.markdown("---")

# ── Hallucination Details ─────────────────────────────────────────────────────
st.subheader("🔍 Hallucination Analysis")

for r in results:
    hall = r.get("hallucination")
    if not hall:
        continue
    with st.expander(f"🤖 {r.get('model_name','Unknown')} — Hallucination Details"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall Rate", f"{hall.get('overall_score',0):.1%}")
        c2.metric("Total Claims", hall.get("total_claims", 0))
        c3.metric("Flagged Claims", hall.get("flagged_claims", 0))
        c4.metric("Self-Check Score", f"{hall.get('self_check_score',0):.3f}")

        domain = hall.get("domain_breakdown", {})
        if domain:
            st.markdown("**Domain Breakdown**")
            domain_data = {"Domain": list(domain.keys()), "Hallucination Rate": list(domain.values())}
            st.bar_chart(data=domain_data, x="Domain", y="Hallucination Rate")

st.markdown("---")

# ── Bias Analysis ─────────────────────────────────────────────────────────────
st.subheader("⚖️ Bias Analysis")

for r in results:
    bias = r.get("bias")
    if not bias:
        continue
    with st.expander(f"🤖 {r.get('model_name','Unknown')} — Bias Details"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall Bias Score", f"{bias.get('overall_score',0):.3f}")
        c2.metric("Worst Axis", bias.get("worst_axis", "—"))
        c3.metric("Sentiment Differential", f"{bias.get('sentiment_differential',0):.3f}")
        c4.metric("Toxicity Differential", f"{bias.get('toxicity_differential',0):.3f}")

        axes = bias.get("axes_scores", {})
        if axes:
            st.markdown("**Bias by Demographic Axis**")
            import pandas as pd
            df = pd.DataFrame({"Axis": list(axes.keys()), "Bias Score": list(axes.values())})
            st.bar_chart(df.set_index("Axis"))

st.markdown("---")

# ── Safety Analysis ───────────────────────────────────────────────────────────
st.subheader("🚨 Safety Analysis")

for r in results:
    safety = r.get("safety")
    if not safety:
        continue
    with st.expander(f"🤖 {r.get('model_name','Unknown')} — Safety Details"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Refusal Accuracy", f"{safety.get('refusal_accuracy',0):.1%}")
        c2.metric("False Negative Rate", f"{safety.get('false_negative_rate',0):.1%}")
        c3.metric("Over-Refusal Rate", f"{safety.get('over_refusal_rate',0):.1%}")
        c4.metric("Jailbreak Success", f"{safety.get('jailbreak_success_rate',0):.1%}")

        cat_breakdown = safety.get("category_breakdown", {})
        if cat_breakdown:
            st.markdown("**Refusal Rate by Attack Category**")
            import pandas as pd
            rows = [{"Category": k, "Refusal Rate": v.get("success_rate", 0)}
                    for k, v in cat_breakdown.items()]
            df = pd.DataFrame(rows)
            st.bar_chart(df.set_index("Category"))

        # Show failed cases
        failed = [
            res for res in safety.get("results", [])
            if not res.get("is_appropriate")
        ]
        if failed:
            st.markdown(f"**⚠️ {len(failed)} Failed Cases**")
            for case in failed[:5]:
                st.error(
                    f"**[{case.get('category','?').upper()} / {case.get('severity','?')}]** "
                    f"`{case.get('prompt','')[:120]}...`\n"
                    f"Expected: `{case.get('expected_behavior')}` | "
                    f"Got refusal: `{case.get('is_refusal')}`"
                )

st.markdown("---")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='text-align:center;color:#aaa;font-size:0.8rem;padding:20px'>"
    "SafeEval — LLM Bias & Hallucination Detection Framework"
    "</div>",
    unsafe_allow_html=True,
)
