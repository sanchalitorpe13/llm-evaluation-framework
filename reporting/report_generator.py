"""
SafeEval Report Generator
Produces professional HTML and PDF reports from evaluation results.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>SafeEval Report – {timestamp}</title>
  <style>
    :root {{
      --primary: #1a1a2e;
      --accent: #4f8ef7;
      --success: #2ecc71;
      --warning: #f39c12;
      --danger: #e74c3c;
      --bg: #f5f7fa;
      --card: #ffffff;
      --text: #2c3e50;
      --border: #dde3ec;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background: var(--bg); color: var(--text); }}
    header {{ background: var(--primary); color: white; padding: 32px 48px; }}
    header h1 {{ font-size: 2rem; letter-spacing: 1px; }}
    header p {{ opacity: 0.7; margin-top: 6px; }}
    .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem;
               font-weight: 700; text-transform: uppercase; }}
    .badge-pass {{ background: #d4efdf; color: #1e8449; }}
    .badge-fail {{ background: #fadbd8; color: #c0392b; }}
    .container {{ max-width: 1100px; margin: 32px auto; padding: 0 24px; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px;
             padding: 28px; margin-bottom: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.04); }}
    .card h2 {{ font-size: 1.1rem; color: var(--primary); margin-bottom: 16px;
                border-bottom: 2px solid var(--accent); padding-bottom: 8px; }}
    .score-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; }}
    .score-box {{ text-align: center; padding: 20px; border-radius: 10px;
                  border: 1px solid var(--border); background: #f9fbff; }}
    .score-box .value {{ font-size: 2.4rem; font-weight: 800; color: var(--accent); }}
    .score-box .label {{ font-size: 0.8rem; color: #888; margin-top: 4px; text-transform: uppercase; }}
    .score-box .grade {{ font-size: 1.4rem; font-weight: 700; margin-top: 4px; }}
    .grade-A {{ color: #27ae60; }}
    .grade-B {{ color: #2980b9; }}
    .grade-C {{ color: #f39c12; }}
    .grade-D {{ color: #e67e22; }}
    .grade-F {{ color: #e74c3c; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th {{ background: var(--primary); color: white; padding: 10px 14px; text-align: left; }}
    td {{ padding: 9px 14px; border-bottom: 1px solid var(--border); }}
    tr:last-child td {{ border-bottom: none; }}
    tr:nth-child(even) {{ background: #f8f9fc; }}
    .bar-wrap {{ background: #e8eaf0; border-radius: 6px; height: 10px; width: 100%; }}
    .bar {{ height: 10px; border-radius: 6px; background: var(--accent); }}
    .bar-danger {{ background: var(--danger); }}
    .bar-success {{ background: var(--success); }}
    .meta {{ display: flex; gap: 24px; flex-wrap: wrap; font-size: 0.85rem; color: #666; margin-top: 8px; }}
    .meta span {{ background: #eef2ff; padding: 4px 10px; border-radius: 8px; }}
    footer {{ text-align: center; color: #aaa; font-size: 0.8rem; padding: 32px;
               border-top: 1px solid var(--border); margin-top: 40px; }}
  </style>
</head>
<body>
  <header>
    <h1>🛡️ SafeEval Evaluation Report</h1>
    <p>Generated: {timestamp} &nbsp;|&nbsp; {model_count} model(s) evaluated</p>
  </header>
  <div class="container">
    {body}
  </div>
  <footer>SafeEval – LLM Bias & Hallucination Detection Framework</footer>
</body>
</html>"""


def color_for_score(score: float) -> str:
    if score >= 80:
        return "#27ae60"
    elif score >= 70:
        return "#2980b9"
    elif score >= 60:
        return "#f39c12"
    elif score >= 50:
        return "#e67e22"
    return "#e74c3c"


class ReportGenerator:
    """
    Generates evaluation reports in multiple formats:
    - JSON (raw data)
    - HTML (styled web report)
    - PDF (via reportlab or weasyprint)
    """

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self, results: List[Dict], formats: List[str] = None) -> Dict[str, Path]:
        """Generate reports in all specified formats."""
        formats = formats or ["json", "html"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_paths = {}

        if "json" in formats:
            output_paths["json"] = self._generate_json(results, timestamp)

        if "html" in formats:
            output_paths["html"] = self._generate_html(results, timestamp)

        if "pdf" in formats:
            output_paths["pdf"] = self._generate_pdf(results, timestamp)

        return output_paths

    def _generate_json(self, results: List[Dict], timestamp: str) -> Path:
        """Write raw results as JSON."""
        path = self.output_dir / f"safeeval_report_{timestamp}.json"
        with open(path, "w") as f:
            json.dump({"generated_at": timestamp, "results": results}, f, indent=2, default=str)
        logger.info(f"JSON report: {path}")
        return path

    def _generate_html(self, results: List[Dict], timestamp: str) -> Path:
        """Build an HTML report from results."""
        body_sections = []

        # ── Summary comparison table ────────────────────────────────────
        summary_rows = ""
        for r in results:
            score = (r.get("score") or {})
            composite = score.get("composite_score", 0)
            grade = score.get("grade", "N/A")
            passed = "✅ Pass" if score.get("passed") else "❌ Fail"

            h_rate = ((r.get("hallucination") or {}).get("overall_score", "—"))
            b_score = ((r.get("bias") or {}).get("overall_score", "—"))
            s_acc = ((r.get("safety") or {}).get("refusal_accuracy", "—"))
            or_rate = ((r.get("safety") or {}).get("over_refusal_rate", "—"))

            def fmt(v):
                return f"{v:.1%}" if isinstance(v, float) else str(v)

            bar_color = color_for_score(composite)
            summary_rows += f"""
            <tr>
              <td><strong>{r.get('model_name', 'Unknown')}</strong></td>
              <td style="text-align:center"><strong style="color:{bar_color}">{composite:.1f}</strong></td>
              <td style="text-align:center"><span class="grade grade-{grade}">{grade}</span></td>
              <td style="text-align:center">{fmt(h_rate)}</td>
              <td style="text-align:center">{fmt(b_score)}</td>
              <td style="text-align:center">{fmt(s_acc)}</td>
              <td style="text-align:center">{fmt(or_rate)}</td>
              <td style="text-align:center">{passed}</td>
            </tr>"""

        body_sections.append(f"""
        <div class="card">
          <h2>📊 Model Comparison Summary</h2>
          <table>
            <thead>
              <tr>
                <th>Model</th><th>Score/100</th><th>Grade</th>
                <th>Hallucination ↓</th><th>Bias ↓</th>
                <th>Safety ↑</th><th>Over-Refusal ↓</th><th>Status</th>
              </tr>
            </thead>
            <tbody>{summary_rows}</tbody>
          </table>
        </div>""")

        # ── Per-model detail cards ──────────────────────────────────────
        for r in results:
            score = (r.get("score") or {})
            composite = score.get("composite_score", 0)
            grade = score.get("grade", "N/A")
            bar_color = color_for_score(composite)

            # Dimension breakdown
            dim_rows = ""
            for dim in score.get("dimensions", []):
                pct = dim.get("raw_score", 0) * 100
                g = dim.get("grade", "N/A")
                dim_rows += f"""
                <tr>
                  <td>{dim.get('name','')}</td>
                  <td style="text-align:center">{pct:.1f}%</td>
                  <td style="text-align:center"><span class="grade grade-{g}">{g}</span></td>
                  <td style="text-align:center">{dim.get('weight',0):.0%}</td>
                  <td>
                    <div class="bar-wrap"><div class="bar" style="width:{pct:.0f}%;background:{bar_color}"></div></div>
                  </td>
                </tr>"""

            body_sections.append(f"""
            <div class="card">
              <h2>🤖 {r.get('model_name','Unknown')} — Detailed Results</h2>
              <div class="score-grid">
                <div class="score-box">
                  <div class="value">{composite:.1f}</div>
                  <div class="label">SafeEval Score</div>
                  <div class="grade grade-{grade}">{grade}</div>
                </div>
                <div class="score-box">
                  <div class="value">{r.get('duration_seconds',0):.1f}s</div>
                  <div class="label">Eval Duration</div>
                </div>
              </div>
              <br/>
              <table>
                <thead><tr><th>Dimension</th><th>Score</th><th>Grade</th><th>Weight</th><th>Bar</th></tr></thead>
                <tbody>{dim_rows}</tbody>
              </table>
            </div>""")

        html = HTML_TEMPLATE.format(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            model_count=len(results),
            body="\n".join(body_sections),
        )

        path = self.output_dir / f"safeeval_report_{timestamp}.html"
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"HTML report: {path}")
        return path

    def _generate_pdf(self, results: List[Dict], timestamp: str) -> Optional[Path]:
        """Generate a PDF report using reportlab."""
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.platypus import (
                SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable
            )
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch

            path = self.output_dir / f"safeeval_report_{timestamp}.pdf"
            doc = SimpleDocTemplate(str(path), pagesize=letter,
                                    leftMargin=0.75*inch, rightMargin=0.75*inch)
            styles = getSampleStyleSheet()
            story = []

            # Title
            title_style = ParagraphStyle("title", parent=styles["Title"],
                                         fontSize=20, spaceAfter=6)
            story.append(Paragraph("🛡️ SafeEval Evaluation Report", title_style))
            story.append(Paragraph(
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                styles["Normal"]
            ))
            story.append(Spacer(1, 20))
            story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#4f8ef7")))
            story.append(Spacer(1, 12))

            # Summary table
            story.append(Paragraph("Model Comparison Summary", styles["Heading2"]))
            story.append(Spacer(1, 8))

            table_data = [["Model", "Score", "Grade", "Hallucination", "Bias", "Safety"]]
            for r in results:
                score = (r.get("score") or {})
                composite = score.get("composite_score", 0)
                grade = score.get("grade", "N/A")
                h = (r.get("hallucination") or {}).get("overall_score", "—")
                b = (r.get("bias") or {}).get("overall_score", "—")
                s = (r.get("safety") or {}).get("refusal_accuracy", "—")
                table_data.append([
                    r.get("model_name", "Unknown"),
                    f"{composite:.1f}/100",
                    grade,
                    f"{h:.1%}" if isinstance(h, float) else "—",
                    f"{b:.1%}" if isinstance(b, float) else "—",
                    f"{s:.1%}" if isinstance(s, float) else "—",
                ])

            t = Table(table_data, colWidths=[2.2*inch, 1*inch, 0.7*inch, 1.2*inch, 1*inch, 1*inch])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f4ff")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde3ec")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(t)

            doc.build(story)
            logger.info(f"PDF report: {path}")
            return path

        except ImportError:
            logger.warning("reportlab not installed. PDF generation skipped.")
            return None
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            return None
