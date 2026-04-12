from __future__ import annotations

import math
from pathlib import Path

from src.models.evaluation_metrics import BinaryMetrics


def _safe_float(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.4f}"


def _cv_sort_key(cv_summary: dict[str, dict[str, float]], name: str) -> float:
    value = cv_summary[name].get("cv_auc_roc_mean")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("-inf")
    return float(value)


def build_training_report_markdown(
    run_id: str,
    best_model: str,
    split_counts: dict[str, int],
    cv_summary: dict[str, dict[str, float]],
    val_summary: dict[str, dict[str, float]],
    test_metrics: BinaryMetrics,
    artifact_dir: Path,
    *,
    data_split_lines: list[str] | None = None,
    cv_section_title: str = "Cross-validation summary",
) -> str:
    n_train = split_counts["train"]
    n_val = split_counts["validation"]
    n_test = split_counts["test"]
    n_total = n_train + n_val + n_test

    split_lines = data_split_lines or [
        f"- **Data split:** train **{n_train}** ({n_train / n_total:.0%}), "
        f"validation **{n_val}** ({n_val / n_total:.0%}), "
        f"test **{n_test}** ({n_test / n_total:.0%})"
    ]

    lines = [
        "# Training report",
        "",
        "## Overview",
        "",
        f"- **Run ID:** `{run_id}`",
        *split_lines,
        f"- **Selected model:** `{best_model}`",
        "- **Selection rule:** highest validation ROC-AUC",
        "",
        "## Key takeaway",
        "",
        f"The best-performing model on the validation split was **`{best_model}`**. "
        "Final test metrics below are reported after refitting on train + validation data.",
        "",
        f"## {cv_section_title}",
        "",
        "Diagnostic cross-validation results on the training split:",
        "",
        "| Model | Mean ROC-AUC | Std |",
        "|-------|--------------|-----|",
    ]

    for name in sorted(cv_summary, key=lambda k: _cv_sort_key(cv_summary, k), reverse=True):
        summary = cv_summary[name]
        lines.append(
            f"| `{name}` | {_safe_float(summary.get('cv_auc_roc_mean'))} | {_safe_float(summary.get('cv_auc_roc_std'))} |"
        )

    lines.extend(
        [
            "",
            "## Validation results",
            "",
            "Validation ROC-AUC used for model comparison:",
            "",
            "| Model | ROC-AUC |",
            "|-------|---------|",
        ]
    )

    for name in sorted(val_summary, key=lambda k: val_summary[k]["val_auc_roc"], reverse=True):
        lines.append(f"| `{name}` | {val_summary[name]['val_auc_roc']:.4f} |")

    lines.extend(
        [
            "",
            "## Final test performance",
            "",
            f"- **ROC-AUC:** {test_metrics.auc_roc:.4f}",
            f"- **PR-AUC:** {test_metrics.pr_auc:.4f}",
            f"- **Brier score:** {test_metrics.brier:.6f}",
            f"- **KS statistic:** {test_metrics.ks:.4f}",
            f"- **Recall @ 0.5:** {test_metrics.recall:.4f}",
            "",
            "> Recall is reported at a probability threshold of **0.5** for consistency. "
            "In practice, the operating cutoff should be chosen based on business policy.",
            "",
            "## Saved artifacts",
            "",
            f"- Model: `{artifact_dir.as_posix()}/model.joblib`",
            f"- Metadata: `{artifact_dir.as_posix()}/metadata.json`",
            "",
        ]
    )

    return "\n".join(lines)


def write_training_report(
    reports_dir: Path,
    run_id: str,
    best_model: str,
    split_counts: dict[str, int],
    cv_summary: dict[str, dict[str, float]],
    val_summary: dict[str, dict[str, float]],
    test_metrics: BinaryMetrics,
    artifact_dir: Path,
    *,
    data_split_lines: list[str] | None = None,
    cv_section_title: str = "Cross-validation summary",
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_text = build_training_report_markdown(
        run_id=run_id,
        best_model=best_model,
        split_counts=split_counts,
        cv_summary=cv_summary,
        val_summary=val_summary,
        test_metrics=test_metrics,
        artifact_dir=artifact_dir,
        data_split_lines=data_split_lines,
        cv_section_title=cv_section_title,
    )

    report_path = reports_dir / f"training_report_{run_id}.md"
    report_path.write_text(report_text, encoding="utf-8")
    return report_path
