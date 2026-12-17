"""Comprehensive evaluation metrics, confusion matrices, curves, and literature comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import FIGURES_DIR, PUBLISHED_LITERATURE, REPORTS_DIR, RESULTS_DIR

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Tuple[Dict[str, Any], np.ndarray, str]:
    """Compute complete classification and discrimination metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics_dict = {
        "Threshold": round(float(threshold), 3),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(specificity),
        "F1_Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "Avg_Precision": float(average_precision_score(y_true, y_prob)),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Stayed (No)", "Left (Yes)"],
        digits=4,
        zero_division=0,
    )
    return metrics_dict, cm, report


def evaluate_all_models_on_test(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    opt_thresholds: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, str], Dict[str, str]]:
    """Evaluate every model on the held-out test set at both 0.50 and CV-OOF thresholds."""
    rows_050: List[Dict[str, Any]] = []
    rows_opt: List[Dict[str, Any]] = []
    test_probs: Dict[str, np.ndarray] = {}
    reports_050: Dict[str, str] = {}
    reports_opt: Dict[str, str] = {}

    y_true = y_test.values

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        test_probs[name] = y_prob

        m_050, _, rep_050 = compute_binary_metrics(y_true, y_prob, threshold=0.50)
        m_050["Model"] = name
        rows_050.append(m_050)
        reports_050[name] = rep_050

        th = opt_thresholds.get(name, 0.50)
        m_opt, _, rep_opt = compute_binary_metrics(y_true, y_prob, threshold=th)
        m_opt["Model"] = name
        rows_opt.append(m_opt)
        reports_opt[name] = rep_opt

    cols_order = [
        "Model",
        "Threshold",
        "ROC_AUC",
        "Avg_Precision",
        "F1_Score",
        "Balanced_Accuracy",
        "MCC",
        "Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "TP",
        "TN",
        "FP",
        "FN",
    ]
    df_050 = pd.DataFrame(rows_050)[cols_order].sort_values(by=["ROC_AUC", "Avg_Precision"], ascending=False).reset_index(drop=True)
    df_opt = pd.DataFrame(rows_opt)[cols_order].sort_values(by=["ROC_AUC", "F1_Score"], ascending=False).reset_index(drop=True)
    return df_050, df_opt, test_probs, reports_050, reports_opt


def plot_eda_overview(raw_df: pd.DataFrame, out_path: Path | None = None) -> Path:
    """Save clean publication-grade EDA overview of attrition drivers."""
    if out_path is None:
        out_path = FIGURES_DIR / "eda_attrition_drivers.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = raw_df.copy()
    df["Attrition_Flag"] = (df["Attrition"] == "Yes").astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1. Class distribution
    counts = df["Attrition"].value_counts()
    colors = ["#2b5c8f", "#d95f02"]
    bars = axes[0, 0].bar(counts.index, counts.values, color=colors, width=0.55)
    axes[0, 0].set_title("Target Class Distribution (Imbalance: 83.9% vs 16.1%)", fontweight="bold")
    axes[0, 0].set_ylabel("Employee Count")
    for b, v in zip(bars, counts.values):
        axes[0, 0].text(
            b.get_x() + b.get_width() / 2,
            v + 20,
            f"{v} ({v / len(df) * 100:.1f}%)",
            ha="center",
            fontweight="bold",
        )
    axes[0, 0].set_ylim(0, max(counts.values) * 1.15)

    # 2. Attrition rate by OverTime & MaritalStatus
    ot_ms = df.groupby(["MaritalStatus", "OverTime"])["Attrition_Flag"].mean().unstack() * 100
    ot_ms.plot(kind="bar", ax=axes[0, 1], color=["#4c72b0", "#dd8452"], rot=0)
    axes[0, 1].set_title("Attrition Rate (%) by Marital Status & OverTime", fontweight="bold")
    axes[0, 1].set_ylabel("Attrition Rate (%)")
    axes[0, 1].legend(title="OverTime")

    # 3. Attrition rate by JobRole
    role_rate = (df.groupby("JobRole")["Attrition_Flag"].mean() * 100).sort_values()
    role_rate.plot(kind="barh", ax=axes[1, 0], color="#3b7a57")
    axes[1, 0].set_title("Attrition Rate (%) Across Job Roles", fontweight="bold")
    axes[1, 0].set_xlabel("Attrition Rate (%)")
    for i, v in enumerate(role_rate.values):
        axes[1, 0].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    axes[1, 0].set_xlim(0, role_rate.max() * 1.18)

    # 4. MonthlyIncome distribution by Attrition
    sns.boxplot(
        data=df,
        x="Attrition",
        y="MonthlyIncome",
        hue="Attrition",
        palette={"No": "#2b5c8f", "Yes": "#d95f02"},
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Monthly Income Distribution by Attrition Status", fontweight="bold")
    axes[1, 1].set_ylabel("Monthly Income ($)")

    fig.suptitle("IBM HR Analytics Dataset — Exploratory Attrition Analysis (n = 1,470)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cv_boxplot(cv_all_df: pd.DataFrame, out_path: Path | None = None) -> Path:
    """Plot 10-fold Stratified CV ROC-AUC distributions for all 12 models."""
    if out_path is None:
        out_path = FIGURES_DIR / "cv_boxplot.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = cv_all_df.sort_values("CV_ROCAUC_Mean", ascending=True)
    fold_lists = ordered["CV_Fold_ROCAUC_List"].tolist()
    labels = ordered["Model"].tolist()

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bp = ax.boxplot(fold_lists, vert=False, patch_artist=True, labels=labels, showmeans=True)
    palette = sns.color_palette("viridis", len(labels))
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xlabel("10-Fold Stratified CV ROC-AUC", fontweight="bold")
    ax.set_title("10-Fold Stratified Cross-Validation ROC-AUC Across All 12 Models", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_and_pr_curves(
    y_test: np.ndarray,
    test_probs: Dict[str, np.ndarray],
    ordered_models: List[str],
) -> Tuple[Path, Path]:
    """Generate publication-quality ROC and Precision-Recall curves for all 12 models."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    roc_path = FIGURES_DIR / "roc_curves_all_models.png"
    pr_path = FIGURES_DIR / "pr_curves_all_models.png"

    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(ordered_models))]

    # ROC Curve
    fig, ax = plt.subplots(figsize=(10, 8))
    for idx, name in enumerate(ordered_models):
        prob = test_probs[name]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        lw = 2.6 if idx < 3 else 1.5
        ls = "-" if idx < 6 else "--"
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", color=colors[idx], linewidth=lw, linestyle=ls)

    ax.plot([0, 1], [0, 1], "k:", linewidth=1.3, label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontweight="bold")
    ax.set_title("ROC Curves — Hold-Out Stratified Test Set (All 12 Models)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Precision-Recall Curve
    baseline_prevalence = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(10, 8))
    for idx, name in enumerate(ordered_models):
        prob = test_probs[name]
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap_val = average_precision_score(y_test, prob)
        lw = 2.6 if idx < 3 else 1.5
        ls = "-" if idx < 6 else "--"
        ax.plot(rec, prec, label=f"{name} (AP = {ap_val:.4f})", color=colors[idx], linewidth=lw, linestyle=ls)

    ax.axhline(baseline_prevalence, color="k", linestyle=":", linewidth=1.3, label=f"No-Skill Baseline (AP = {baseline_prevalence:.4f})")
    ax.set_xlabel("Recall (True Positive Rate)", fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontweight="bold")
    ax.set_title("Precision-Recall Curves — Hold-Out Stratified Test Set (All 12 Models)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(pr_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return roc_path, pr_path


def plot_confusion_matrices_grid(
    y_test: np.ndarray,
    test_probs: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
    ordered_models: List[str],
    out_path: Path | None = None,
) -> Path:
    """Plot 3x4 confusion matrix grid for all 12 models."""
    if out_path is None:
        out_path = FIGURES_DIR / "confusion_matrices_grid.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 4, figsize=(16, 11.5))
    axes_flat = axes.ravel()

    for idx, name in enumerate(ordered_models):
        ax = axes_flat[idx]
        th = thresholds.get(name, 0.50)
        preds = (test_probs[name] >= th).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred No", "Pred Yes"],
            yticklabels=["True No", "True Yes"],
            annot_kws={"size": 11, "weight": "bold"},
        )
        f1 = f1_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        ax.set_title(f"{name}\n(th={th:.2f} | F1={f1:.3f}, Rec={rec:.3f})", fontsize=9.5, fontweight="bold")
        ax.set_xlabel(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}", fontsize=8.5)

    for j in range(len(ordered_models), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Confusion Matrices Across All 12 Models (OOF-Calibrated Thresholds)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison_bar(test_opt_df: pd.DataFrame, out_path: Path | None = None) -> Path:
    """Plot multi-metric bar chart comparing all 12 models on the test set."""
    if out_path is None:
        out_path = FIGURES_DIR / "model_comparison_bar.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    melted = test_opt_df.melt(
        id_vars="Model",
        value_vars=["ROC_AUC", "Avg_Precision", "F1_Score", "Balanced_Accuracy", "MCC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(14, 6.8))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_title("Multi-Metric Generalization Comparison on Stratified Test Set (All 12 Models)", fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Metric", bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_literature_comparison_table(
    test_050_df: pd.DataFrame,
    test_opt_df: pd.DataFrame,
    best_model_name: str,
) -> pd.DataFrame:
    """Combine verified published literature benchmarks with our experimental results."""
    lit_df = pd.DataFrame(PUBLISHED_LITERATURE)
    lit_df["Source_Type"] = "Published / Reference"

    best_050 = test_050_df[test_050_df["Model"] == best_model_name].iloc[0]
    best_opt = test_opt_df[test_opt_df["Model"] == best_model_name].iloc[0]

    # Also include our top Logistic Regression & Random Forest for direct apples-to-apples comparison
    lr_opt = test_opt_df[test_opt_df["Model"] == "Logistic Regression"].iloc[0]
    rf_opt = test_opt_df[test_opt_df["Model"] == "Random Forest"].iloc[0]

    exp_rows = [
        {
            "Study": "Ours (Proposed) - Best @ th=0.50",
            "Venue": "M.Tech Experimental (Leak-Free)",
            "Best_Model": best_model_name,
            "Imbalance_Handling": "In-Fold Tuned + Domain FE",
            "Reported_Accuracy_Pct": round(best_050["Accuracy"] * 100, 2),
            "Reported_Precision": round(best_050["Precision"], 4),
            "Reported_Recall": round(best_050["Recall"], 4),
            "Reported_F1": round(best_050["F1_Score"], 4),
            "Reported_ROCAUC": round(best_050["ROC_AUC"], 4),
            "Protocol_Notes": f"Stratified 80/20 test (n=294), AP={best_050['Avg_Precision']:.4f}, MCC={best_050['MCC']:.4f}, BalAcc={best_050['Balanced_Accuracy']:.4f}",
            "Source_Type": "Our Experiment",
        },
        {
            "Study": "Ours (Proposed) - Best @ OOF-Opt Th",
            "Venue": "M.Tech Experimental (Leak-Free)",
            "Best_Model": best_model_name,
            "Imbalance_Handling": f"In-Fold Tuned + OOF Th={best_opt['Threshold']:.2f}",
            "Reported_Accuracy_Pct": round(best_opt["Accuracy"] * 100, 2),
            "Reported_Precision": round(best_opt["Precision"], 4),
            "Reported_Recall": round(best_opt["Recall"], 4),
            "Reported_F1": round(best_opt["F1_Score"], 4),
            "Reported_ROCAUC": round(best_opt["ROC_AUC"], 4),
            "Protocol_Notes": f"Stratified 80/20 test (n=294), AP={best_opt['Avg_Precision']:.4f}, MCC={best_opt['MCC']:.4f}, BalAcc={best_opt['Balanced_Accuracy']:.4f}",
            "Source_Type": "Our Experiment",
        },
        {
            "Study": "Ours (Proposed) - Tuned LR",
            "Venue": "M.Tech Experimental (Leak-Free)",
            "Best_Model": "Logistic Regression",
            "Imbalance_Handling": f"In-Fold Tuned + OOF Th={lr_opt['Threshold']:.2f}",
            "Reported_Accuracy_Pct": round(lr_opt["Accuracy"] * 100, 2),
            "Reported_Precision": round(lr_opt["Precision"], 4),
            "Reported_Recall": round(lr_opt["Recall"], 4),
            "Reported_F1": round(lr_opt["F1_Score"], 4),
            "Reported_ROCAUC": round(lr_opt["ROC_AUC"], 4),
            "Protocol_Notes": f"Direct comparison vs Qutub LR & Ref Repo LR; AP={lr_opt['Avg_Precision']:.4f}, MCC={lr_opt['MCC']:.4f}",
            "Source_Type": "Our Experiment",
        },
        {
            "Study": "Ours (Proposed) - Tuned RF",
            "Venue": "M.Tech Experimental (Leak-Free)",
            "Best_Model": "Random Forest",
            "Imbalance_Handling": f"In-Fold Tuned + OOF Th={rf_opt['Threshold']:.2f}",
            "Reported_Accuracy_Pct": round(rf_opt["Accuracy"] * 100, 2),
            "Reported_Precision": round(rf_opt["Precision"], 4),
            "Reported_Recall": round(rf_opt["Recall"], 4),
            "Reported_F1": round(rf_opt["F1_Score"], 4),
            "Reported_ROCAUC": round(rf_opt["ROC_AUC"], 4),
            "Protocol_Notes": f"Direct comparison vs Pratt RF & Qutub RF; AP={rf_opt['Avg_Precision']:.4f}, MCC={rf_opt['MCC']:.4f}",
            "Source_Type": "Our Experiment",
        },
    ]

    combined = pd.concat([lit_df, pd.DataFrame(exp_rows)], ignore_index=True)
    cols = [
        "Source_Type",
        "Study",
        "Venue",
        "Best_Model",
        "Imbalance_Handling",
        "Reported_Accuracy_Pct",
        "Reported_Precision",
        "Reported_Recall",
        "Reported_F1",
        "Reported_ROCAUC",
        "Protocol_Notes",
    ]
    return combined[cols]


def save_classification_reports(
    reports_050: Dict[str, str],
    reports_opt: Dict[str, str],
    out_path: Path | None = None,
) -> Path:
    """Persist full classification reports for all models."""
    if out_path is None:
        out_path = REPORTS_DIR / "classification_reports_all_models.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunks: List[str] = []
    for name in reports_050:
        chunks.append("=" * 72)
        chunks.append(f"MODEL: {name}")
        chunks.append("--- Default Threshold (0.50) ---")
        chunks.append(reports_050[name])
        chunks.append("--- CV-OOF Calibrated Threshold ---")
        chunks.append(reports_opt[name])
    out_path.write_text("\n".join(chunks), encoding="utf-8")
    return out_path
