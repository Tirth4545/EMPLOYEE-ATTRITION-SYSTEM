"""SHAP Explainable AI pipeline: global importance, beeswarm/bar plots, and local waterfalls."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import RANDOM_STATE, SHAP_DIR

TREE_MODEL_TYPES = (
    XGBClassifier,
    LGBMClassifier,
    CatBoostClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    DecisionTreeClassifier,
)


def _normalize_shap_output(
    shap_vals: Any,
    expected_val: Any,
) -> Tuple[np.ndarray, float]:
    """Normalize SHAP values and expected value to positive-class 2D array and float."""
    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[1], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 3:
            sv = arr[:, :, 1]
        else:
            sv = arr

    if isinstance(expected_val, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_val, dtype=float).ravel()
        ev = float(ev_arr[1]) if ev_arr.size > 1 else float(ev_arr[0])
    else:
        ev = float(expected_val)

    return sv, ev


def compute_shap_for_model(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series | None = None,
    max_bg: int = 15,
    max_explain: int = 100,
) -> Tuple[np.ndarray, float, pd.DataFrame, List[str]]:
    """Compute SHAP values for either an ImbPipeline or an Ensemble classifier."""
    if isinstance(model, (VotingClassifier, StackingClassifier)):
        # Explain in raw+engineered feature space via OrdinalEncoder wrapper for unified HR interpretability
        cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
        num_cols = [c for c in X_train.columns if c not in cat_cols]
        ordered_cols = num_cols + cat_cols

        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train_num = X_train[num_cols].copy().astype(float)
        X_test_num = X_test[num_cols].copy().astype(float)
        if cat_cols:
            enc.fit(X_train[cat_cols])
            X_train_cat = pd.DataFrame(
                enc.transform(X_train[cat_cols]),
                columns=cat_cols,
                index=X_train.index,
            )
            X_test_cat = pd.DataFrame(
                enc.transform(X_test[cat_cols]),
                columns=cat_cols,
                index=X_test.index,
            )
            X_train_enc = pd.concat([X_train_num, X_train_cat], axis=1)[ordered_cols]
            X_test_enc = pd.concat([X_test_num, X_test_cat], axis=1)[ordered_cols]
        else:
            X_train_enc = X_train_num[ordered_cols]
            X_test_enc = X_test_num[ordered_cols]

        # Stratified sample for KernelExplainer speed while keeping all positive test cases
        if len(X_test_enc) > max_explain and y_test is not None:
            pos_mask = y_test.values == 1
            pos_idx = X_test_enc.index[pos_mask]
            neg_idx = X_test_enc.index[~pos_mask]
            rng = np.random.default_rng(RANDOM_STATE)
            n_neg = max(1, max_explain - len(pos_idx))
            chosen_neg = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
            keep_idx = pos_idx.tolist() + chosen_neg.tolist()
            X_test_enc = X_test_enc.loc[keep_idx]

        def predict_fn(arr: np.ndarray) -> np.ndarray:
            df_in = pd.DataFrame(arr, columns=ordered_cols)
            for c in num_cols:
                df_in[c] = df_in[c].astype(float)
            if cat_cols:
                cat_arr = np.round(df_in[cat_cols].values).astype(int)
                for j, cats in enumerate(enc.categories_):
                    cat_arr[:, j] = np.clip(cat_arr[:, j], 0, len(cats) - 1)
                inv = enc.inverse_transform(cat_arr)
                for j, c in enumerate(cat_cols):
                    df_in[c] = inv[:, j]
            return model.predict_proba(df_in[X_train.columns])[:, 1]

        bg = shap.kmeans(X_train_enc, min(max_bg, len(X_train_enc)))
        explainer = shap.KernelExplainer(predict_fn, bg)
        sv_raw = explainer.shap_values(X_test_enc, nsamples=100, silent=True)
        sv, ev = _normalize_shap_output(sv_raw, explainer.expected_value)
        return sv, ev, X_test_enc, ordered_cols

    # Single ImbPipeline
    pre = model.named_steps["preprocessor"]
    selector = model.named_steps["selector"]
    clf = model.named_steps["clf"]

    X_train_t = pre.transform(X_train)
    X_test_t = pre.transform(X_test)
    feature_names = list(pre.get_feature_names_out())

    if selector != "passthrough":
        support = selector.get_support()
        X_train_t = selector.transform(X_train_t)
        X_test_t = selector.transform(X_test_t)
        feature_names = [f for f, keep in zip(feature_names, support) if keep]

    X_train_df = pd.DataFrame(X_train_t, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_t, columns=feature_names, index=X_test.index)

    if isinstance(clf, TREE_MODEL_TYPES):
        explainer = shap.TreeExplainer(clf)
        sv_raw = explainer.shap_values(X_test_df)
        sv, ev = _normalize_shap_output(sv_raw, explainer.expected_value)
    elif isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_train_df)
        sv_raw = explainer.shap_values(X_test_df)
        sv, ev = _normalize_shap_output(sv_raw, explainer.expected_value)
    else:
        bg = shap.kmeans(X_train_df, min(50, len(X_train_df)))
        explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg)
        sv_raw = explainer.shap_values(X_test_df, nsamples=150, silent=True)
        sv, ev = _normalize_shap_output(sv_raw, explainer.expected_value)

    return sv, ev, X_test_df, feature_names


def generate_shap_artifacts(
    model: Any,
    model_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob_test: np.ndarray,
    threshold: float,
    prefix: str = "best_model",
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[Path]]:
    """Compute SHAP values and save global, dependence, and waterfall visualizations."""
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    sv, base_val, X_explain_df, feature_names = compute_shap_for_model(
        model, X_train, X_test, y_test=y_test
    )
    # Align y_test and y_prob_test to the explained index subset
    prob_series = pd.Series(y_prob_test, index=X_test.index).loc[X_explain_df.index]
    y_test_aligned = y_test.loc[X_explain_df.index]

    # 1. Global SHAP Importance Table
    mean_abs = np.abs(sv).mean(axis=0)
    mean_signed = sv.mean(axis=0)
    # Spearman/Pearson correlation between feature value and SHAP value to describe predictive direction
    corrs = []
    for j in range(sv.shape[1]):
        col_vals = X_explain_df.iloc[:, j].values.astype(float)
        if np.std(col_vals) > 1e-12 and np.std(sv[:, j]) > 1e-12:
            corrs.append(float(np.corrcoef(col_vals, sv[:, j])[0, 1]))
        else:
            corrs.append(0.0)

    imp_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Mean_Abs_SHAP": mean_abs,
                "Mean_Signed_SHAP": mean_signed,
                "Feature_SHAP_Corr": corrs,
                "Predictive_Association": [
                    "Higher values associated with higher predicted attrition risk"
                    if c > 0.05
                    else (
                        "Higher values associated with lower predicted attrition risk"
                        if c < -0.05
                        else "Non-linear or context-dependent association"
                    )
                    for c in corrs
                ],
            }
        )
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    imp_csv = SHAP_DIR / f"{prefix}_shap_global_importance.csv"
    imp_df.to_csv(imp_csv, index=False)
    saved_paths.append(imp_csv)

    # 2. SHAP Beeswarm Summary Plot
    beeswarm_path = SHAP_DIR / f"{prefix}_shap_summary_beeswarm.png"
    plt.figure(figsize=(10.5, 8))
    shap.summary_plot(sv, X_explain_df, max_display=20, show=False)
    plt.title(f"SHAP Beeswarm Summary — {model_name} (Top 20 Predictive Attributes)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()
    saved_paths.append(beeswarm_path)

    # 3. SHAP Global Bar Plot
    bar_path = SHAP_DIR / f"{prefix}_shap_bar_importance.png"
    plt.figure(figsize=(10, 7.5))
    shap.summary_plot(sv, X_explain_df, plot_type="bar", max_display=20, show=False)
    plt.title(f"Global Feature Importance (Mean |SHAP|) — {model_name}", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    saved_paths.append(bar_path)

    # 4. SHAP Dependence Plots (Top 4 features)
    top_4 = imp_df["Feature"].head(4).tolist()
    dep_path = SHAP_DIR / f"{prefix}_shap_dependence_top4.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax, feat_name in zip(axes.ravel(), top_4):
        shap.dependence_plot(
            feat_name,
            sv,
            X_explain_df,
            interaction_index="auto",
            ax=ax,
            show=False,
        )
        ax.set_title(f"SHAP Dependence: {feat_name}", fontweight="bold")
    fig.suptitle(f"SHAP Dependence Plots (Top 4 Features) — {model_name}", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(dep_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(dep_path)

    # 5. Select 3 informative individual test employees for Waterfall Explanations
    y_true_arr = y_test_aligned.values
    y_prob_aligned = prob_series.values
    y_pred_arr = (y_prob_aligned >= threshold).astype(int)

    tp_idx = np.where((y_true_arr == 1) & (y_pred_arr == 1))[0]
    tn_idx = np.where((y_true_arr == 0) & (y_pred_arr == 0))[0]
    borderline_idx = np.argsort(np.abs(y_prob_aligned - threshold))

    chosen_cases: List[Tuple[str, str, int]] = []
    if len(tp_idx) > 0:
        best_tp = int(tp_idx[np.argmax(y_prob_aligned[tp_idx])])
        chosen_cases.append(("high_risk_tp", "High-Risk True Positive (Employee Left)", best_tp))
    if len(tn_idx) > 0:
        best_tn = int(tn_idx[np.argmin(y_prob_aligned[tn_idx])])
        chosen_cases.append(("low_risk_tn", "Low-Risk True Negative (Employee Stayed)", best_tn))
    for cand in borderline_idx:
        if int(cand) not in [c[2] for c in chosen_cases]:
            label_txt = "Borderline Employee Case"
            if y_true_arr[cand] == 1 and y_pred_arr[cand] == 0:
                label_txt = "Borderline False Negative (Employee Left)"
            elif y_true_arr[cand] == 0 and y_pred_arr[cand] == 1:
                label_txt = "Borderline False Positive (Employee Stayed)"
            chosen_cases.append(("borderline_case", label_txt, int(cand)))
            break

    case_summaries: List[Dict[str, Any]] = []
    for slug, desc, pos_idx in chosen_cases:
        exp = shap.Explanation(
            values=sv[pos_idx],
            base_values=base_val,
            data=X_explain_df.iloc[pos_idx].values,
            feature_names=feature_names,
        )
        wf_path = SHAP_DIR / f"{prefix}_shap_waterfall_{slug}.png"
        plt.figure(figsize=(10.5, 7.2))
        shap.plots.waterfall(exp, max_display=14, show=False)
        plt.title(
            f"{desc}\nPredicted Prob={y_prob_aligned[pos_idx]:.3f} | Actual={ 'Yes' if y_true_arr[pos_idx]==1 else 'No' }",
            fontweight="bold",
            pad=12,
        )
        plt.tight_layout()
        plt.savefig(wf_path, dpi=300, bbox_inches="tight")
        plt.close()
        saved_paths.append(wf_path)

        # Top contributing features for narrative report
        contrib_order = np.argsort(np.abs(sv[pos_idx]))[::-1][:6]
        top_contribs = [
            {
                "feature": feature_names[j],
                "value": round(float(X_explain_df.iloc[pos_idx, j]), 4),
                "shap_value": round(float(sv[pos_idx, j]), 4),
            }
            for j in contrib_order
        ]
        case_summaries.append(
            {
                "case_slug": slug,
                "case_label": desc,
                "test_row_index": int(X_explain_df.index[pos_idx]),
                "actual_attrition": "Yes" if y_true_arr[pos_idx] == 1 else "No",
                "predicted_prob": round(float(y_prob_aligned[pos_idx]), 4),
                "predicted_label": "Yes" if y_pred_arr[pos_idx] == 1 else "No",
                "base_value": round(float(base_val), 4),
                "top_contributions": top_contribs,
                "waterfall_plot": str(wf_path),
            }
        )

    cases_csv = SHAP_DIR / f"{prefix}_shap_individual_cases.csv"
    pd.DataFrame(
        [
            {
                "Case": c["case_label"],
                "Row_Index": c["test_row_index"],
                "Actual": c["actual_attrition"],
                "Predicted_Prob": c["predicted_prob"],
                "Predicted_Label": c["predicted_label"],
                "Top_Drivers": "; ".join(
                    f"{d['feature']}={d['value']} (SHAP={d['shap_value']:+.3f})"
                    for d in c["top_contributions"]
                ),
            }
            for c in case_summaries
        ]
    ).to_csv(cases_csv, index=False)
    saved_paths.append(cases_csv)

    return imp_df, case_summaries, saved_paths
