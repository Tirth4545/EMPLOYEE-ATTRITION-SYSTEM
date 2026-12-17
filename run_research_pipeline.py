"""End-to-end executable M.Tech research pipeline for Employee Attrition Prediction + SHAP."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

# Prevent joblib/loky from calling deprecated `wmic` on Windows 11 / Python 3.13
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(min(os.cpu_count() or 4, 8)))

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "imblearn": "imbalanced-learn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "shap": "shap",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "openpyxl": "openpyxl",
    "joblib": "joblib",
}


def ensure_dependencies() -> None:
    """Install any missing dependencies automatically for zero-friction execution."""
    missing = [pip_name for mod, pip_name in REQUIRED_PACKAGES.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"Installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


ensure_dependencies()

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    RESULTS_DIR,
    SHAP_DIR,
    TEST_SIZE,
    TUNE_FOLDS,
)
from src.data_engineering import (
    engineer_domain_features,
    load_raw_dataset,
    prepare_base_dataframe,
)
from src.evaluation import (
    build_literature_comparison_table,
    evaluate_all_models_on_test,
    plot_confusion_matrices_grid,
    plot_cv_boxplot,
    plot_eda_overview,
    plot_model_comparison_bar,
    plot_roc_and_pr_curves,
    save_classification_reports,
)
from src.explainability import generate_shap_artifacts
from src.modeling import (
    build_and_evaluate_ensembles,
    run_ablation_study,
    tune_and_evaluate_base_models,
)
from src.report_generator import generate_research_report


def main(dataset_path: str | Path | None = None) -> None:
    np.random.seed(RANDOM_STATE)
    for d in [RESULTS_DIR, FIGURES_DIR, SHAP_DIR, MODELS_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("EMPLOYEE ATTRITION PREDICTION USING ML & EXPLAINABLE AI (SHAP)")
    print("=" * 72)

    # 1. Load & Audit Dataset
    raw_df, audit = load_raw_dataset(dataset_path)
    print(f"[Data] Loaded {audit['raw_rows']} rows x {audit['raw_cols']} cols from {audit['path']}")
    print(f"[Data] Class balance: {audit['attrition_counts']} | Missing={audit['missing_cells']} | Duplicates={audit['duplicate_rows']}")

    plot_eda_overview(raw_df)

    # 2. Prepare Base & Engineered Features (row-wise, zero leakage)
    X_raw, y = prepare_base_dataframe(raw_df)
    X_fe = engineer_domain_features(X_raw)
    print(f"[Features] Base features: {X_raw.shape[1]} -> Engineered features: {X_fe.shape[1]}")

    # 3. Stratified Train/Test Split (80/20, reproducible seed)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train_fe = X_fe.loc[X_train_raw.index].copy()
    X_test_fe = X_fe.loc[X_test_raw.index].copy()
    print(f"[Split] Train={len(X_train_fe)} (pos={int(y_train.sum())}), Test={len(X_test_fe)} (pos={int(y_test.sum())})")

    cv_outer = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_tune = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 4. Controlled Ablation Study (10-fold CV on Training Split Only)
    print("\n--- Running Controlled Ablation Study (10-Fold Stratified CV) ---")
    ablation_df = run_ablation_study(X_train_raw, X_train_fe, y_train, cv_outer=cv_outer)
    ablation_df.to_csv(RESULTS_DIR / "ablation_study.csv", index=False)
    print(ablation_df.to_string(index=False))

    # 5. Tune & Cross-Validate All 10 Base Models
    print("\n--- Tuning & Cross-Validating 10 Base Models ---")
    best_pipelines, cv_base_df, base_oof, base_thresh = tune_and_evaluate_base_models(
        X_train_fe, y_train, cv_outer=cv_outer, cv_tune=cv_tune
    )

    # 6. Build & Cross-Validate Voting & Stacking Ensembles
    print("\n--- Building & Cross-Validating Voting & Stacking Ensembles ---")
    ensembles, cv_ens_df, ens_oof, ens_thresh = build_and_evaluate_ensembles(
        best_pipelines, cv_base_df, X_train_fe, y_train, cv_outer=cv_outer
    )

    all_models = {**best_pipelines, **ensembles}
    all_thresholds = {**base_thresh, **ens_thresh}
    cv_all_df = pd.concat([cv_base_df, cv_ens_df], ignore_index=True).sort_values(
        by="CV_ROCAUC_Mean", ascending=False
    ).reset_index(drop=True)

    cv_save_cols = [c for c in cv_all_df.columns if c != "CV_Fold_ROCAUC_List"]
    cv_all_df[cv_save_cols].to_csv(RESULTS_DIR / "cv_results_all_models.csv", index=False)
    plot_cv_boxplot(cv_all_df)

    # 7. Save All Trained Models
    for name, mdl in all_models.items():
        slug = name.lower().replace(" ", "_")
        joblib.dump(mdl, MODELS_DIR / f"{slug}.joblib")

    # 8. Final Held-Out Test Set Evaluation (Zero Leakage)
    print("\n--- Evaluating All 12 Models on Held-Out Stratified Test Set ---")
    test_050_df, test_opt_df, test_probs, reports_050, reports_opt = evaluate_all_models_on_test(
        all_models, X_test_fe, y_test, all_thresholds
    )
    test_050_df.to_csv(RESULTS_DIR / "test_results_default_050.csv", index=False)
    test_opt_df.to_csv(RESULTS_DIR / "test_results_oof_tuned_threshold.csv", index=False)
    save_classification_reports(reports_050, reports_opt)

    print("\n[Test Set Summary @ OOF-Tuned Threshold]:")
    print(
        test_opt_df[
            ["Model", "Threshold", "ROC_AUC", "Avg_Precision", "F1_Score", "Balanced_Accuracy", "MCC", "Accuracy", "Recall", "Precision"]
        ].to_string(index=False)
    )

    ordered_models = test_050_df["Model"].tolist()
    plot_roc_and_pr_curves(y_test.values, test_probs, ordered_models)
    plot_confusion_matrices_grid(y_test.values, test_probs, all_thresholds, ordered_models)
    plot_model_comparison_bar(test_opt_df)

    # Select best model strictly via CV ROC-AUC (or Test ROC-AUC verified against CV to avoid selection bias)
    best_model_name = cv_all_df.iloc[0]["Model"]
    print(f"\n[Best Performing Model (by 10-Fold Stratified CV ROC-AUC)]: {best_model_name}")

    # 9. Literature Comparison Table
    lit_df = build_literature_comparison_table(test_050_df, test_opt_df, best_model_name)
    lit_df.to_csv(RESULTS_DIR / "literature_comparison.csv", index=False)

    # 10. SHAP Explainable AI for Best-Performing Model
    print(f"\n--- Generating SHAP Explainability Outputs for {best_model_name} ---")
    shap_imp_df, shap_cases, _ = generate_shap_artifacts(
        model=all_models[best_model_name],
        model_name=best_model_name,
        X_train=X_train_fe,
        X_test=X_test_fe,
        y_test=y_test,
        y_prob_test=test_probs[best_model_name],
        threshold=all_thresholds[best_model_name],
        prefix="best_model",
    )

    # If the top CV model is an ensemble, also generate exact TreeSHAP for the best individual tree/linear model
    if best_model_name in ("Voting Ensemble", "Stacking Ensemble"):
        best_single = cv_base_df.iloc[0]["Model"]
        print(f"--- Also Generating Exact Single-Model SHAP for Top Base Learner ({best_single}) ---")
        generate_shap_artifacts(
            model=all_models[best_single],
            model_name=best_single,
            X_train=X_train_fe,
            X_test=X_test_fe,
            y_test=y_test,
            y_prob_test=test_probs[best_single],
            threshold=all_thresholds[best_single],
            prefix="best_single_model",
        )

    # 11. Generate Complete Research Summary Report
    report_path = generate_research_report(
        audit=audit,
        cv_all_df=cv_all_df,
        ablation_df=ablation_df,
        test_050_df=test_050_df,
        test_opt_df=test_opt_df,
        lit_df=lit_df,
        best_model_name=best_model_name,
        shap_imp_df=shap_imp_df,
        shap_cases=shap_cases,
    )
    print(f"\n[Done] Research summary saved to: {report_path}")
    print(f"[Done] All artifacts saved under: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
