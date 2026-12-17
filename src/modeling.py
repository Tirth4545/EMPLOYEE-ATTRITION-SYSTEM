"""Model definitions, hyperparameter tuning, ablation experiments, and ensemble builders."""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import CV_FOLDS, RANDOM_STATE, TUNE_FOLDS
from .data_engineering import build_preprocessor, get_feature_groups

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _make_sampler_options(include_smote: bool = True) -> List[Any]:
    if not include_smote:
        return ["passthrough"]
    return [
        "passthrough",
        SMOTE(random_state=RANDOM_STATE, k_neighbors=5),
        BorderlineSMOTE(random_state=RANDOM_STATE, k_neighbors=5),
        SMOTETomek(random_state=RANDOM_STATE),
    ]


def _make_selector_options(include_fs: bool = True) -> List[Any]:
    if not include_fs:
        return ["passthrough"]
    return [
        "passthrough",
        SelectFromModel(
            ExtraTreesClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            ),
            threshold="0.75*median",
        ),
        SelectKBest(score_func=mutual_info_classif, k=35),
        SelectKBest(score_func=mutual_info_classif, k=45),
    ]


def get_base_model_specs(scale_pos_weight: float) -> Dict[str, Dict[str, Any]]:
    """Define the 10 individual ML model specifications and hyperparameter spaces."""
    specs: Dict[str, Dict[str, Any]] = {
        "Logistic Regression": {
            "estimator": LogisticRegression(
                max_iter=3000,
                random_state=RANDOM_STATE,
                solver="saga",
            ),
            "scale_numeric": True,
            "n_iter": 28,
            "param_distributions": {
                "sampler": ["passthrough", "passthrough"] + _make_sampler_options(True)[1:],
                "selector": ["passthrough", "passthrough"] + _make_selector_options(True)[1:],
                "clf__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
                "clf__l1_ratio": [0.0, 0.0, 0.25, 0.5, 0.75, 1.0],
                "clf__penalty": ["elasticnet"],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "SVM": {
            "estimator": SVC(
                probability=True,
                random_state=RANDOM_STATE,
            ),
            "scale_numeric": True,
            "n_iter": 24,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__C": loguniform(0.05, 30.0),
                "clf__kernel": ["rbf", "linear"],
                "clf__gamma": ["scale", "auto", 0.01, 0.05, 0.1],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "KNN": {
            "estimator": KNeighborsClassifier(),
            "scale_numeric": True,
            "n_iter": 22,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__n_neighbors": randint(3, 35),
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan", "minkowski"],
            },
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "n_iter": 24,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__max_depth": [3, 4, 5, 6, 8, 10, None],
                "clf__min_samples_split": randint(2, 25),
                "clf__min_samples_leaf": randint(1, 15),
                "clf__criterion": ["gini", "entropy"],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            "scale_numeric": False,
            "n_iter": 14,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__n_estimators": [200, 300, 450],
                "clf__max_depth": [5, 8, 10, 14, None],
                "clf__min_samples_split": randint(2, 16),
                "clf__min_samples_leaf": randint(1, 8),
                "clf__max_features": ["sqrt", "log2", 0.4, 0.6],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
        },
        "Extra Trees": {
            "estimator": ExtraTreesClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            "scale_numeric": False,
            "n_iter": 14,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__n_estimators": [200, 300, 450],
                "clf__max_depth": [6, 8, 12, 16, None],
                "clf__min_samples_split": randint(2, 16),
                "clf__min_samples_leaf": randint(1, 8),
                "clf__max_features": ["sqrt", "log2", 0.5, 0.7],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "scale_numeric": False,
            "n_iter": 14,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__n_estimators": [100, 150, 250],
                "clf__learning_rate": loguniform(0.015, 0.18),
                "clf__max_depth": [2, 3, 4],
                "clf__subsample": uniform(0.7, 0.3),
                "clf__min_samples_leaf": randint(1, 12),
            },
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=1,
                verbosity=0,
            ),
            "scale_numeric": False,
            "n_iter": 18,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__n_estimators": [150, 250, 350],
                "clf__learning_rate": loguniform(0.01, 0.18),
                "clf__max_depth": [2, 3, 4, 5],
                "clf__subsample": uniform(0.65, 0.35),
                "clf__colsample_bytree": uniform(0.55, 0.45),
                "clf__reg_alpha": loguniform(1e-3, 5.0),
                "clf__reg_lambda": loguniform(0.1, 10.0),
                "clf__scale_pos_weight": [1.0, scale_pos_weight * 0.6, scale_pos_weight],
            },
        },
        "LightGBM": {
            "estimator": LGBMClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbose=-1,
            ),
            "scale_numeric": False,
            "n_iter": 18,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__n_estimators": [150, 250, 350],
                "clf__learning_rate": loguniform(0.01, 0.18),
                "clf__num_leaves": randint(7, 40),
                "clf__max_depth": [3, 4, 6, -1],
                "clf__subsample": uniform(0.65, 0.35),
                "clf__colsample_bytree": uniform(0.55, 0.45),
                "clf__reg_alpha": loguniform(1e-3, 5.0),
                "clf__reg_lambda": loguniform(0.1, 10.0),
                "clf__class_weight": [None, "balanced"],
            },
        },
        "CatBoost": {
            "estimator": CatBoostClassifier(
                random_seed=RANDOM_STATE,
                verbose=0,
                thread_count=1,
            ),
            "scale_numeric": False,
            "n_iter": 14,
            "param_distributions": {
                "sampler": _make_sampler_options(True),
                "selector": _make_selector_options(True),
                "clf__iterations": [200, 350, 450],
                "clf__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.12],
                "clf__depth": [3, 4, 5, 6],
                "clf__l2_leaf_reg": [1.0, 3.0, 5.0, 8.0, 12.0],
                "clf__auto_class_weights": ["None", "Balanced", "SqrtBalanced"],
            },
        },
    }
    return specs


def build_pipeline(
    estimator: Any,
    numeric_cols: List[str],
    categorical_cols: List[str],
    scale_numeric: bool = True,
    sampler: Any = "passthrough",
    selector: Any = "passthrough",
) -> ImbPipeline:
    """Create a leak-free imbalanced-learn Pipeline."""
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=scale_numeric)
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("sampler", sampler),
            ("selector", selector),
            ("clf", estimator),
        ]
    )


def find_optimal_oof_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find classification threshold maximizing F1 on out-of-fold training probabilities."""
    thresholds = np.linspace(0.20, 0.70, 101)
    best_thresh = 0.50
    best_score = -1.0
    for th in thresholds:
        preds = (y_prob >= th).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        mcc = matthews_corrcoef(y_true, preds)
        # Composite tie-breaker favors higher F1 then MCC
        combined = f1 + 0.05 * mcc
        if combined > best_score:
            best_score = combined
            best_thresh = float(th)
    return best_thresh


def tune_and_evaluate_base_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_outer: StratifiedKFold | None = None,
    cv_tune: StratifiedKFold | None = None,
) -> Tuple[Dict[str, ImbPipeline], pd.DataFrame, Dict[str, np.ndarray], Dict[str, float]]:
    """Tune all 10 base models using RandomizedSearchCV and evaluate 10-fold CV."""
    if cv_outer is None:
        cv_outer = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    if cv_tune is None:
        cv_tune = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    numeric_cols, categorical_cols = get_feature_groups(X_train)
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    specs = get_base_model_specs(scale_pos_weight)
    best_pipelines: Dict[str, ImbPipeline] = {}
    cv_rows: List[Dict[str, Any]] = []
    oof_probs: Dict[str, np.ndarray] = {}
    opt_thresholds: Dict[str, float] = {}

    scoring = {
        "roc_auc": "roc_auc",
        "avg_precision": "average_precision",
        "f1": "f1",
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
        "recall": "recall",
        "precision": "precision",
    }

    for name, spec in specs.items():
        t0 = time.perf_counter()
        base_pipe = build_pipeline(
            estimator=spec["estimator"],
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            scale_numeric=spec["scale_numeric"],
        )

        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=spec["param_distributions"],
            n_iter=spec["n_iter"],
            scoring="roc_auc",
            cv=cv_tune,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        best_pipelines[name] = best_pipe

        # 10-fold Stratified CV on the tuned pipeline (all preprocessing & SMOTE inside each fold)
        cv_out = cross_validate(
            clone(best_pipe),
            X_train,
            y_train,
            cv=cv_outer,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        oof_prob = cross_val_predict(
            clone(best_pipe),
            X_train,
            y_train,
            cv=cv_outer,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]

        opt_th = find_optimal_oof_threshold(y_train.values, oof_prob)
        oof_probs[name] = oof_prob
        opt_thresholds[name] = opt_th

        sampler_name = type(best_pipe.named_steps["sampler"]).__name__
        if sampler_name == "FunctionTransformer" or best_pipe.named_steps["sampler"] == "passthrough":
            sampler_name = "None (Class Weights/Raw)"
        selector_obj = best_pipe.named_steps["selector"]
        selector_name = "None" if selector_obj == "passthrough" else type(selector_obj).__name__

        elapsed = time.perf_counter() - t0
        cv_rows.append(
            {
                "Model": name,
                "CV_ROCAUC_Mean": float(np.mean(cv_out["test_roc_auc"])),
                "CV_ROCAUC_Std": float(np.std(cv_out["test_roc_auc"])),
                "CV_PR_AUC_Mean": float(np.mean(cv_out["test_avg_precision"])),
                "CV_PR_AUC_Std": float(np.std(cv_out["test_avg_precision"])),
                "CV_Accuracy_Mean": float(np.mean(cv_out["test_accuracy"])),
                "CV_BalancedAcc_Mean": float(np.mean(cv_out["test_balanced_accuracy"])),
                "CV_F1_Mean": float(np.mean(cv_out["test_f1"])),
                "CV_Recall_Mean": float(np.mean(cv_out["test_recall"])),
                "CV_Precision_Mean": float(np.mean(cv_out["test_precision"])),
                "OOF_ROCAUC": float(roc_auc_score(y_train, oof_prob)),
                "OOF_PR_AUC": float(average_precision_score(y_train, oof_prob)),
                "OOF_Opt_Threshold": opt_th,
                "OOF_F1_OptThresh": float(f1_score(y_train, (oof_prob >= opt_th).astype(int))),
                "Sampler": sampler_name,
                "Feature_Selector": selector_name,
                "Best_Params": str(search.best_params_),
                "Tune_CV_Time_s": round(elapsed, 2),
                "CV_Fold_ROCAUC_List": cv_out["test_roc_auc"].tolist(),
            }
        )
        print(
            f"[CV] {name:20s} | ROC-AUC={cv_rows[-1]['CV_ROCAUC_Mean']:.4f} ± {cv_rows[-1]['CV_ROCAUC_Std']:.4f} "
            f"| PR-AUC={cv_rows[-1]['CV_PR_AUC_Mean']:.4f} | OOF-F1@opt={cv_rows[-1]['OOF_F1_OptThresh']:.4f} "
            f"| Sampler={sampler_name} | {elapsed:.1f}s"
        )

    cv_df = pd.DataFrame(cv_rows).sort_values(by="CV_ROCAUC_Mean", ascending=False).reset_index(drop=True)
    return best_pipelines, cv_df, oof_probs, opt_thresholds


def build_and_evaluate_ensembles(
    best_pipelines: Dict[str, ImbPipeline],
    cv_df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_outer: StratifiedKFold | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, np.ndarray], Dict[str, float]]:
    """Build and cross-validate Soft Voting and Stacking Ensembles from top diverse base models."""
    if cv_outer is None:
        cv_outer = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Select diverse high-performing base learners (linear/kernel + bagging + boosting)
    preferred_pool = [
        "Logistic Regression",
        "SVM",
        "Random Forest",
        "Extra Trees",
        "Gradient Boosting",
        "XGBoost",
        "LightGBM",
        "CatBoost",
    ]
    ranked = [m for m in cv_df["Model"].tolist() if m in preferred_pool]
    # Keep top 5 diverse models, ensuring at least one linear/SVM and top tree/boosting models
    top_models: List[str] = []
    for candidate in ranked:
        if len(top_models) < 5:
            top_models.append(candidate)
    if "Logistic Regression" in ranked and "Logistic Regression" not in top_models:
        top_models[-1] = "Logistic Regression"

    print(f"\n[Ensemble Base Learners Selected]: {top_models}")

    voting_estimators = [(m.lower().replace(" ", "_"), clone(best_pipelines[m])) for m in top_models]
    # Weight votes slightly toward top-ranked models while keeping diversity
    weights = [max(1, 5 - i) for i in range(len(top_models))]

    voting_clf = VotingClassifier(
        estimators=voting_estimators,
        voting="soft",
        weights=weights,
        n_jobs=1,
    )

    stacking_estimators = [(m.lower().replace(" ", "_"), clone(best_pipelines[m])) for m in top_models]
    stacking_clf = StackingClassifier(
        estimators=stacking_estimators,
        final_estimator=LogisticRegression(C=0.5, max_iter=2000, random_state=RANDOM_STATE),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        stack_method="predict_proba",
        n_jobs=1,
        passthrough=False,
    )

    ensembles = {
        "Voting Ensemble": voting_clf,
        "Stacking Ensemble": stacking_clf,
    }

    scoring = {
        "roc_auc": "roc_auc",
        "avg_precision": "average_precision",
        "f1": "f1",
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
        "recall": "recall",
        "precision": "precision",
    }

    ens_rows: List[Dict[str, Any]] = []
    ens_oof: Dict[str, np.ndarray] = {}
    ens_thresh: Dict[str, float] = {}

    for name, ens in ensembles.items():
        t0 = time.perf_counter()
        cv_out = cross_validate(
            clone(ens),
            X_train,
            y_train,
            cv=cv_outer,
            scoring=scoring,
            n_jobs=-1,
        )
        oof_prob = cross_val_predict(
            clone(ens),
            X_train,
            y_train,
            cv=cv_outer,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        opt_th = find_optimal_oof_threshold(y_train.values, oof_prob)

        fitted_ens = clone(ens)
        fitted_ens.fit(X_train, y_train)
        ensembles[name] = fitted_ens
        ens_oof[name] = oof_prob
        ens_thresh[name] = opt_th

        elapsed = time.perf_counter() - t0
        ens_rows.append(
            {
                "Model": name,
                "CV_ROCAUC_Mean": float(np.mean(cv_out["test_roc_auc"])),
                "CV_ROCAUC_Std": float(np.std(cv_out["test_roc_auc"])),
                "CV_PR_AUC_Mean": float(np.mean(cv_out["test_avg_precision"])),
                "CV_PR_AUC_Std": float(np.std(cv_out["test_avg_precision"])),
                "CV_Accuracy_Mean": float(np.mean(cv_out["test_accuracy"])),
                "CV_BalancedAcc_Mean": float(np.mean(cv_out["test_balanced_accuracy"])),
                "CV_F1_Mean": float(np.mean(cv_out["test_f1"])),
                "CV_Recall_Mean": float(np.mean(cv_out["test_recall"])),
                "CV_Precision_Mean": float(np.mean(cv_out["test_precision"])),
                "OOF_ROCAUC": float(roc_auc_score(y_train, oof_prob)),
                "OOF_PR_AUC": float(average_precision_score(y_train, oof_prob)),
                "OOF_Opt_Threshold": opt_th,
                "OOF_F1_OptThresh": float(f1_score(y_train, (oof_prob >= opt_th).astype(int))),
                "Sampler": f"Heterogeneous ({', '.join(top_models)})",
                "Feature_Selector": "Per-Base-Learner",
                "Best_Params": f"Base={top_models}",
                "Tune_CV_Time_s": round(elapsed, 2),
                "CV_Fold_ROCAUC_List": cv_out["test_roc_auc"].tolist(),
            }
        )
        print(
            f"[CV] {name:20s} | ROC-AUC={ens_rows[-1]['CV_ROCAUC_Mean']:.4f} ± {ens_rows[-1]['CV_ROCAUC_Std']:.4f} "
            f"| PR-AUC={ens_rows[-1]['CV_PR_AUC_Mean']:.4f} | OOF-F1@opt={ens_rows[-1]['OOF_F1_OptThresh']:.4f} "
            f"| {elapsed:.1f}s"
        )

    return ensembles, pd.DataFrame(ens_rows), ens_oof, ens_thresh


def run_ablation_study(
    X_train_raw: pd.DataFrame,
    X_train_fe: pd.DataFrame,
    y_train: pd.Series,
    cv_outer: StratifiedKFold | None = None,
) -> pd.DataFrame:
    """Compare methodological regimes cleanly using 10-fold CV on the training split."""
    if cv_outer is None:
        cv_outer = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Reference-style manual binarized features (re-implemented leak-free on train split)
    ref_df = X_train_raw.copy()
    sat_cols = [
        "EnvironmentSatisfaction",
        "JobInvolvement",
        "JobSatisfaction",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
    ]
    ref_df["Total_Satisfaction_bool"] = (ref_df[sat_cols].mean(axis=1) >= 2.8).astype(int)
    ref_df.drop(columns=sat_cols, inplace=True)
    ref_df["Age_bool"] = (ref_df["Age"] < 35).astype(int)
    ref_df["DailyRate_bool"] = (ref_df["DailyRate"] < 800).astype(int)
    ref_df["Department_bool"] = (ref_df["Department"] == "Research & Development").astype(int)
    ref_df["DistanceFromHome_bool"] = (ref_df["DistanceFromHome"] > 10).astype(int)
    ref_df["JobRole_bool"] = (ref_df["JobRole"] == "Laboratory Technician").astype(int)
    ref_df["HourlyRate_bool"] = (ref_df["HourlyRate"] < 65).astype(int)
    ref_df["MonthlyIncome_bool"] = (ref_df["MonthlyIncome"] < 4000).astype(int)
    ref_df["NumCompaniesWorked_bool"] = (ref_df["NumCompaniesWorked"] > 3).astype(int)
    ref_df["TotalWorkingYears_bool"] = (ref_df["TotalWorkingYears"] < 8).astype(int)
    ref_df["YearsAtCompany_bool"] = (ref_df["YearsAtCompany"] < 3).astype(int)
    ref_df["YearsInCurrentRole_bool"] = (ref_df["YearsInCurrentRole"] < 3).astype(int)
    ref_df["YearsSinceLastPromotion_bool"] = (ref_df["YearsSinceLastPromotion"] < 1).astype(int)
    ref_df["YearsWithCurrManager_bool"] = (ref_df["YearsWithCurrManager"] < 1).astype(int)
    ref_df.drop(
        columns=[
            "Age",
            "DailyRate",
            "Department",
            "DistanceFromHome",
            "JobRole",
            "HourlyRate",
            "MonthlyIncome",
            "NumCompaniesWorked",
            "TotalWorkingYears",
            "YearsAtCompany",
            "YearsInCurrentRole",
            "YearsSinceLastPromotion",
            "YearsWithCurrManager",
            "MonthlyRate",
            "PercentSalaryHike",
        ],
        inplace=True,
    )

    ref_cat = [c for c in ["BusinessTravel", "EducationField", "Gender", "MaritalStatus", "OverTime"] if c in ref_df.columns]
    ref_num = [c for c in ref_df.columns if c not in ref_cat]
    raw_num, raw_cat = get_feature_groups(X_train_raw)
    fe_num, fe_cat = get_feature_groups(X_train_fe)

    experiments = [
        (
            "1. Reference Binarized Features + LR (No Imbalance)",
            ref_df,
            build_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), ref_num, ref_cat, True),
        ),
        (
            "2. Raw Continuous/Ordinal Features + LR (Scaled)",
            X_train_raw,
            build_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), raw_num, raw_cat, True),
        ),
        (
            "3. Domain FE + LR (Scaled)",
            X_train_fe,
            build_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), fe_num, fe_cat, True),
        ),
        (
            "4. Domain FE + LR + Balanced Class Weights",
            X_train_fe,
            build_pipeline(
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
                fe_num,
                fe_cat,
                True,
            ),
        ),
        (
            "5. Domain FE + LR + Leak-Free SMOTE (In-Fold)",
            X_train_fe,
            build_pipeline(
                LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                fe_num,
                fe_cat,
                True,
                sampler=SMOTE(random_state=RANDOM_STATE),
            ),
        ),
        (
            "6. Raw Features + XGBoost (Default)",
            X_train_raw,
            build_pipeline(
                XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1, verbosity=0),
                raw_num,
                raw_cat,
                False,
            ),
        ),
        (
            "7. Domain FE + XGBoost + Balanced Weight",
            X_train_fe,
            build_pipeline(
                XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
                    n_jobs=1,
                    verbosity=0,
                ),
                fe_num,
                fe_cat,
                False,
            ),
        ),
    ]

    scoring = {
        "roc_auc": "roc_auc",
        "avg_precision": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
    }

    rows = []
    for label, X_mat, pipe in experiments:
        out = cross_validate(pipe, X_mat, y_train, cv=cv_outer, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "Regime": label,
                "CV_ROCAUC": float(np.mean(out["test_roc_auc"])),
                "CV_PR_AUC": float(np.mean(out["test_avg_precision"])),
                "CV_F1": float(np.mean(out["test_f1"])),
                "CV_Recall": float(np.mean(out["test_recall"])),
                "CV_Precision": float(np.mean(out["test_precision"])),
                "CV_BalancedAcc": float(np.mean(out["test_balanced_accuracy"])),
                "CV_Accuracy": float(np.mean(out["test_accuracy"])),
            }
        )
    return pd.DataFrame(rows)
