"""Data loading, quality validation, leak-free domain feature engineering, and preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    DATA_CANDIDATES,
    DROP_CONSTANT_AND_ID_COLS,
    NOMINAL_COLS,
    TARGET_COL,
)


def resolve_dataset_path(explicit_path: str | Path | None = None) -> Path:
    """Locate the Excel dataset across local VS Code and Google Colab paths."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Explicit dataset path not found: {p}")
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate IBM_HR_Employee_Attrition.xlsx in expected paths: "
        + ", ".join(str(c) for c in DATA_CANDIDATES)
    )


def load_raw_dataset(explicit_path: str | Path | None = None) -> Tuple[pd.DataFrame, dict]:
    """Load the Excel dataset and compute dataset audit metadata."""
    data_path = resolve_dataset_path(explicit_path)
    xl = pd.ExcelFile(data_path)
    sheet = "EmployeeData" if "EmployeeData" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(data_path, sheet_name=sheet)

    audit = {
        "path": str(data_path),
        "sheet": sheet,
        "raw_rows": int(df.shape[0]),
        "raw_cols": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "constant_cols": [c for c in df.columns if df[c].nunique(dropna=False) <= 1],
        "attrition_counts": df[TARGET_COL].value_counts().to_dict(),
    }
    return df, audit


def prepare_base_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Drop constant/ID columns and encode binary target Attrition (Yes=1, No=0)."""
    clean_df = df.copy()
    cols_to_drop = [c for c in DROP_CONSTANT_AND_ID_COLS if c in clean_df.columns]
    clean_df.drop(columns=cols_to_drop, inplace=True)

    y = clean_df[TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)
    X = clean_df.drop(columns=[TARGET_COL])
    return X, y


def engineer_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Create strictly row-wise domain features (zero cross-row statistics / zero leakage).

    Every feature is computed from single-employee attributes so train/test and
    cross-validation folds remain 100% isolated.
    """
    feat = X.copy()

    # 1. Compensation & career-progression ratios
    feat["IncomePerYearExp"] = feat["MonthlyIncome"] / (feat["TotalWorkingYears"] + 1.0)
    feat["IncomePerJobLevel"] = feat["MonthlyIncome"] / np.maximum(feat["JobLevel"], 1.0)
    feat["AgeMinusWorkingYears"] = feat["Age"] - feat["TotalWorkingYears"]
    feat["RateToMonthlyRatio"] = (feat["DailyRate"] * 22.0) / np.maximum(feat["MonthlyIncome"], 1.0)
    feat["LogMonthlyIncome"] = np.log1p(feat["MonthlyIncome"])

    # 2. Tenure, mobility & promotion stagnation
    feat["TenureRatio"] = feat["YearsAtCompany"] / (feat["TotalWorkingYears"] + 1.0)
    feat["RoleTenureRatio"] = feat["YearsInCurrentRole"] / (feat["YearsAtCompany"] + 1.0)
    feat["PromotionStagnationRatio"] = feat["YearsSinceLastPromotion"] / (feat["YearsAtCompany"] + 1.0)
    feat["ManagerStabilityRatio"] = feat["YearsWithCurrManager"] / (feat["YearsAtCompany"] + 1.0)
    feat["AvgTenurePerCompany"] = feat["TotalWorkingYears"] / (feat["NumCompaniesWorked"] + 1.0)
    feat["YearsWithoutPromotionInRole"] = feat["YearsInCurrentRole"] - feat["YearsSinceLastPromotion"]

    # 3. Satisfaction & engagement composites (retaining original individual scales)
    sat_cols = [
        "EnvironmentSatisfaction",
        "JobSatisfaction",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
    ]
    feat["SatisfactionMean"] = feat[sat_cols].mean(axis=1)
    feat["SatisfactionStd"] = feat[sat_cols].std(axis=1, ddof=0)
    feat["EngagementScore"] = feat["SatisfactionMean"] * feat["JobInvolvement"]
    feat["LowSatisfactionCount"] = (feat[sat_cols] <= 2).sum(axis=1)

    # 4. Workload, travel, commute & financial commitment interactions
    overtime_flag = (feat["OverTime"] == "Yes").astype(int)
    single_flag = (feat["MaritalStatus"] == "Single").astype(int)
    travel_map = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
    feat["TravelOrdinal"] = feat["BusinessTravel"].map(travel_map).fillna(1).astype(int)

    feat["OverTime_x_Distance"] = overtime_flag * feat["DistanceFromHome"]
    feat["OverTime_x_LowWLB"] = overtime_flag * (5 - feat["WorkLifeBalance"])
    feat["Single_x_OverTime"] = single_flag * overtime_flag
    feat["Travel_x_OverTime"] = feat["TravelOrdinal"] * overtime_flag
    feat["NoStock_x_LowIncome"] = (feat["StockOptionLevel"] == 0).astype(float) / (
        feat["MonthlyIncome"] / 1000.0
    )

    return feat


def get_feature_groups(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return ordered numeric and categorical feature column names."""
    cat_cols = [c for c in NOMINAL_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return num_cols, cat_cols


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for safe CV / pipeline execution."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(steps=num_steps)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
