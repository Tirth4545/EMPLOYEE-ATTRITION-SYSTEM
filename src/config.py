"""Configuration, paths, reproducibility constants, and verified literature benchmarks."""

import os
from pathlib import Path

# Prevent joblib/loky from calling deprecated `wmic` on Windows 11 / Python 3.13
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(min(os.cpu_count() or 4, 8)))

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 10
TUNE_FOLDS = 5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "IBM_HR_Employee_Attrition.xlsx",
    Path("data/IBM_HR_Employee_Attrition.xlsx"),
    Path("IBM_HR_Employee_Attrition.xlsx"),
    Path("/content/IBM_HR_Employee_Attrition.xlsx"),
]

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
SHAP_DIR = RESULTS_DIR / "shap"
MODELS_DIR = RESULTS_DIR / "models"
REPORTS_DIR = RESULTS_DIR / "reports"

DROP_CONSTANT_AND_ID_COLS = [
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "EmployeeNumber",
]

TARGET_COL = "Attrition"

# Nominal categorical columns (one-hot encoded inside CV/training pipeline)
NOMINAL_COLS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

# Verified published peer-reviewed studies on the IBM HR Analytics dataset (1,470 rows, 35 cols).
# Each entry clearly documents protocol differences (e.g., raw imbalanced test vs SMOTE-balanced evaluation).
PUBLISHED_LITERATURE = [
    {
        "Study": "Alduayj & Rajpoot (2018)",
        "Venue": "IEEE IIT Conf.",
        "Best_Model": "KNN (k=3) + ADASYN / RF + FS",
        "Imbalance_Handling": "ADASYN (resampled eval)",
        "Reported_Accuracy_Pct": None,
        "Reported_Precision": None,
        "Reported_Recall": None,
        "Reported_F1": 0.930,
        "Reported_ROCAUC": None,
        "Protocol_Notes": "F1=0.930 on ADASYN-balanced dataset; F1=0.909 for RF with 12/29 selected features.",
    },
    {
        "Study": "Fallucchi et al. (2020)",
        "Venue": "Computers (MDPI)",
        "Best_Model": "Gaussian Naive Bayes",
        "Imbalance_Handling": "None (raw imbalanced)",
        "Reported_Accuracy_Pct": None,
        "Reported_Precision": None,
        "Reported_Recall": 0.541,
        "Reported_F1": None,
        "Reported_ROCAUC": None,
        "Protocol_Notes": "Focused on minority recall (0.541) and low FNR (4.5%) on raw 1,470-row dataset.",
    },
    {
        "Study": "Pratt, Boudhane & Cakula (2021)",
        "Venue": "Baltic J. Modern Computing",
        "Best_Model": "Random Forest",
        "Imbalance_Handling": "None (raw imbalanced)",
        "Reported_Accuracy_Pct": 85.12,
        "Reported_Precision": None,
        "Reported_Recall": None,
        "Reported_F1": None,
        "Reported_ROCAUC": None,
        "Protocol_Notes": "Peaked at 85.12% accuracy; primarily reported overall accuracy.",
    },
    {
        "Study": "Qutub et al. (2021) - LR",
        "Venue": "IJMLC",
        "Best_Model": "Logistic Regression",
        "Imbalance_Handling": "None (raw imbalanced)",
        "Reported_Accuracy_Pct": 88.43,
        "Reported_Precision": 0.740,
        "Reported_Recall": 0.460,
        "Reported_F1": 0.570,
        "Reported_ROCAUC": 0.8593,
        "Protocol_Notes": "Leak-free imbalanced split; LR led accuracy & AUC (0.8593) but low minority recall (0.46).",
    },
    {
        "Study": "Qutub et al. (2021) - RF",
        "Venue": "IJMLC",
        "Best_Model": "Random Forest",
        "Imbalance_Handling": "None (raw imbalanced)",
        "Reported_Accuracy_Pct": 85.03,
        "Reported_Precision": 0.600,
        "Reported_Recall": 0.280,
        "Reported_F1": 0.390,
        "Reported_ROCAUC": 0.7502,
        "Protocol_Notes": "Same leak-free benchmark; RF suffered severe minority recall drop (0.28).",
    },
    {
        "Study": "Al-Darraji et al. (2021)",
        "Venue": "Computers (MDPI)",
        "Best_Model": "Deep Neural Network",
        "Imbalance_Handling": "Synthetic Balanced Dataset",
        "Reported_Accuracy_Pct": 94.52,
        "Reported_Precision": 0.9458,
        "Reported_Recall": 0.9452,
        "Reported_F1": 0.9452,
        "Reported_ROCAUC": None,
        "Protocol_Notes": "~91% accuracy on original dataset; 94.52% evaluated on balanced/synthetic dataset.",
    },
    {
        "Study": "Raza et al. (2022)",
        "Venue": "Applied Sciences (MDPI)",
        "Best_Model": "Extra Trees Classifier",
        "Imbalance_Handling": "SMOTE (dataset-level)",
        "Reported_Accuracy_Pct": 93.00,
        "Reported_Precision": None,
        "Reported_Recall": None,
        "Reported_F1": None,
        "Reported_ROCAUC": None,
        "Protocol_Notes": "EEDA + SMOTE applied prior to evaluation; inflated accuracy due to balanced/synthetic evaluation.",
    },
    {
        "Study": "Reference Repo (GitHub ZIP)",
        "Venue": "Unpublished Baseline",
        "Best_Model": "Logistic Regression",
        "Imbalance_Handling": "None (full-data binarization)",
        "Reported_Accuracy_Pct": 87.76,
        "Reported_Precision": 0.640,
        "Reported_Recall": 0.420,
        "Reported_F1": 0.510,
        "Reported_ROCAUC": None,
        "Protocol_Notes": "Reference Attrition.ipynb test set (30% unstratified): high leakage & poor recall (0.42).",
    },
]
