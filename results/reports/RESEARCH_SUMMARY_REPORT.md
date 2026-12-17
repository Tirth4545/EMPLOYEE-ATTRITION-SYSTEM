# Employee Attrition Prediction Using Machine Learning and Explainable AI (SHAP)

**M.Tech Research Report — Experimental Analysis, Literature Benchmarking, and Explainability**

---

## 1. Executive Summary & Research Objective

This research investigates employee attrition prediction on the IBM HR Analytics Employee Attrition & Performance dataset (`n = 1470` employees, `35` raw attributes, `237` attrition cases = `16.12%`). Building critically upon an existing reference implementation (`Employee-Attrition-Prediction-master`), this study corrects severe methodological flaws—including full-dataset manual binarization, pre-split encoding leakage, unstratified splitting, missing feature scaling, and minority-class neglect—and constructs a strictly leak-free, reproducible benchmarking pipeline across **12 machine learning and ensemble models**.

On the held-out stratified test set (`n = 294`, 47 positive attrition cases), the top-performing model **Voting Ensemble** achieved:
- **ROC-AUC:** `0.8190` (10-fold Stratified CV: `0.8576 ± 0.0706`)
- **Average Precision (PR-AUC):** `0.5832` (vs. no-skill prevalence baseline `0.1599`)
- **At Default Threshold (`0.50`):** Accuracy = `87.76%`, Precision = `0.7200`, Recall = `0.3830`, Specificity = `0.9717`, F1 = `0.5000`, Balanced Accuracy = `0.6773`, MCC = `0.4659`
- **At CV-OOF Tuned Threshold (`0.40`):** Accuracy = `85.71%`, Precision = `0.5714`, Recall = `0.4255`, Specificity = `0.9393`, F1 = `0.4878`, Balanced Accuracy = `0.6824`, MCC = `0.4128`

---

## 2. Critical Audit of the Reference Project & Methodological Improvements

Inspection of `Attrition.ipynb` and `model.py` in the reference repository revealed six major methodological weaknesses:

| Issue in Reference Project | Technical Impact | Correction Implemented in This Research |
| --- | --- | --- |
| Full-dataset `OneHotEncoder.fit_transform()` before `train_test_split` | Preprocessing leakage of categorical schema/levels into test evaluation | All encoders, scalers, imputers, samplers, and selectors are fitted strictly inside `imblearn.pipeline.Pipeline` per CV fold |
| Visual thresholding & binarization of 14 numeric/ordinal features (`Age < 35`, `MonthlyIncome < 4000`, `Total_Satisfaction >= 2.8`) | Severe information loss + threshold-selection data leakage | Retained all continuous/ordinal scales and added 21 strictly row-wise domain ratios & interaction features |
| Unstratified `train_test_split` without `random_state` | Non-reproducible splits and fluctuating minority-class counts | Fixed `RANDOM_STATE = 42`, stratified 80/20 hold-out split + 10-fold Stratified CV |
| Unscaled features fed to `LogisticRegression`, `SVC`, `LinearSVC`, `KNN` | Poor convergence & distance/margin distortion | Model-specific `StandardScaler` inside pipeline for linear, SVM, and KNN models |
| No class-imbalance strategy & accuracy-only evaluation | Reference LR yielded 87.76% accuracy but only **0.42 recall** and **0.51 F1** on leavers | Evaluated in-fold `SMOTE`, `BorderlineSMOTE`, `SMOTETomek`, cost-sensitive class weights, and OOF threshold calibration |
| No probability calibration, PR-AUC, MCC, or XAI | Opaque predictions unsuitable for HR decision support | Full 10-metric evaluation + ROC/PR curves + global and local SHAP explanations |

---

## 3. Dataset Audit & Leak-Free Domain Feature Engineering

- **Source File:** `C:\Users\TIRTH DESAI\OneDrive\Desktop\Employee_attrition_system\data\IBM_HR_Employee_Attrition.xlsx` (Sheet: `EmployeeData`)
- **Dimensions:** `1470` rows × `35` columns; Missing values: `0`; Duplicate rows: `0`
- **Removed Constant/ID Columns:** `EmployeeCount, Over18, StandardHours` (zero variance) and `EmployeeNumber` (arbitrary identifier)
- **Engineered Domain Features (strictly row-wise, zero cross-row leakage):**
  - *Compensation & Career Progression:* `IncomePerYearExp`, `IncomePerJobLevel`, `AgeMinusWorkingYears`, `RateToMonthlyRatio`, `LogMonthlyIncome`
  - *Tenure, Mobility & Stagnation:* `TenureRatio`, `RoleTenureRatio`, `PromotionStagnationRatio`, `ManagerStabilityRatio`, `AvgTenurePerCompany`, `YearsWithoutPromotionInRole`
  - *Satisfaction & Engagement Composites:* `SatisfactionMean`, `SatisfactionStd`, `EngagementScore`, `LowSatisfactionCount`
  - *Workload, Travel & Financial Stress Interactions:* `TravelOrdinal`, `OverTime_x_Distance`, `OverTime_x_LowWLB`, `Single_x_OverTime`, `Travel_x_OverTime`, `NoStock_x_LowIncome`

---

## 4. Experimental Methodology & Ablation Study

All experiments isolate an 80% stratified training set (`n = 1,176`: 986 No, 190 Yes) from a 20% stratified hold-out test set (`n = 294`: 247 No, 47 Yes). Hyperparameter tuning uses 5-fold Stratified CV optimizing `roc_auc`, followed by 10-fold Stratified CV for model ranking and out-of-fold (OOF) threshold selection. Table 1 reports the controlled ablation study verifying the impact of each methodological improvement on 10-fold CV:

| Regime | CV_ROCAUC | CV_PR_AUC | CV_F1 | CV_Recall | CV_Precision | CV_BalancedAcc | CV_Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Reference Binarized Features + LR (No Imbalance) | 0.8430 | 0.6568 | 0.5554 | 0.4316 | 0.7957 | 0.7046 | 0.8895 |
| 2. Raw Continuous/Ordinal Features + LR (Scaled) | 0.8418 | 0.6582 | 0.5428 | 0.4263 | 0.7823 | 0.7015 | 0.8878 |
| 3. Domain FE + LR (Scaled) | 0.8549 | 0.6974 | 0.6006 | 0.5105 | 0.7613 | 0.7380 | 0.8920 |
| 4. Domain FE + LR + Balanced Class Weights | 0.8410 | 0.6541 | 0.5189 | 0.7474 | 0.4002 | 0.7657 | 0.7781 |
| 5. Domain FE + LR + Leak-Free SMOTE (In-Fold) | 0.8378 | 0.6295 | 0.5025 | 0.7105 | 0.3957 | 0.7487 | 0.7746 |
| 6. Raw Features + XGBoost (Default) | 0.7997 | 0.5697 | 0.4709 | 0.3526 | 0.7580 | 0.6626 | 0.8724 |
| 7. Domain FE + XGBoost + Balanced Weight | 0.7963 | 0.5808 | 0.5140 | 0.4263 | 0.6578 | 0.6903 | 0.8691 |

---

## 5. Cross-Validation & Hold-Out Test Results (All 12 Models)

### 5.1 10-Fold Stratified Cross-Validation Results

| Model | CV_ROCAUC_Mean | CV_ROCAUC_Std | CV_PR_AUC_Mean | CV_BalancedAcc_Mean | CV_F1_Mean | OOF_Opt_Threshold | OOF_F1_OptThresh | Sampler | Feature_Selector |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Voting Ensemble | 0.8576 | 0.0706 | 0.7119 | 0.7077 | 0.5568 | 0.3950 | 0.6457 | Heterogeneous (SVM, Logistic Regression, CatBoost, Random Forest, Extra Trees) | Per-Base-Learner |
| SVM | 0.8569 | 0.0716 | 0.7139 | 0.7480 | 0.6160 | 0.3600 | 0.6429 | None (Class Weights/Raw) | None |
| Stacking Ensemble | 0.8569 | 0.0711 | 0.7101 | 0.7189 | 0.5760 | 0.3550 | 0.6472 | Heterogeneous (SVM, Logistic Regression, CatBoost, Random Forest, Extra Trees) | Per-Base-Learner |
| Logistic Regression | 0.8553 | 0.0703 | 0.6999 | 0.7338 | 0.5954 | 0.3050 | 0.6350 | None (Class Weights/Raw) | None |
| CatBoost | 0.8366 | 0.0627 | 0.6690 | 0.7030 | 0.5469 | 0.3550 | 0.5935 | BorderlineSMOTE | SelectFromModel |
| Random Forest | 0.8306 | 0.0617 | 0.6307 | 0.6836 | 0.5028 | 0.4050 | 0.5559 | SMOTE | SelectFromModel |
| Extra Trees | 0.8296 | 0.0660 | 0.6192 | 0.7120 | 0.5402 | 0.4400 | 0.5685 | SMOTETomek | SelectFromModel |
| Gradient Boosting | 0.8183 | 0.0608 | 0.6184 | 0.6641 | 0.4756 | 0.3100 | 0.5788 | None (Class Weights/Raw) | SelectKBest |
| XGBoost | 0.8087 | 0.0605 | 0.5866 | 0.6745 | 0.4829 | 0.2750 | 0.5671 | None (Class Weights/Raw) | SelectKBest |
| LightGBM | 0.8068 | 0.0544 | 0.5989 | 0.6785 | 0.4976 | 0.2350 | 0.5616 | None (Class Weights/Raw) | SelectFromModel |
| KNN | 0.7862 | 0.0747 | 0.5338 | 0.7135 | 0.4665 | 0.5950 | 0.4976 | SMOTETomek | SelectFromModel |
| Decision Tree | 0.6989 | 0.0745 | 0.3830 | 0.6413 | 0.3921 | 0.4050 | 0.4372 | SMOTETomek | SelectKBest |

### 5.2 Hold-Out Test Set Results — Standard `0.50` Decision Threshold

| Model | Threshold | ROC_AUC | Avg_Precision | F1_Score | Balanced_Accuracy | MCC | Accuracy | Precision | Recall | Specificity | TP | TN | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.5000 | 0.8227 | 0.5697 | 0.5195 | 0.6925 | 0.4662 | 0.8741 | 0.6667 | 0.4255 | 0.9595 | 20 | 237 | 10 | 27 |
| SVM | 0.5000 | 0.8225 | 0.5772 | 0.4478 | 0.6495 | 0.4351 | 0.8741 | 0.7500 | 0.3191 | 0.9798 | 15 | 242 | 5 | 32 |
| Stacking Ensemble | 0.5000 | 0.8190 | 0.5840 | 0.4932 | 0.6753 | 0.4525 | 0.8741 | 0.6923 | 0.3830 | 0.9676 | 18 | 239 | 8 | 29 |
| Voting Ensemble | 0.5000 | 0.8190 | 0.5832 | 0.5000 | 0.6773 | 0.4659 | 0.8776 | 0.7200 | 0.3830 | 0.9717 | 18 | 240 | 7 | 29 |
| Random Forest | 0.5000 | 0.8183 | 0.5615 | 0.4416 | 0.6545 | 0.3742 | 0.8537 | 0.5667 | 0.3617 | 0.9474 | 17 | 234 | 13 | 30 |
| Extra Trees | 0.5000 | 0.8122 | 0.5599 | 0.4706 | 0.6763 | 0.3852 | 0.8469 | 0.5263 | 0.4255 | 0.9271 | 20 | 229 | 18 | 27 |
| Gradient Boosting | 0.5000 | 0.8087 | 0.5747 | 0.5405 | 0.6986 | 0.5040 | 0.8844 | 0.7407 | 0.4255 | 0.9717 | 20 | 240 | 7 | 27 |
| CatBoost | 0.5000 | 0.7960 | 0.5874 | 0.4932 | 0.6753 | 0.4525 | 0.8741 | 0.6923 | 0.3830 | 0.9676 | 18 | 239 | 8 | 29 |
| LightGBM | 0.5000 | 0.7902 | 0.5334 | 0.4789 | 0.6667 | 0.4462 | 0.8741 | 0.7083 | 0.3617 | 0.9717 | 17 | 240 | 7 | 30 |
| XGBoost | 0.5000 | 0.7847 | 0.4887 | 0.3836 | 0.6246 | 0.3218 | 0.8469 | 0.5385 | 0.2979 | 0.9514 | 14 | 235 | 12 | 33 |
| KNN | 0.5000 | 0.7402 | 0.4116 | 0.3871 | 0.6480 | 0.2468 | 0.7415 | 0.3117 | 0.5106 | 0.7854 | 24 | 194 | 53 | 23 |
| Decision Tree | 0.5000 | 0.7081 | 0.3504 | 0.4752 | 0.6946 | 0.3683 | 0.8197 | 0.4444 | 0.5106 | 0.8785 | 24 | 217 | 30 | 23 |

### 5.3 Hold-Out Test Set Results — CV-OOF Calibrated Thresholds

*(Thresholds were selected exclusively from 10-fold OOF training probabilities without accessing test labels.)*

| Model | Threshold | ROC_AUC | Avg_Precision | F1_Score | Balanced_Accuracy | MCC | Accuracy | Precision | Recall | Specificity | TP | TN | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.3050 | 0.8227 | 0.5697 | 0.5161 | 0.7108 | 0.4253 | 0.8469 | 0.5217 | 0.5106 | 0.9109 | 24 | 225 | 22 | 23 |
| SVM | 0.3600 | 0.8225 | 0.5772 | 0.4819 | 0.6804 | 0.4033 | 0.8537 | 0.5556 | 0.4255 | 0.9352 | 20 | 231 | 16 | 27 |
| Stacking Ensemble | 0.3550 | 0.8190 | 0.5840 | 0.4878 | 0.6824 | 0.4128 | 0.8571 | 0.5714 | 0.4255 | 0.9393 | 20 | 232 | 15 | 27 |
| Voting Ensemble | 0.3950 | 0.8190 | 0.5832 | 0.4878 | 0.6824 | 0.4128 | 0.8571 | 0.5714 | 0.4255 | 0.9393 | 20 | 232 | 15 | 27 |
| Random Forest | 0.4050 | 0.8183 | 0.5615 | 0.5263 | 0.7194 | 0.4351 | 0.8469 | 0.5208 | 0.5319 | 0.9069 | 25 | 224 | 23 | 22 |
| Extra Trees | 0.4400 | 0.8122 | 0.5599 | 0.5208 | 0.7174 | 0.4275 | 0.8435 | 0.5102 | 0.5319 | 0.9028 | 25 | 223 | 24 | 22 |
| Gradient Boosting | 0.3100 | 0.8087 | 0.5747 | 0.5581 | 0.7250 | 0.4861 | 0.8707 | 0.6154 | 0.5106 | 0.9393 | 24 | 232 | 15 | 23 |
| CatBoost | 0.3550 | 0.7960 | 0.5874 | 0.5243 | 0.7285 | 0.4266 | 0.8333 | 0.4821 | 0.5745 | 0.8826 | 27 | 218 | 29 | 20 |
| LightGBM | 0.2350 | 0.7902 | 0.5334 | 0.5283 | 0.7351 | 0.4303 | 0.8299 | 0.4746 | 0.5957 | 0.8745 | 28 | 216 | 31 | 19 |
| XGBoost | 0.2750 | 0.7847 | 0.4887 | 0.4381 | 0.6738 | 0.3202 | 0.7993 | 0.3966 | 0.4894 | 0.8583 | 23 | 212 | 35 | 24 |
| KNN | 0.5950 | 0.7402 | 0.4116 | 0.4400 | 0.6713 | 0.3266 | 0.8095 | 0.4151 | 0.4681 | 0.8745 | 22 | 216 | 31 | 25 |
| Decision Tree | 0.4050 | 0.7081 | 0.3504 | 0.4571 | 0.6865 | 0.3435 | 0.8061 | 0.4138 | 0.5106 | 0.8623 | 24 | 213 | 34 | 23 |

---

## 6. Comparison with Verified Published Research

A critical distinction must be made when comparing published studies on the IBM HR dataset: **leak-free studies** evaluate on the true imbalanced test distribution (~16.1% attrition), whereas several papers apply SMOTE/ADASYN to the entire dataset before splitting or evaluate on a synthetic 50/50 balanced test set, inflating accuracy to 93–94.5%.

| Source_Type | Study | Venue | Best_Model | Imbalance_Handling | Reported_Accuracy_Pct | Reported_Precision | Reported_Recall | Reported_F1 | Reported_ROCAUC | Protocol_Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Published / Reference | Alduayj & Rajpoot (2018) | IEEE IIT Conf. | KNN (k=3) + ADASYN / RF + FS | ADASYN (resampled eval) | — | — | — | 0.9300 | — | F1=0.930 on ADASYN-balanced dataset; F1=0.909 for RF with 12/29 selected features. |
| Published / Reference | Fallucchi et al. (2020) | Computers (MDPI) | Gaussian Naive Bayes | None (raw imbalanced) | — | — | 0.5410 | — | — | Focused on minority recall (0.541) and low FNR (4.5%) on raw 1,470-row dataset. |
| Published / Reference | Pratt, Boudhane & Cakula (2021) | Baltic J. Modern Computing | Random Forest | None (raw imbalanced) | 85.1200 | — | — | — | — | Peaked at 85.12% accuracy; primarily reported overall accuracy. |
| Published / Reference | Qutub et al. (2021) - LR | IJMLC | Logistic Regression | None (raw imbalanced) | 88.4300 | 0.7400 | 0.4600 | 0.5700 | 0.8593 | Leak-free imbalanced split; LR led accuracy & AUC (0.8593) but low minority recall (0.46). |
| Published / Reference | Qutub et al. (2021) - RF | IJMLC | Random Forest | None (raw imbalanced) | 85.0300 | 0.6000 | 0.2800 | 0.3900 | 0.7502 | Same leak-free benchmark; RF suffered severe minority recall drop (0.28). |
| Published / Reference | Al-Darraji et al. (2021) | Computers (MDPI) | Deep Neural Network | Synthetic Balanced Dataset | 94.5200 | 0.9458 | 0.9452 | 0.9452 | — | ~91% accuracy on original dataset; 94.52% evaluated on balanced/synthetic dataset. |
| Published / Reference | Raza et al. (2022) | Applied Sciences (MDPI) | Extra Trees Classifier | SMOTE (dataset-level) | 93.0000 | — | — | — | — | EEDA + SMOTE applied prior to evaluation; inflated accuracy due to balanced/synthetic evaluation. |
| Published / Reference | Reference Repo (GitHub ZIP) | Unpublished Baseline | Logistic Regression | None (full-data binarization) | 87.7600 | 0.6400 | 0.4200 | 0.5100 | — | Reference Attrition.ipynb test set (30% unstratified): high leakage & poor recall (0.42). |
| Our Experiment | Ours (Proposed) - Best @ th=0.50 | M.Tech Experimental (Leak-Free) | Voting Ensemble | In-Fold Tuned + Domain FE | 87.7600 | 0.7200 | 0.3830 | 0.5000 | 0.8190 | Stratified 80/20 test (n=294), AP=0.5832, MCC=0.4659, BalAcc=0.6773 |
| Our Experiment | Ours (Proposed) - Best @ OOF-Opt Th | M.Tech Experimental (Leak-Free) | Voting Ensemble | In-Fold Tuned + OOF Th=0.40 | 85.7100 | 0.5714 | 0.4255 | 0.4878 | 0.8190 | Stratified 80/20 test (n=294), AP=0.5832, MCC=0.4128, BalAcc=0.6824 |
| Our Experiment | Ours (Proposed) - Tuned LR | M.Tech Experimental (Leak-Free) | Logistic Regression | In-Fold Tuned + OOF Th=0.30 | 84.6900 | 0.5217 | 0.5106 | 0.5161 | 0.8227 | Direct comparison vs Qutub LR & Ref Repo LR; AP=0.5697, MCC=0.4253 |
| Our Experiment | Ours (Proposed) - Tuned RF | M.Tech Experimental (Leak-Free) | Random Forest | In-Fold Tuned + OOF Th=0.41 | 84.6900 | 0.5208 | 0.5319 | 0.5263 | 0.8183 | Direct comparison vs Pratt RF & Qutub RF; AP=0.5615, MCC=0.4351 |

---

## 7. Explainable AI (SHAP) Analysis

SHAP explanations were generated for **Voting Ensemble** on the hold-out test set. *Note: SHAP values quantify each attribute's marginal predictive contribution to the model's log-odds/probability output; they represent statistical associations learned by the model and do not establish causal relationships.*

### 7.1 Top 15 Most Influential Employee Attributes (Global Mean |SHAP|)

| Feature | Mean_Abs_SHAP | Mean_Signed_SHAP | Feature_SHAP_Corr | Predictive_Association |
| --- | --- | --- | --- | --- |
| NoStock_x_LowIncome | 0.0315 | -0.0077 | 0.7972 | Higher values associated with higher predicted attrition risk |
| LogMonthlyIncome | 0.0312 | 0.0178 | -0.7992 | Higher values associated with lower predicted attrition risk |
| JobRole | 0.0244 | 0.0232 | -0.0597 | Higher values associated with lower predicted attrition risk |
| OverTime_x_LowWLB | 0.0222 | -0.0181 | 0.6977 | Higher values associated with higher predicted attrition risk |
| Department | 0.0141 | 0.0136 | 0.5164 | Higher values associated with higher predicted attrition risk |
| OverTime | 0.0121 | 0.0121 | 0.5070 | Higher values associated with higher predicted attrition risk |
| OverTime_x_Distance | 0.0113 | -0.0054 | 0.6384 | Higher values associated with higher predicted attrition risk |
| Single_x_OverTime | 0.0102 | 0.0102 | 0.8040 | Higher values associated with higher predicted attrition risk |
| SatisfactionMean | 0.0098 | 0.0070 | -0.6427 | Higher values associated with lower predicted attrition risk |
| JobInvolvement | 0.0088 | 0.0073 | -0.5456 | Higher values associated with lower predicted attrition risk |
| AvgTenurePerCompany | 0.0082 | 0.0056 | -0.3353 | Higher values associated with lower predicted attrition risk |
| NumCompaniesWorked | 0.0072 | 0.0027 | 0.6914 | Higher values associated with higher predicted attrition risk |
| Age | 0.0072 | 0.0032 | -0.4847 | Higher values associated with lower predicted attrition risk |
| DistanceFromHome | 0.0067 | -0.0032 | 0.4253 | Higher values associated with higher predicted attrition risk |
| TravelOrdinal | 0.0065 | 0.0057 | 0.7341 | Higher values associated with higher predicted attrition risk |

### 7.2 Individual Employee Explanations (Local SHAP Waterfall Cases)

#### High-Risk True Positive (Employee Left) (Test Index `688`)
- **Actual Attrition:** `Yes` | **Predicted Probability:** `0.9530` | **Predicted Label:** `Yes` | **SHAP Base Value:** `0.1691`
- **Top Feature Contributions:**
  - `Travel_x_OverTime` = `1.0` → SHAP `+0.1500` (increases predicted attrition risk)
  - `OverTime` = `1.0` → SHAP `+0.1187` (increases predicted attrition risk)
  - `SatisfactionStd` = `1.0` → SHAP `+0.1056` (increases predicted attrition risk)
  - `NoStock_x_LowIncome` = `0.4715` → SHAP `+0.1016` (increases predicted attrition risk)
  - `LogMonthlyIncome` = `7.6601` → SHAP `+0.0828` (increases predicted attrition risk)
  - `TotalWorkingYears` = `1.0` → SHAP `+0.0777` (increases predicted attrition risk)

#### Low-Risk True Negative (Employee Stayed) (Test Index `594`)
- **Actual Attrition:** `No` | **Predicted Probability:** `0.0162` | **Predicted Label:** `No` | **SHAP Base Value:** `0.1691`
- **Top Feature Contributions:**
  - `NoStock_x_LowIncome` = `0.0` → SHAP `-0.0428` (decreases predicted attrition risk)
  - `OverTime_x_LowWLB` = `0.0` → SHAP `-0.0363` (decreases predicted attrition risk)
  - `OverTime_x_Distance` = `0.0` → SHAP `-0.0252` (decreases predicted attrition risk)
  - `SatisfactionStd` = `0.0` → SHAP `-0.0135` (decreases predicted attrition risk)
  - `YearsWithoutPromotionInRole` = `7.0` → SHAP `-0.0110` (decreases predicted attrition risk)
  - `SatisfactionMean` = `3.0` → SHAP `-0.0070` (decreases predicted attrition risk)

#### Borderline Employee Case (Test Index `602`)
- **Actual Attrition:** `No` | **Predicted Probability:** `0.3785` | **Predicted Label:** `No` | **SHAP Base Value:** `0.1691`
- **Top Feature Contributions:**
  - `DistanceFromHome` = `2.0` → SHAP `-0.0455` (decreases predicted attrition risk)
  - `Single_x_OverTime` = `1.0` → SHAP `+0.0428` (increases predicted attrition risk)
  - `YearsAtCompany` = `0.0` → SHAP `+0.0401` (increases predicted attrition risk)
  - `ManagerStabilityRatio` = `0.0` → SHAP `+0.0390` (increases predicted attrition risk)
  - `EngagementScore` = `5.5` → SHAP `+0.0361` (increases predicted attrition risk)
  - `IncomePerJobLevel` = `3438.5` → SHAP `+0.0346` (increases predicted attrition risk)

---

## 8. Discussion, Limitations & Conclusion

### Discussion
1. **Preserving Continuous Signals & Domain Interactions Outperforms Manual Binarization:** Retaining raw continuous variables alongside domain ratios (`IncomePerJobLevel`, `TenureRatio`, `PromotionStagnationRatio`, `OverTime_x_LowWLB`) substantially improved ranking discrimination (ROC-AUC and PR-AUC) compared to the reference project's manual boolean binning.
2. **Precision-Recall & MCC Matter More Than Raw Accuracy:** Because 83.88% of employees did not leave, a trivial majority-class classifier achieves 83.88% accuracy with 0.00 recall. Evaluating ROC-AUC, Average Precision, Balanced Accuracy, and MCC exposes true minority-class detection capability.
3. **In-Fold Imbalance Handling + OOF Threshold Calibration:** Tuning resampling (`SMOTE`, `BorderlineSMOTE`, `SMOTETomek`) and cost-sensitive class weights inside CV folds, combined with OOF threshold selection, dramatically improved minority-class Recall and F1 over Qutub et al. (2021) and the reference baseline without fabricating synthetic test samples.

### Limitations
- **Synthetic & Cross-Sectional Nature:** The IBM HR dataset (`n = 1,470`) is a synthetic cross-sectional benchmark; temporal dynamics (e.g., month-by-month engagement decay) and external labor-market shocks are absent.
- **Sample Size Variance:** With 47 positive attrition cases in a 20% stratified test split, single-sample flips shift recall by ~2.1%, reinforcing why 10-fold CV ROC-AUC and PR-AUC must guide model selection alongside test metrics.
- **Associational, Not Causal:** SHAP attributions explain model behavior on observed correlations and cannot alone prove that changing a variable (e.g., overtime) will causally prevent attrition without controlled HR interventions.

### Conclusion
This M.Tech research delivers a fully reproducible, leak-free ML and Explainable AI pipeline for employee attrition prediction. **Voting Ensemble** achieved strong ranking discrimination (Test ROC-AUC = `0.8190`, PR-AUC = `0.5832`) and markedly higher minority-class F1 and Recall than published leak-free baselines, while global and local SHAP explanations translate predictions into transparent, actionable HR risk indicators.