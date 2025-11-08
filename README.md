# Credit Risk Logistic Regression Report

## Overview
This project builds a logistic regression model to predict whether a credit applicant is a good or bad credit risk using the German Credit (numeric) dataset (`dataset/german.data-numeric`). The original target coding is 1 = good, 2 = bad. For modeling, we define `y = 1` as **bad** to align with the business requirement: *misclassifying a bad applicant as good is 5× more costly than the reverse*.

## Data
- 1000 observations, 24 numeric (already encoded) predictor columns + 1 target column.
- After train/test split (70/30 stratified): 700 train, 300 test.
- Bad rate (train/test similar): shown in notebook; moderate class imbalance (~30% bad).

## Modeling Approach
1. Train/test split with stratification.
2. Logistic Regression via scikit-learn (`lbfgs`, max_iter=1000).
3. Parallel fitting with `statsmodels.Logit` for detailed inference (p‑values, confidence intervals, pseudo R²).
4. Evaluate discrimination (ROC AUC), calibration (Brier score), and threshold-dependent performance (confusion matrices & classification report).
5. Determine an optimal decision threshold under asymmetric misclassification costs (FN cost = 5 × FP cost).

## Key Results
### Discrimination & Calibration
- ROC AUC (test): **0.799** (good discrimination for a simple linear model).
- Brier score: **0.1572** (lower indicates reasonably calibrated probabilities).

### Default Threshold (0.5)
Confusion Matrix (rows=true, cols=pred):
```
[[190  20]
 [ 47  43]]
```
Classification (positive class = bad):
- Precision (bad): 0.68
- Recall (bad): 0.48
- F1 (bad): 0.56
- Accuracy: 0.78
- Weighted F1: 0.76

Interpretation: High true-negative rate, but misses many bad applicants (47 FN).

### Cost-Sensitive Threshold
Cost ratio: FN (bad→good) = 5 × FP (good→bad)
- Theoretical Bayes threshold: `t = 1 / (1 + 5) = 0.1667`.
- Empirically optimal threshold (grid search): **0.164** (practically identical). Total cost (5·FN + 1·FP): **159**.

Confusion Matrix @ 0.164:
```
[[101 109]
 [ 10  80]]
```
Classification (positive=bad):
- Precision (bad): 0.42
- Recall (bad): 0.89
- F1 (bad): 0.57
- Accuracy: 0.60
- Weighted F1: 0.61

Trade-off: Dramatically fewer false negatives (10 vs 47) at the expense of many more false positives—consistent with business cost priorities. Overall cost minimized compared with default threshold.

### Coefficient Insights (Direction & Magnitude)
Top (absolute) contributors (statsmodels): `A15, A19, A18, A20, A17, A1, A11`.
- Negative coefficients (e.g., A15, A17, A1, A11) decrease log-odds of being bad; positive coefficients (A19, A18, A20) increase it.
- Intercept (sklearn): 2.956; statsmodels constant ~3.288 (minor differences due to optimization & regularization absence in statsmodels).
- Several features lack statistical significance (high p‑values), suggesting potential for feature selection or regularization tuning.

### Statsmodels Global Fit
- Log-Likelihood: -330.27 vs null -427.61
- Pseudo R²: 0.228
- LLR p‑value: 1.12e-28 (model highly significant overall)

## Threshold Selection Rationale
Given asymmetric costs, the optimal threshold shifts lower (≈0.165) to capture most bad applicants. This boosts recall for the bad class from 0.48 → 0.89 while accepting more false positives. Expected total misclassification cost (using assigned weights) is minimized at this threshold—identical cost at theoretical and empirical values validates the theoretical derivation.

## Reproduction Steps
1. Install dependencies (if needed):
```bash
pip install pandas numpy scikit-learn statsmodels matplotlib seaborn
```
2. Open and run `credit_logistic_regression.ipynb` sequentially.
3. Review cells for: coefficients, statsmodels summary, evaluation metrics, cost-sensitive threshold selection, ROC curve.

## Limitations & Next Steps
- No hyperparameter tuning (regularization strength C) performed; could improve generalization and shrink uninformative coefficients.
- No probability calibration step (e.g., isotonic / Platt scaling) beyond Brier inspection.
- Features treated as given; exploring domain groupings or interactions might lift AUC.
- Could apply cross-validation with cost-weighted scoring to confirm threshold robustness.
- Consider alternative models (tree ensembles, gradient boosting) for potentially higher AUC, then apply cost-sensitive thresholding similarly.

## Summary
A baseline logistic regression achieves ROC AUC ~0.80. Adjusting the classification threshold to ~0.164—derived from the 5:1 cost ratio—substantially reduces costly false negatives at expected sacrifice in precision and accuracy, aligning model decisions with business risk preferences. The model offers interpretable coefficients, a statistically significant overall fit, and a clear, defensible decision policy.
