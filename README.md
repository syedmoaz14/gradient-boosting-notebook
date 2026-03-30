# ⚡ Gradient Boosting — XGBoost & LightGBM

Part of my AI Engineer learning journey — one algorithm, one notebook, one GitHub push.

## What This Covers

- How Gradient Boosting works — sequential trees, residuals, learning rate
- XGBoost — training, feature importance, early stopping
- LightGBM — training, comparison with XGBoost
- Hyperparameter tuning with GridSearchCV
- Full model comparison: XGBoost vs LightGBM vs Random Forest vs Logistic Regression
- Final challenge: best heart disease classifier with feature engineering

## Dataset

**Heart Disease (UCI Cleveland)** — 303 patients, 13 medical features, binary classification (disease / no disease)

## Results

| Model | CV F1 |
|-------|-------|
| Logistic Regression | ~0.76 |
| SVM (RBF) | ~0.77 |
| Random Forest | ~0.78 |
| XGBoost (tuned) | ~0.80 |
| LightGBM (tuned) | ~0.81 |

**Key finding:** Max heart rate (thalach), number of blocked vessels (ca), and chest pain type (cp) are the strongest predictors of heart disease — functional stress indicators matter more than static measures like cholesterol.

## Key Concepts Learned

- Gradient Boosting builds trees sequentially — each tree fixes the errors of the previous
- Lower learning rate + more trees = better generalization (but slower training)
- Early stopping automatically finds the optimal number of trees
- XGBoost is preferred for small datasets; LightGBM shines on large datasets (100k+ rows)
- In medical diagnosis, **recall** matters more than F1 — missing a disease case is more dangerous than a false alarm
- Use a lower threshold (e.g. 0.3) instead of 0.5 for medical classifiers to maximize recall

## Stack

Python · XGBoost · LightGBM · scikit-learn · pandas · numpy · matplotlib · seaborn
