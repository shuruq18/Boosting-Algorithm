# Boosting Algorithms with Machine Learning

A comparative study of three popular boosting ensemble methods — AdaBoost, Gradient Boosting, and XGBoost — applied to the classic Iris flower classification dataset.

---

## Overview

This project implements and compares three boosting algorithms for multi-class classification. Boosting is an ensemble technique that builds models sequentially, where each new model focuses on correcting the errors of the previous one. All three classifiers are trained and evaluated on the same dataset split to allow direct performance comparison.
http://localhost:8888/notebooks/Desktop/other/Boosting_algorithms_ML.ipynb

---

## Algorithms Compared

| Algorithm | scikit-learn / Library | Key Parameter Used |
|---|---|---|
| **AdaBoost** | `sklearn.ensemble.AdaBoostClassifier` | `n_estimators=5`, `random_state=10` |
| **Gradient Boosting** | `sklearn.ensemble.GradientBoostingClassifier` | `n_estimators=5` |
| **XGBoost** | `xgboost.XGBClassifier` | Default parameters |

### How Boosting Works

- **AdaBoost (Adaptive Boosting)** — assigns higher weights to misclassified samples after each round, forcing subsequent weak learners to focus on harder cases
- **Gradient Boosting** — fits each new tree to the residual errors (gradients) of the previous ensemble, minimizing a loss function iteratively
- **XGBoost (Extreme Gradient Boosting)** — an optimized, regularized implementation of gradient boosting with faster performance and better handling of missing data

---

## Dataset

- **Source:** `sklearn.datasets.load_iris()` — built into scikit-learn, no download needed
- **Samples:** 150 total (120 train / 30 test with an 80/20 split)
- **Features:** 4 numeric features — sepal length, sepal width, petal length, petal width (in cm)
- **Target:** 3 flower species — Setosa, Versicolor, Virginica

---

## Project Structure

```
├── Boosting_algorithms_ML.ipynb   # Main notebook
```

---

## Requirements

```
scikit-learn
xgboost
pandas
```

Install dependencies with:

```bash
pip install scikit-learn xgboost pandas
```

---

## Usage

1. Clone the repository and navigate to the project folder.
2. Open and run the notebook:

```bash
jupyter notebook Boosting_algorithms_ML.ipynb
```

No external data files are needed — the Iris dataset loads directly from scikit-learn.

### Making Predictions

After training, the XGBoost model can predict on new samples:

```python
model.predict([[5.1, 3.5, 1.4, 0.2]])  # [sepal_length, sepal_width, petal_length, petal_width]
```

---

## Key Concepts

- **Ensemble Learning** — combines multiple weak learners to produce a stronger predictor
- **Boosting** — sequential ensemble method where each model corrects the errors of the last
- **Weak Learner** — a model only slightly better than random guessing (typically a shallow decision tree)
- **n_estimators** — controls how many sequential trees are built; more trees can improve accuracy but increase training time

---

## References

- [scikit-learn: AdaBoostClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)
- [scikit-learn: GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/)
- [UCI Iris Dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset)
