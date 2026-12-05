# Loan Default Risk Prediction Using Cost-Sensitive Decision Trees

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### The Problem It Solves
Standard credit scoring algorithms optimize for naive accuracy, creating dangerous blind spots where default-prone borrowers are mistakenly approved. A single defaulted loan costs banks far more than the profit from several performing loans. Unweighted models caught only ~11.7% of defaulters, leaving lenders vulnerable to heavy financial loss.

### How It Solves It
Applies cost-sensitive class balancing (`class_weight="balanced"`) to penalize default misclassifications and uses 5-fold `GridSearchCV` optimized specifically for **Recall** (`refit="recall"`), elevating defaulter detection from **11.67% to 68.33%**.

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Trained and evaluated on the 1,000 credit applicant profiles of the German Credit Dataset (stratified 800 / 200 train-test split).
  - Compared baseline unweighted trees against cost-weighted, hyperparameter-tuned trees.
  - Boosted defaulter recall by nearly **6x** (from 11.67% up to 68.33%), capturing the vast majority of high-risk applicants.
  - Visualized the resulting decision tree architecture to provide full credit-decision explainability for bank auditors.
- **What It Does**:
  - Scores loan applications using applicant checking balance, loan duration, credit history, and employment indicators.
  - Flags high-risk borrowers before loan disbursement, directly protecting commercial banking capital from bad debt.

---

## Performance Comparison: Baseline vs. Cost-Sensitive Tuned Tree

| Metric | Baseline Unweighted Tree | Cost-Sensitive Tuned Tree | Business Impact |
| :--- | :---: | :---: | :--- |
| **Defaulter Recall** | **11.67%** | **68.33%** | **Intercepted ~6x more defaulting loans** |
| **Defaulter Precision** | 46.67% | 43.62% | Share of flagged applicants who actually defaulted |
| **Defaulter F1** | 0.187 | 0.532 | Balance of precision and recall on the minority class |
| **Overall Accuracy** | 69.50% | 64.00% | Controlled sacrifice of naive accuracy to protect capital |
| **Defaulters Caught** | 7 / 60 | **41 / 60** | **Saved 34 additional loans from default loss** |

All figures are on the held-out test set (200 applicants, 60 defaulters) and come from the notebook outputs. The baseline is the unweighted `max_depth=4` tree; the tuned tree uses the `GridSearchCV` best parameters (`max_depth=6`, `min_samples_split=20`, `min_samples_leaf=5`, `class_weight="balanced"`). Its confusion matrix is `[[87, 53], [19, 41]]`.

```mermaid
flowchart LR
    Applicant["Loan Application Data<br/>(1,000 profiles)"] --> Cost["Inverse Frequency Weighting<br/>(class_weight='balanced')"]
    Cost --> Grid["5-Fold GridSearchCV<br/>(Tuned for Max Recall)"]
    Grid --> Result["Recall: 68.33%<br/>(~6x increase in bad loan interception)"]
```

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/decision-tree-loan-default-risk-prediction.git
cd decision-tree-loan-default-risk-prediction

# Install dependencies (rendering the tree also needs the Graphviz system package)
pip install -r requirements.txt

# Run the notebook
jupyter notebook decision_tree_loan_default_risk_prediction.ipynb
```

### Dataset

The notebook uses the [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) dataset from the UCI Machine Learning Repository (`german.data`: 1,000 applicants, 20 attributes, 700 good / 300 bad credit risks). Put `german.data` next to the notebook, or leave it out and the notebook downloads it from UCI automatically.

### Files

- [`decision_tree_loan_default_risk_prediction.ipynb`](decision_tree_loan_default_risk_prediction.ipynb): the full analysis notebook.
- [`decision_tree_loan_default_risk_prediction.pdf`](decision_tree_loan_default_risk_prediction.pdf): the rendered decision tree of the tuned model.

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
