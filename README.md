# Loan Default Risk Prediction — Cost-Sensitive Decision Tree

A decision-tree classifier for credit-default risk on the UCI Statlog German
Credit dataset, tuned to catch defaulters (recall) rather than to maximise
raw accuracy — because approving a borrower who defaults usually costs far
more than declining a good one.

> **History note:** the original notebook/script in this repo were transcribed
> exactly from the author's PDF and are preserved in git history. This
> revision fixes methodology issues found on review (see *Methodology*); the
> numbers below are from re-running the fixed code end to end.

## Overview

- 1,000 credit applicants, 20 attributes, 700 good / 300 bad credit risks.
- Stratified 800 / 200 train–test split (`random_state=42`); the test set is
  used once, for final reporting.
- One-hot encoding inside a scikit-learn `Pipeline`, class-balanced
  `DecisionTreeClassifier`, hyperparameters chosen by 5-fold cross-validation
  on the training split only.

## Dataset

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
from the UCI Machine Learning Repository (`german.data`). No manual download
is needed: if `german.data` is not next to the notebook, the code downloads
it from UCI automatically. See [`data/README.md`](data/README.md). The raw
file is git-ignored and not committed.

## How to run

```bash
git clone https://github.com/Umair-Nawaz0/decision-tree-loan-default-risk-prediction.git
cd decision-tree-loan-default-risk-prediction
pip install -r requirements.txt
jupyter notebook decision_tree_loan_default_risk_prediction.ipynb
# or, without Jupyter:
python decision_tree_loan_default_risk_prediction.py
```

Rendering the tree as a PDF additionally needs the Graphviz system package
(the `dot` binary). Without it the code prints a text form of the tree
instead of failing. A full run takes well under a minute.

## Methodology (including leakage fixes)

The original version had three problems, now fixed:

1. **Test-set depth sweeps.** Every tree depth was scored on the test set,
   leaking it into model selection. Depths (unweighted and
   `class_weight="balanced"`, 4–15) are now compared with 5-fold CV on the
   training split only.
2. **Encoding before CV.** The one-hot encoder was fit once on all training
   rows before cross-validation. Encoding now lives in a `Pipeline`
   (`ColumnTransformer` + `OneHotEncoder(handle_unknown="ignore")`), refit
   inside every fold.
3. **Hand-copied hyperparameters.** The final model is now
   `GridSearchCV.best_estimator_` directly, so it always matches the search.

Also fixed: column-name typos (`Chekcing_amount` → `Checking_account_status`,
`Saving_acount` → `Savings_account`, `forigen_worker` → `Foreign_worker`,
etc.), and evaluation now includes **PR-AUC** (average precision) and a
predict-all-good baseline. The grid search keeps the original
`refit="recall"` choice: it deliberately trades precision/accuracy for
catching more defaulters. Whether that trade is worth it depends on the
relative cost of a default vs. a declined good customer — it is a business
decision, not something the metrics alone settle.

Best parameters found by CV: `max_depth=6`, `min_samples_split=2`,
`min_samples_leaf=10`, `class_weight="balanced"` (CV recall 0.746).

## Results (held-out test set: 200 applicants, 60 defaulters)

| Metric | Before (original) | After (leakage-fixed) |
| :--- | :---: | :---: |
| Accuracy | 0.640 | 0.615 |
| Precision (defaulter) | 0.436 | 0.421 |
| Recall (defaulter) | 0.683 | **0.750** |
| F1 (defaulter) | 0.532 | 0.539 |
| PR-AUC | not reported | **0.526** (prevalence baseline 0.300) |
| Confusion matrix [[TN, FP], [FN, TP]] | [[87, 53], [19, 41]] | [[78, 62], [15, 45]] |

Read honestly: the fixed pipeline catches 45 of 60 defaulters (vs. 41
before), but flags 62 good applicants as risky — only about 42% of flagged
applicants actually default. A predict-all-good baseline scores 0.700
accuracy while catching nobody, which is why accuracy is not the headline
metric here. The before/after difference also reflects CV choosing different
hyperparameters once selection no longer touches the test set; with only 200
test rows these numbers have wide uncertainty.

## Limitations

- Small, dated dataset (1,000 rows, 1990s German credit data); results do not
  transfer directly to modern lending portfolios.
- Single train/test split; CV is used for selection, but test metrics rest on
  60 positive cases.
- No probability calibration, fairness analysis, or cost model — the
  recall-first tuning assumes a missed default is much costlier than a false
  alarm, which should be quantified before any real use.
- A single decision tree is interpretable but high-variance; ensembles would
  likely score better at the cost of explainability.

## Files

- [`decision_tree_loan_default_risk_prediction.ipynb`](decision_tree_loan_default_risk_prediction.ipynb) — executed notebook.
- [`decision_tree_loan_default_risk_prediction.py`](decision_tree_loan_default_risk_prediction.py) — same code as a script.
- [`decision_tree_loan_default_risk_prediction.pdf`](decision_tree_loan_default_risk_prediction.pdf) — original rendered export (pre-fix).
- [`data/README.md`](data/README.md) — dataset source and download details.

## License

[MIT](LICENSE) © Sardar Umair Nawaz Khan

## Author

**Sardar Umair Nawaz Khan** — GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
