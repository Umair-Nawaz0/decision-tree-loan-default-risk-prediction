# Loan default risk prediction — leakage-fixed revision.
# The original exact-PDF transcription is preserved in git history.
# Generated from the same cells as the .ipynb; keep the two in sync.

# %% [markdown]
# # Loan Default Risk Prediction — Decision Tree (leakage-fixed)
#
# Cost-sensitive decision tree on the UCI Statlog German Credit data. The
# original version of this notebook was transcribed exactly from the author's
# PDF and is preserved in git history; this revision fixes methodology issues
# found on review:
#
# - **Depth sweeps no longer score on the test set.** Depths (unweighted and
#   `class_weight="balanced"`) are compared with 5-fold cross-validation on the
#   training split only. The test set is touched once, for final reporting.
# - **Encoding lives inside a `Pipeline`** (`ColumnTransformer` +
#   `OneHotEncoder`), so it is refit inside every CV fold instead of once on
#   all training rows before CV.
# - **Column-name typos fixed** (`Chekcing_amount` → `Checking_account_status`,
#   `Saving_acount` → `Savings_account`, `forigen_worker` → `Foreign_worker`, …).
# - **PR-AUC (average precision) added**, plus a predict-all-good baseline, so
#   the recall/precision trade-off is judged honestly.
# - The tuned model is `GridSearchCV.best_estimator_` (no hand-copied
#   parameters), and Graphviz rendering is guarded if the `dot` binary is absent.

# %% [markdown]
# # Importing libraries

# %%
import os
import shutil

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_graphviz, export_text

# %% [markdown]
# # Loading data

# %%
# German Credit (Statlog) dataset from the UCI ML Repository.
# Place `german.data` next to this notebook, or it is downloaded from UCI.
DATA_PATH = "german.data"
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
df = pd.read_csv(DATA_PATH if os.path.exists(DATA_PATH) else DATA_URL, sep=" ", header=None)
print(df.shape)

# %% [markdown]
# # Preprocessing

# %%
# Meaningful column names from the dataset documentation (typos fixed).
df.columns = ["Checking_account_status", "Duration_months", "Credit_history",
              "Purpose", "Credit_amount", "Savings_account", "Employment_since",
              "Installment_rate", "Personal_status_and_sex", "Guarantors",
              "Residence_since", "Property", "Age", "Other_installment_plans",
              "Housing", "Existing_credits", "Job", "People_liable",
              "Telephone", "Foreign_worker", "target"]
df["target"].value_counts()  # 1 = good credit, 2 = bad credit (default risk)

# %%
# Map target to 0 = good / 1 = bad, and the two binary columns to 0/1.
df["target"] = df["target"].map({1: 0, 2: 1})
df["Foreign_worker"] = df["Foreign_worker"].map({"A201": 1, "A202": 0})
df["Telephone"] = df["Telephone"].map({"A191": 0, "A192": 1})
print("Missing values per column (total):", int(df.isnull().sum().sum()))

# %% [markdown]
# # Separating input and output, then splitting

# %%
X = df.drop("target", axis=1)
y = df["target"]
# Stratified split; the test set is held out until final evaluation.
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Train:", x_train.shape, " Test:", x_test.shape)

# %% [markdown]
# # Encoding inside a pipeline
#
# One-hot encoding is part of the pipeline, so during cross-validation the
# encoder is fit only on each fold's training rows — no information from
# validation/test rows leaks into training.

# %%
categorical_columns = ["Job", "Housing", "Other_installment_plans", "Property",
                       "Guarantors", "Personal_status_and_sex", "Employment_since",
                       "Savings_account", "Purpose", "Credit_history",
                       "Checking_account_status"]
preprocessor = ColumnTransformer(
    [("cat", OneHotEncoder(drop="first", handle_unknown="ignore"),
      categorical_columns)],
    remainder="passthrough")

def make_tree(**kwargs):
    return Pipeline([("preprocessor", preprocessor),
                     ("tree", DecisionTreeClassifier(random_state=42, **kwargs))])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"accuracy": "accuracy", "precision": "precision",
           "recall": "recall", "f1": "f1", "pr_auc": "average_precision"}

# %% [markdown]
# # Comparing depths by cross-validation on the training set only
#
# The original notebook scored every depth on the test set, which leaks the
# test set into model selection. Here each depth is scored by 5-fold CV on the
# 800 training rows, for both unweighted and class-balanced trees.

# %%
for label, kwargs in [("unweighted", {}),
                      ("class_weight='balanced'", {"class_weight": "balanced"})]:
    print(f"\n=== {label} (5-fold CV on train) ===")
    print(f"{'depth':>5} {'acc':>6} {'prec':>6} {'recall':>6} {'F1':>6} {'PR-AUC':>6}")
    for depth in range(4, 16):
        scores = cross_validate(make_tree(max_depth=depth, **kwargs),
                                x_train, y_train, cv=cv, scoring=scoring)
        means = {k: scores[f"test_{k}"].mean() for k in scoring}
        print(f"{depth:>5} {means['accuracy']:>6.3f} {means['precision']:>6.3f} "
              f"{means['recall']:>6.3f} {means['f1']:>6.3f} {means['pr_auc']:>6.3f}")

# %% [markdown]
# Balancing the classes raises CV recall a lot (catching more defaulters) at
# the cost of precision and accuracy — the expected trade-off when a missed
# default costs more than a false alarm. The grid search below therefore keeps
# the original `refit="recall"` choice, but now every candidate is judged by
# CV on training data only.

# %% [markdown]
# # Selecting the best model with GridSearchCV (training data only)

# %%
grid = GridSearchCV(
    make_tree(class_weight="balanced"),
    {"tree__max_depth": [6, 8, 9, 10],
     "tree__min_samples_split": [2, 5, 10, 20],
     "tree__min_samples_leaf": [1, 2, 5, 10]},
    scoring=scoring, refit="recall", cv=cv)
grid.fit(x_train, y_train)
print("Best params:", grid.best_params_)
print("Best CV recall:", round(grid.best_score_, 3))
model = grid.best_estimator_  # already refit on the full training split

# %% [markdown]
# # Final evaluation on the held-out test set (used once)

# %%
y_pred = model.predict(x_test)
y_score = model.predict_proba(x_test)[:, 1]

print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
print(f"F1:        {f1_score(y_test, y_pred):.3f}")
print(f"PR-AUC:    {average_precision_score(y_test, y_score):.3f} "
      f"(baseline = prevalence = {y_test.mean():.3f})")
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred,
                            target_names=["Non-defaulter", "Defaulter"]))

# %%
# Honest baseline: approve everyone (predict "good credit" for all).
baseline_pred = [0] * len(y_test)
print(f"Predict-all-good baseline: accuracy "
      f"{accuracy_score(y_test, baseline_pred):.3f}, recall 0.000 — "
      "higher accuracy than the tree, but it catches no defaulters.")

# %% [markdown]
# # Visualising the tree (guarded: needs the Graphviz `dot` binary)

# %%
feature_names = [name.split("__", 1)[-1] for name in
                 model.named_steps["preprocessor"].get_feature_names_out()]
dot_data = export_graphviz(
    model.named_steps["tree"], out_file=None, feature_names=feature_names,
    class_names=["Non-Defaulter", "Defaulter"], filled=True, rounded=True,
    special_characters=True)
if shutil.which("dot"):
    import graphviz
    graphviz.Source(dot_data).render("loan_default_graph")
    print("Rendered loan_default_graph.pdf")
else:
    print("Graphviz `dot` binary not found — skipping render. "
          "Install Graphviz to render the tree; text form (first levels):")
    print(export_text(model.named_steps["tree"],
                      feature_names=feature_names, max_depth=3))

# %%
print("Training accuracy:", round(accuracy_score(y_train, model.predict(x_train)), 3))
print("Testing accuracy: ", round(accuracy_score(y_test, y_pred), 3))
