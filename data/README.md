# Dataset

**Statlog (German Credit Data)** — UCI Machine Learning Repository, dataset 144.
Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

- Expected file: `german.data` (1,000 rows, 20 attributes + target; 700 good / 300 bad credit).
- The notebook in this repo auto-downloads `german.data` from UCI
  (`https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data`)
  if the file is absent, so no manual download is required.
- To fetch it manually, download `german.data` from the UCI page above and place it
  in this `data/` directory (or next to the notebook, matching the notebook's path).

Note: Kaggle mirrors such as `uciml/german-credit` distribute a different file
(`german_credit_data.csv`, with different columns/encoding). That mirror is **not**
the exact source used here and is intentionally not committed to this repo.
