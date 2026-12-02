# Baseline Models

Initial classification experiments conducted on the original 14-category news dataset, prior to category redesign and dataset refinement.

| Script | Approach |
|---|---|
| `nc_v1.py` | TF-IDF with Logistic Regression |
| `nc_v2.py` | Tuned TF-IDF with LinearSVC and misclassification analysis |
| `nc_v4.py` | Separate headline and body TF-IDF features with weighted contributions and LinearSVC |

These experiments established the initial classification pipeline and helped identify overlapping categories, class imbalance and opportunities for feature engineering.

All scripts require the original dataset, saved as `news_dataset.csv` in the repository root. Run the scripts from the repository root directory.
