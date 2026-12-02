# Exploratory Analysis

Unsupervised learning experiments conducted to investigate the thematic structure of the original news dataset and its alignment with the existing category labels.

## Experiments

- **K-Means Clustering (`nc_v3a.py`):** Groups articles into 14 clusters using TF-IDF features, examines representative keywords and compares cluster assignments against the original categories.

- **Non-negative Matrix Factorisation (`nc_v3b.py`):** Extracts 14 latent topics, identifies dominant categories within each topic and calculates topic-category purity.

## Objective

These experiments investigate whether the existing category structure aligns with naturally occurring thematic patterns in the dataset.

The exploratory findings informed subsequent label engineering and category redesign experiments.

## Usage

Both scripts require the original dataset, saved as `news_dataset.csv` in the repository root. Run the scripts from the repository root directory.
