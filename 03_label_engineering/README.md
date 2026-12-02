# Label Engineering

This stage investigates limitations in the original category taxonomy and explores a redesigned classification framework.

## Category Redesign

The original WOMEN category was identified as a cross-cutting attribute rather than a mutually exclusive thematic category. Articles concerning women could also belong to categories such as Politics, Business, Science or Sports.

The redesigned framework introduced:

- `category_org` — Original category label.
- `category_pri` — Primary thematic category.
- `women_focused` — Binary attribute identifying articles originally categorised as WOMEN.

A helper classifier was trained to suggest primary categories for WOMEN articles, reducing the primary classification problem from 14 to 13 categories while preserving the original category information.

## Experiments

| Script | Purpose |
|---|---|
| `nc_v5.py` | Category redesign and model-assisted relabelling |
| `nc_v6.y.py` | Classification using redesigned primary categories |
| `nc_clean_test.py` | Evaluation on articles with original category labels, excluding WOMEN articles |

## Dataset Dependencies

- `news_dataset.csv` — Original dataset.
- `news_dataset_redesigned_NoMerge.csv` — Redesigned dataset retaining separate thematic categories.
- `news_dataset_redesigned.csv` — Alternative redesigned dataset used during experimentation.

These scripts preserve the original experimental implementations. Reproducing all experiments requires the corresponding intermediate datasets.

Model-generated labels are treated as provisional rather than independently verified ground truth.
