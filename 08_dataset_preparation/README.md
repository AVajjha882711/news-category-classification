# Dataset Preparation

Download the [News Article Category Dataset](https://www.kaggle.com/datasets/timilsinabimal/newsarticlecategories) by Bimal Timilsina. Extract `news-article-categories.csv`, rename it to `news_dataset.csv` and place it in the repository root. The original data is not distributed here.

Install the root dependencies, then run from the repository root:

```bash
python 08_dataset_preparation/prepare_dataset.py
```

The script checks a SHA-256 fingerprint of the normalised source CSV to guard against changes in content or row ordering. It reconstructs the 13-category NoMerge dataset, selectively downsamples ARTS & CULTURE, removes empty bodies, recreates the fixed stratified split and applies the recorded development label corrections.

The JSON mappings contain only numeric identifiers and category labels, not article text. Both mappings use zero-based row IDs in the redesigned dataset (non-WOMEN articles first, WOMEN articles last), not original Kaggle row indices. The category reassignments preserve historical model-generated labels; they are not independently validated ground truth.

| Stage | Records |
|---|---:|
| Original | 6,877 |
| Redesigned | 6,877 |
| Cleaned | 6,259 |
| Training | 5,007 |
| Development | 1,252 |
| Final | 6,259 |

The reconstruction was checked against the archived final CSV: all categories, titles and row positions match; article bodies match after newline normalisation. Exact raw byte equality is not claimed. The alternative merged-category dataset is not reconstructed by this script. Historical experiments requiring that alternative dataset or full manual review annotations are not fully reproducible using this pipeline alone.

The final evaluation uses a dataset refined with development-set error analysis; it is not an independent holdout assessment.
