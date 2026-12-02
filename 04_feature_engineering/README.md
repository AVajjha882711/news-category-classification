# Feature Engineering

This stage investigates the effects of class imbalance, text representation and feature weighting on multiclass news classification.

## Class Balancing

Two sampling strategies were explored:

- Selective downsampling of the overrepresented ARTS & CULTURE category to 500 articles.
- Category-wide downsampling, limiting each original category to a maximum of 500 articles.

LinearSVC and Random Forest classifiers were evaluated under both sampling strategies.

## Text Representation Experiments

Separate headline and article body representations were investigated using word-level and character-level TF-IDF features.

| Feature Configuration | Recorded Accuracy |
|---|---:|
| Separate word features | 83.16% |
| Word + headline character features | 80.29% |
| Word + headline/body character features | 84.68% |
| Original combined-text TF-IDF | 85.47% |
| Word + body character features | 85.79% |

## Feature Weighting

A weighted feature representation was subsequently explored using:

- Headline word features: 0.5
- Body word features: 1.0
- Body character features: 1.0

## Dataset Dependencies

- `news_dataset_redesigned_NoMerge.csv`
- `news_dataset_redesigned.csv`

The scripts preserve the original experimental configurations. Results obtained using different dataset versions and sampling strategies should not be treated as directly comparable.

The weighted-feature script also supports interactive category prediction through headline and body inputs.
