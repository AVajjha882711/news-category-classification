# Final Classification Model

This stage consolidates the dataset refinement and feature engineering experiments into the final 13-category news classification model.

## Final Dataset Construction

The original training dataset and manually corrected development dataset are combined to construct the final dataset.

## Final Model Configuration

| Parameter | Configuration |
|---|---|
| Classifier | LinearSVC |
| Regularisation parameter (C) | 10 |
| Class weight | Balanced |
| Maximum iterations | 5,000 |
| Headline word n-grams | (1, 2) |
| Body word n-grams | (1, 2) |
| Body character n-grams | (3, 5) |
| Headline feature weight | 0.5 |
| Body word feature weight | 1.0 |
| Body character feature weight | 1.0 |
| Train-test split | 80:20, stratified |
| Random state | 42 |

## Dataset Dependencies

- `news_train_v1.csv`
- `news_dev_corrected_v2.csv`
- `news_dataset_final.csv`

## Usage

Run the following scripts from the repository root after preparing the required datasets:

```bash
python 07_final_models/nc_final_v1.py
python 07_final_models/nc_final_v2.py
```

The final classifier reports accuracy, macro F1, weighted F1 and a category-wise classification report.

## Evaluation Limitations

The final dataset incorporates label corrections informed by earlier development-set error analysis. Although a new stratified train-test split is performed, the evaluation does not constitute a completely independent holdout assessment.
