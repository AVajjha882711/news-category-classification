# Error Analysis and Dataset Refinement

This stage investigates whether classification errors arise from model limitations, ambiguous article content or inconsistencies in the dataset's category labels.

## Dataset Cleaning

Articles with empty bodies were removed, unique article identifiers were maintained, and a fixed 80:20 stratified training-development split was established to support consistent experimentation.

## Misclassification Analysis

Misclassified articles were investigated using:

- Actual and predicted categories.
- Second-highest scoring predicted category.
- Classifier decision scores.
- Decision-score margins.
- Frequently confused category pairs.

Decision-score margins were used to prioritise articles for manual investigation. These margins represent relative classifier scores rather than calibrated probabilities.

## Manual Label Review

Misclassified articles were reviewed to distinguish genuine classification errors from potential labelling inconsistencies.

Reviewed label corrections were subsequently incorporated into the development dataset using unique article identifiers.

## Dataset Dependencies

- `news_dataset_redesigned_NoMerge.csv`
- `news_dataset_clean_v1.csv`
- `news_train_v1.csv`
- `news_dev_v1.csv`
- `news_error_analysis_reviewed_v2.csv`

## Evaluation Limitations

Label corrections were informed by errors observed on the development set. Consequently, performance measured on the corrected dataset should not be interpreted as a completely independent evaluation.

An untouched external holdout dataset would be necessary for a stronger assessment of generalisation.

The original experimental scripts are preserved for documentation. Article-level review files and intermediate datasets are not distributed with this repository.
