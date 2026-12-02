# News Category Classification

## Overview

A multiclass news article classification project that categorises articles into 13 thematic categories using Natural Language Processing (NLP) and machine learning.

The project investigates not only classification performance but also category ambiguity, class imbalance, dataset quality, feature engineering and semantic text representation.

## Dataset

The original dataset is the [News Article Category Dataset](https://www.kaggle.com/datasets/timilsinabimal/newsarticlecategories), published by Bimal Timilsina on Kaggle and sourced from HuffPost.

| Attribute | Original Dataset | Final Dataset |
|---|---:|---:|
| Articles | 6,877 | 6,259 |
| Categories | 14 | 13 |
| Input features | Headline and body | Headline and body |

The original dataset was verified against the dataset used during project development.

## Project Objectives

- Develop a multiclass news classification system.
- Investigate overlapping and ambiguous category definitions.
- Explore class balancing and alternative text representations.
- Evaluate traditional and transformer-based features.
- Identify and address potential dataset labelling inconsistencies.
- Establish a reproducible dataset preparation workflow.

## Project Development

### 1. Baseline Classification

Initial experiments used TF-IDF with Logistic Regression and LinearSVC. Separate headline and body representations were subsequently explored.

### 2. Exploratory Analysis

K-Means clustering and Non-negative Matrix Factorisation (NMF) were used to investigate naturally occurring thematic patterns and their alignment with existing category labels.

### 3. Label Engineering

The WOMEN category was identified as a cross-cutting attribute rather than a mutually exclusive thematic category.

A helper classifier was used to reassign 501 articles to primary thematic categories while preserving their original labels and introducing a separate women-focused attribute.

Alternative category-merging strategies were explored, but distinct thematic categories were retained in the final dataset.

### 4. Feature Engineering

Experiments included:

- Selective and category-wide downsampling.
- LinearSVC and Random Forest classifiers.
- Word-level and character-level TF-IDF features.
- Separate headline and body representations.
- Weighted feature combinations.
- Hyperparameter optimisation using GridSearchCV.

### 5. Semantic Embeddings

The pretrained `sentence-transformers/all-mpnet-base-v2` model was investigated as an alternative to traditional TF-IDF features.

To address transformer input-length limitations, article bodies were divided into token-based chunks. Chunk embeddings were averaged to construct article-level representations and concatenated with headline embeddings.

This produced a 1,536-dimensional feature representation per article.

### 6. Error Analysis and Dataset Refinement

A fixed training-development split was established to investigate misclassified articles systematically.

The refinement process included:

- Removing six articles with empty bodies.
- Investigating frequently confused category pairs.
- Examining classifier decision scores and margins.
- Manually reviewing potential labelling inconsistencies.
- Correcting 76 category labels.

### 7. Final Classification

The final dataset combines the original training partition and the corrected development partition.

The final classifier uses weighted headline word features, body word features and body character features with LinearSVC.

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

## Recorded Final Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 85.22% |
| Macro F1 | 0.8522 |
| Weighted F1 | 0.8525 |

These results were recorded during the original project development.

## Evaluation Limitations

The final dataset incorporates label corrections informed by earlier development-set error analysis. Although a new stratified train-test split was performed, the final evaluation was not completely independent of the preceding experimentation.

An untouched external holdout dataset would provide a stronger assessment of generalisation.

Results from experiments using different category structures, sampling strategies and dataset versions should not be compared without considering their respective evaluation conditions.

## Repository Structure

| Directory | Contents |
|---|---|
| `01_baseline_models` | Initial classification experiments |
| `02_exploratory_analysis` | Clustering and topic modelling |
| `03_label_engineering` | Category redesign and model-assisted relabelling |
| `04_feature_engineering` | Class balancing, n-grams and feature weighting |
| `05_semantic_embeddings` | MPNet and chunk-based embedding experiments |
| `06_error_analysis` | Misclassification analysis and dataset refinement |
| `07_final_models` | Final dataset construction and classification |
| `08_dataset_preparation` | Consolidated dataset reconstruction pipeline and label mappings |

Each directory contains additional documentation explaining its objectives, implementations and dataset dependencies.

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the original dataset from the linked Kaggle source.

Follow the instructions in `08_dataset_preparation/README.md` to reconstruct the final dataset.

Once the final dataset has been generated, run the final classifier from the repository root:

```bash
python 07_final_models/nc_final_v2.py
```

The classifier outputs accuracy, macro F1, weighted F1 and a category-wise classification report.

## Reproducibility

The consolidated dataset preparation pipeline reconstructs the final 6,259-article, 13-category dataset using the original dataset and the recorded category reassignment and label correction mappings.

The reconstructed dataset has been verified against the original final dataset after normalising text formatting differences.

Historical experimental scripts are preserved to document the development process. Some require alternative intermediate datasets that are not reconstructed by the consolidated pipeline.

Exact reproduction of model performance may depend on compatible library versions.

## Technologies Used

- Python
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Sentence Transformers
- MPNet
- Matplotlib

## Licence

The source code is released under the MIT Licence.

The original article text and generated embedding files are not distributed with this repository. The dataset remains subject to its original terms of use.
