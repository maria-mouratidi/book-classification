# Book Classification

Multi-modal machine learning for book classification using numerical features, text data, and image data.

## Overview

This project compares classification performance across three data modalities:

- **Numerical**: 11 tabular features
- **Text**: Book titles and descriptions (TF-IDF)
- **Image**: 50x50 RGB book cover images (PCA)

## Results

| Data Type | Best Algorithm | Accuracy | F1-Score |
|-----------|---------------|----------|----------|
| Numerical | Random Forest / Gradient Boosting | 83% | 0.83 |
| Text | Voting/Stacking (MultinomialNB + SVC) | 93% | 0.93 |
| Image | Support Vector Machine | 48% | 0.48 |

## Data

Dataset: `lukaanicin/book-covers-dataset` from Kaggle

Download with Kaggle CLI:
```bash
kaggle datasets download -d lukaanicin/book-covers-dataset -p data/raw/
```

## Usage

```bash
# Run all classification types
python scripts/run.py

# Individual classification
python scripts/run_numerical_classification.py
python scripts/run_text_classification.py
python scripts/run_image_classification.py
```

## Project Structure

```
book-classification/
├── data/raw/                          # Dataset files
├── src/                               # Source code modules
├── scripts/                           # Runnable scripts
├── notebooks/                         # Jupyter notebooks
├── results/                           # Model outputs
└── requirements.txt                   # Dependencies
```

## Models

- Logistic Regression, Decision Trees, KNN
- Random Forest, Gradient Boosting, SVM
- Multinomial Naive Bayes (text)
- Voting and Stacking ensembles

## Author

Maria Mouratidi