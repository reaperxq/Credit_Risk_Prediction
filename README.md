# Credit Risk Prediction Using Machine Learning

EDS Final Project

## Overview

Compare four classifiers against a majority class baseline using the German Credit dataset. This is an educational experiment, not a real lending tool.

## Dataset and reference

Dataset: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

Research paper: Dastile, Celik and Potsane (2020), Statistical and machine learning models in credit scoring: A systematic literature survey. https://doi.org/10.1016/j.asoc.2020.106263

## Team responsibilities (assigned, pending confirmation)

| Roll number | Responsibility |
| --- | --- |
| SE24UMCS107 | Dataset and preprocessing |
| SE24UMCS001 | EDA and visualisations |
| SE24UMCS034 | Logistic Regression and Decision Tree |
| SE24UMCS023 | Random Forest and CatBoost |
| SE24UMCS017 | Evaluation, demo and documentation |

## Execution

```sh
pip install -r requirements.txt
python train.py
python make_report.py
streamlit run app.py
```

The training script uses the included original dataset, creates graphs, fits preprocessing on training folds, compares models and saves metrics. The split is stratified 80/20 with seed 42. Age, personal status and foreign worker fields are excluded from predictors to reduce direct use of sensitive attributes; this does not establish fairness. Models are compared using five fold training CV F1 and held out test metrics. The demo uses existing dataset rows only.

## Results

| Model               |   CV F1 |   Accuracy |   Precision |   Recall |    F1 |   ROC AUC |   Error cost |
|:--------------------|--------:|-----------:|------------:|---------:|------:|----------:|-------------:|
| Baseline            |   0     |      0.7   |       0     |    0     | 0     |     0.5   |          300 |
| Logistic Regression |   0.564 |      0.745 |       0.552 |    0.8   | 0.653 |     0.804 |           99 |
| Decision Tree       |   0.556 |      0.595 |       0.398 |    0.683 | 0.503 |     0.648 |          157 |
| Random Forest       |   0.46  |      0.77  |       0.719 |    0.383 | 0.5   |     0.791 |          194 |
| CatBoost            |   0.601 |      0.77  |       0.6   |    0.7   | 0.646 |     0.803 |          118 |

CatBoost has the highest training CV F1. Logistic Regression has the lowest test error cost (99), highest test recall (0.800) and highest test F1 (0.653). Error cost = false positives + 5 × false negatives.

![Model comparison](results/comparison.png)

## Report

See Project_Report.pdf. The report includes measured results.
https://github.com/reaperxq/Credit_Risk_Prediction/blob/results/Project_Report.pdf

## Demonstration video

Pending recording. Replace this line with the public video URL before submission.

## Contributions and tools

Starter implementation and documentation prepared with ChatGPT assistance. Confirm individual work and update the contribution table before submission.

## Files

[Dataset documentation](dataset_README.md) | [Results notes](result.md) | [Experiment notebook](nootbook_experiment.ipynb) | [Links](links)
