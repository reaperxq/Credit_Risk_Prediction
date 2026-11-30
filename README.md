# Credit_Risk_Prediction
Credit Risk Prediction using Machine Learning on the German Credit Dataset EDS Final Project.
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
| SE24UMCS024 | Random Forest and CatBoost |
| SE24UMCS017 | Evaluation, demo and documentation |

## Execution

```sh
pip install -r requirements.txt
python train.py
python make_report.py
streamlit run app.py
```

The training script downloads the dataset, creates graphs, fits preprocessing on training folds, compares models and saves metrics. The split is stratified 80/20 with seed 42. Age, personal status and foreign worker fields are excluded from predictors to reduce direct use of sensitive attributes; this does not establish fairness. Models are compared using five fold training CV F1 and held out test metrics. The demo uses existing dataset rows only.

## Results

Run training to generate results/model_comparison.csv and plots. No measured results are claimed before execution.

## Report

See report/Project_Report.pdf. Regenerate after training.

## Demonstration video

Pending recording. Replace this line with the public video URL before submission.

## Contributions and tools

Starter implementation and documentation prepared with ChatGPT assistance. Confirm individual work and update the contribution table before submission.
