# Customer Churn Prediction

## Objective
Predict which telecom customers may stop using a service and identify patterns associated with churn.

## Dataset
Iranian Churn Dataset, UCI Machine Learning Repository (2020), CC BY 4.0.
https://doi.org/10.24432/C5JW3Z
3,150 records; 2,850 retained after removing 300 identical rows. No missing values were found. Identical records were treated as duplicates for this analysis.

## Tools
Python, Pandas, Matplotlib, scikit-learn.

## Approach
- Inspect and clean data; visualize churn by complaints and tariff plan.
- Use an approximately 80/20 grouped, stratified train-test split.
- Train logistic regression with scaled features and compare a class-balanced variant.
- Evaluate accuracy, precision, recall, F1 and confusion matrices.

## Results
| Model | Accuracy | Churn recall |
|---|---:|---:|
| Original | 88.77% | 35.96% |
| Balanced | 84.39% | 85.39% |

The balanced model identifies more potential churners but creates more false positives. These are exploratory holdout results, not production performance.

## Run
Download the CSV from UCI and place `Customer Churn.csv` beside the script.
Install dependencies with `python -m pip install -r requirements.txt`.
Run `python churn_analysis.py`.