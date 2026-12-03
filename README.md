# Factory Machine Fault Detection

Predict abnormal machine status from sensor readings in an imbalanced dataset.

## Approach

Compared five classifiers with cross-validation, then tuned a Random Forest with grid search and Optuna. Evaluated the minority class with precision, recall, F1 and a confusion matrix.

## Findings

- The final model reached **0.893 fault-class F1**, up from **0.824** for the baseline Random Forest.
- Fault recall rose from **0.705 to 0.837**. The number of missed faults fell from **38 to 21** on the saved 3,802-row test split.
- Removing the `Quality` feature reduced F1 in the notebook’s feature-ablation check, despite its low model importance.

## Explore the notebook

Open [factory-machine-fault-detection.ipynb](./factory-machine-fault-detection.ipynb) to read the analysis and see the saved results.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

The included `factory_data.csv` is the coursework sensor dataset already published with the [combined project](https://github.com/Chu268/factory-status-and-house-price-prediction). The target is `Machine Status`.

## Saved visual result

![ROC curves on the factory holdout split](./roc-comparison.webp)
