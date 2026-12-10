# MAT 311 Customer Churn Prediction

This project trains a model on the competition's labeled customer data and writes one churn probability per test customer. The resulting CSV is the connection between this code and the Kaggle leaderboard.

## Run in VS Code

Open this folder in VS Code. Use Python 3.12 and install the pinned dependencies with `python -m pip install -r requirements.txt`. Place your competition ZIP at `data/raw/customer-churn-prediction5.zip` or supply its path with `--data`.

```powershell
python main.py --data "$env:USERPROFILE/Downloads/customer-churn-prediction5.zip"
```

Get the original ZIP from the [competition Data tab](https://www.kaggle.com/competitions/customer-churn-prediction5/data). The script prints five-fold validation ROC AUC and saves `outputs/churn_regularized_ensemble.csv`. Upload that exact file through **Submit Prediction** on the [competition Submissions page](https://www.kaggle.com/competitions/customer-churn-prediction5/submissions). Record the actual Kaggle score separately from the local validation score. Keep the competition data and predictions local.

For grading, the same command was verified on Python 3.12 with the [credit card fraud example requirements](https://github.com/amish-mishra/credit_card_fraud/blob/1b3bec573c9d6565ac6f69fb135096057399c5f8/requirements.txt). That environment reproduces the reported validation metrics and generates a valid Kaggle CSV. Its prediction values can differ from the submitted CSV, which was generated using this repository's pinned versions.

## See the models and their results

- `src/models/compare_models.py` compares three models on the same fixed 70/30 split. The baseline learns churn rates for groups based on support calls. k-NN compares customers with similar behavior and tries three values of k on a 10,000-row training sample. The decision tree learns a short sequence of yes-or-no questions.
- `src/models/train_ensemble.py` averages three boosted-tree models to create the Kaggle file.
- `outputs/validation_metrics.csv` includes classification metrics and each confusion matrix as four counts at a 0.50 threshold. `outputs/validation_roc.png` puts the three ROC curves on one chart.

Add `--compare-only` to the command above to see the course models without retraining the Kaggle ensemble.

## Project structure

| Path | Purpose |
| --- | --- |
| `data/raw/` and `data/processed/` | Instructions for local data and how model inputs are prepared |
| `notebooks/` | Exploratory analysis on the training split |
| `src/data/` | ZIP loading and the fixed 70/30 split |
| `src/features/` | Numeric cleanup and one-hot encoding |
| `src/models/` | Course model comparison and the separate Kaggle ensemble |
| `src/visualization/` | Combined ROC chart |
| `reports/` | Example aggregate validation results |

The model comparison uses a fixed stratified split with seed 123. k-NN chooses its neighbor count by three-fold cross-validation within the training sample. Each fold fits its own imputer and scaler. All three models use the same untouched 30% validation rows. Confusion matrices use a probability threshold of 0.50.

## Reference results

| Model | 30% validation ROC AUC |
| --- | ---: |
| Support-call baseline | 0.74635 |
| k-NN (k=31) | 0.89426 |
| Decision tree | 0.90860 |

See the [metrics and confusion matrix counts](reports/validation_metrics.csv) and the [combined ROC chart](reports/validation_roc.png). The separate Kaggle ensemble achieved **0.95019** pooled out-of-fold ROC AUC and produced 133,776 test predictions. These are local results.
