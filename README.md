# MAT 311 Customer Churn Prediction

This project trains a model on the competition's labeled customer data and writes one churn probability per test customer. The resulting CSV is the connection between this code and the Kaggle leaderboard.

## Run in VS Code

Open this folder in VS Code. Use Python 3.12 and install the pinned dependencies with `python -m pip install -r requirements.txt`. Place your competition ZIP at `data/raw/customer-churn-prediction5.zip` or supply its path with `--data`.

```powershell
python main.py --data "$env:USERPROFILE/Downloads/customer-churn-prediction5.zip"
```

The script prints five-fold validation ROC AUC and saves `outputs/churn_regularized_ensemble.csv`. Upload that exact file through **Submit Prediction** on the [competition Submissions page](https://www.kaggle.com/competitions/customer-churn-prediction5/submissions). Record the actual Kaggle score separately from the local validation score. Keep the competition data and generated CSVs local.

## See the models and their results

- `src/models/compare_models.py` compares three models on the same fixed 70/30 split. The baseline learns churn rates for groups based on support calls. k-NN compares customers with similar behavior and tries three values of k on a 10,000-row training sample. The decision tree learns a short sequence of yes-or-no questions.
- `src/models/train_ensemble.py` averages three boosted-tree models to create the Kaggle file.
- `outputs/validation_metrics.csv` includes classification metrics and each confusion matrix as four counts at a 0.50 threshold. `outputs/validation_roc.png` puts the three ROC curves on one chart.

Add `--compare-only` to the command above to see the course models without retraining the Kaggle ensemble.
