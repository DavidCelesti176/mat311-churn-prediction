import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def train_ensemble(train, test):
    """Validate the three-model ensemble and return Kaggle predictions."""
    data = pd.concat([train, test], ignore_index=True)
    numeric = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Total Spend", "Last Interaction"]
    features = data[numeric].apply(pd.to_numeric, errors="coerce")
    features["Support Calls"] = pd.to_numeric(data["Support Calls"].replace("none", "0"), errors="coerce")
    for column in ["Gender", "Subscription Type", "Contract Length"]:
        features[column] = data[column].astype("category")

    engineered = features.assign(
        spend_per_month=features["Total Spend"] / features["Tenure"].where(features["Tenure"] > 0),
        spend_per_use=features["Total Spend"] / features["Usage Frequency"].where(features["Usage Frequency"] > 0),
        calls_per_use=features["Support Calls"] / features["Usage Frequency"].where(features["Usage Frequency"] > 0),
        whole_dollar_spend=features["Total Spend"].mod(1).eq(0).where(features["Total Spend"].notna()).astype(float),
    )
    y = train["Churn"]
    out_of_fold = np.empty(len(train))
    test_scores = []
    for fold, (fit, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=603).split(train, y), 1):
        validation_members = []
        test_members = []
        for matrix, leaves in [(features, 31), (engineered, 15), (engineered, 31)]:
            model = HistGradientBoostingClassifier(
                categorical_features="from_dtype",
                max_leaf_nodes=leaves,
                max_iter=160,
                min_samples_leaf=80,
                l2_regularization=5,
                early_stopping=False,
                random_state=603,
            )
            model.fit(matrix.iloc[fit], y.iloc[fit])
            validation_members.append(model.predict_proba(matrix.iloc[valid])[:, 1])
            test_members.append(model.predict_proba(matrix.iloc[len(train):])[:, 1])
        out_of_fold[valid] = np.mean(validation_members, axis=0)
        test_scores.append(np.mean(test_members, axis=0))
        print(f"Fold {fold} AUC: {roc_auc_score(y.iloc[valid], out_of_fold[valid]):.5f}")

    print(f"Pooled out-of-fold AUC: {roc_auc_score(y, out_of_fold):.5f}")
    submission = test[["CustomerID"]].assign(Churn=np.mean(test_scores, axis=0))
    assert len(submission) == 133776 and submission["CustomerID"].is_unique
    assert submission["Churn"].between(0, 1).all()
    return submission
