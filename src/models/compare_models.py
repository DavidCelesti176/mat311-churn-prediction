import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def compare_models(train, output_folder):
    """Compare three introductory models on the same 30% validation set."""
    fit, validation = train_test_split(
        train, test_size=0.30, stratify=train["Churn"], random_state=123
    )
    fit = fit.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    columns = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Total Spend", "Last Interaction"]
    fit_x = fit[columns].replace("none", "0").apply(pd.to_numeric, errors="coerce")
    validation_x = validation[columns].replace("none", "0").apply(pd.to_numeric, errors="coerce")
    fit_y = fit["Churn"]
    validation_y = validation["Churn"]

    # Learn the fill values and scaling from the training rows.
    imputer = SimpleImputer(strategy="median")
    fit_filled = imputer.fit_transform(fit_x)
    validation_filled = imputer.transform(validation_x)
    scaler = StandardScaler()
    fit_scaled = scaler.fit_transform(fit_filled)
    validation_scaled = scaler.transform(validation_filled)

    # Baseline rule: customers with five or more calls form a separate group.
    fit_groups = fit_x["Support Calls"].ge(5).where(fit_x["Support Calls"].notna(), "Missing")
    validation_groups = validation_x["Support Calls"].ge(5).where(validation_x["Support Calls"].notna(), "Missing")
    group_rates = fit_y.groupby(fit_groups, sort=False).mean()
    baseline_scores = validation_groups.map(group_rates).fillna(fit_y.mean())

    # Use 10,000 training rows for k-NN to keep distance computations manageable.
    neighbor_rows, _ = train_test_split(
        fit.index, train_size=10000, stratify=fit_y, random_state=123
    )
    # Pick k by cross-validation within the training sample.
    from sklearn.model_selection import cross_val_score

    best_k = 0
    best_auc = 0
    for k in [5, 15, 31]:
        neighbors = KNeighborsClassifier(n_neighbors=k)
        auc = cross_val_score(
            neighbors, fit_scaled[neighbor_rows], fit_y.iloc[neighbor_rows],
            scoring="roc_auc", cv=3
        ).mean()
        print(f"k-NN with k={k}, training CV AUC {auc:.4f}")
        if auc > best_auc:
            best_k = k
            best_auc = auc
    neighbors = KNeighborsClassifier(n_neighbors=best_k)
    neighbors.fit(fit_scaled[neighbor_rows], fit_y.iloc[neighbor_rows])

    tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=80, random_state=123)
    tree.fit(fit_filled, fit_y)

    scores_by_model = {
        "Support-call baseline": baseline_scores,
        f"k-NN (k={best_k})": neighbors.predict_proba(validation_scaled)[:, 1],
        "Decision tree": tree.predict_proba(validation_filled)[:, 1],
    }
    results = []
    figure, axes = plt.subplots()
    for name, scores in scores_by_model.items():
        predictions = np.asarray(scores) >= 0.5
        matrix = confusion_matrix(validation_y, predictions, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        auc = roc_auc_score(validation_y, scores)
        print(f"{name}\n{matrix}\nValidation ROC AUC {auc:.5f}")
        results.append({
            "Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Accuracy": (tp + tn) / len(validation),
            "Precision": tp / max(tp + fp, 1),
            "Recall": tp / max(tp + fn, 1),
            "Specificity": tn / max(tn + fp, 1),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1),
            "ROC AUC": auc,
        })
        false_positive_rate, true_positive_rate, _ = roc_curve(validation_y, scores)
        axes.plot(false_positive_rate, true_positive_rate, label=f"{name} ({auc:.3f})")

    axes.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes.set(xlabel="False positive rate", ylabel="True positive rate", title="Churn validation ROC curves")
    axes.legend()
    figure.savefig(output_folder / "validation_roc.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    results_table = pd.DataFrame(results)
    results_table.to_csv(output_folder / "validation_metrics.csv", index=False)
    print(results_table.to_string(index=False))
