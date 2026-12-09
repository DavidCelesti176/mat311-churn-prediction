import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

def save_roc_plot(labels, scores_by_model, path):
    """Save all validation ROC curves in one figure."""
    figure, axes = plt.subplots()
    for name, scores in scores_by_model.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)
        axes.plot(false_positive_rate, true_positive_rate, label=f"{name} ({auc:.3f})")
    axes.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes.set(xlabel="False positive rate", ylabel="True positive rate", title="Churn validation ROC curves")
    axes.legend()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
