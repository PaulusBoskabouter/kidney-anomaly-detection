import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score



METRICS = {
    "auc": "AUC",
    "acc_overall": "Overall acc.",
    "acc_normal": "Normal acc. (0)",
    "acc_abnormal": "Abnormal acc. (1)",
}

def plot_test_results(df, model, out_path):
    # df: one row per aggregation, columns: agg + the METRICS keys
    aggs = df["agg"].tolist()
    x = np.arange(len(aggs))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (col, label) in enumerate(METRICS.items()):
        bars = ax.bar(x + (i - 1.5) * w, df[col], w, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, aggs)
    ax.set_xlabel("Aggregation")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Test set performance, {model}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def slide_metrics(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= thr).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "acc_overall": (y_pred == y_true).mean(),
        "acc_normal": (y_pred[y_true == 0] == 0).mean(),
        "acc_abnormal": (y_pred[y_true == 1] == 1).mean(),
    }


def plot_roc_curves(curves, model, out_path):
    """curves: {agg: (y_true, score)}. One ROC curve per aggregation, test set."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for agg, (y_true, score) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, score)
        ax.plot(fpr, tpr, label=f"{agg} (AUC {roc_auc_score(y_true, score):.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"ROC, test set, {model}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
