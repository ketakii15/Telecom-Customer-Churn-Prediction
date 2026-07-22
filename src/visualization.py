import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

PLOT_PATH = "reports/plots"
os.makedirs(PLOT_PATH, exist_ok=True)

def plot_confusion_matrix(model, X_test, y_test):
    plt.figure(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        cmap="Purples",
        colorbar=False
    )

    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        f"{PLOT_PATH}/confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

def plot_roc_curve(model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )
    roc_auc = auc(
        fpr,
        tpr
    )
    plt.figure(figsize=(7, 6))
    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"AUC = {roc_auc:.3f}"
    )
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        f"{PLOT_PATH}/roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def plot_feature_importance(model, preprocessor):
    if not hasattr(model, "feature_importances_"):
        print(
            "Feature importance is not available for this model."
        )
        return None
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )
    plt.figure(figsize=(10, 8))
    plt.barh(
        importance["Feature"][:20],
        importance["Importance"][:20]
    )
    plt.gca().invert_yaxis()
    plt.title("Top 20 Important Features")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(
        f"{PLOT_PATH}/feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    return importance