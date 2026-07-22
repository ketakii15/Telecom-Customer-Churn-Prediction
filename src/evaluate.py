from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {

        "Accuracy": round(accuracy_score(y_test, y_pred), 4),

        "Precision": round(precision_score(y_test, y_pred), 4),

        "Recall": round(recall_score(y_test, y_pred), 4),

        "F1 Score": round(f1_score(y_test, y_pred), 4),

        "ROC AUC": round(roc_auc_score(y_test, y_prob), 4)

    }

    return metrics


def print_classification_report(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))


def print_confusion_matrix(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))