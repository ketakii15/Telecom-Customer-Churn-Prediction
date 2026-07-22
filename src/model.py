from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import pandas as pd
import joblib
import os

from src.config import (
    DATA_PATH,
    PREPROCESSOR_PATH,
    MODEL_SAVE_PATH,
    REPORT_PATH,
    TARGET,
    TEST_SIZE,
    RANDOM_STATE
)

from src.utils import (
    load_data,
    load_preprocessor,
    save_model,
    save_results,
    print_header,
    create_directory
)

from src.evaluate import evaluate_model
from src.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance
)


def train_model():

    print_header("Loading Dataset")
    df = load_data(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print(f"Training Shape : {X_train.shape}")
    print(f"Testing Shape  : {X_test.shape}")


    print_header("Loading Preprocessor")
    preprocessor = load_preprocessor(PREPROCESSOR_PATH)
    X_train = preprocessor.transform(X_train)
    X_test = preprocessor.transform(X_test)
    print("Preprocessing Completed")

    models = {
        "Logistic Regression": LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=2,
            eval_metric="logloss",
            random_state=RANDOM_STATE
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }


    print_header("Training Models")
    results = []
    for model_name, model in models.items():
        print(f"Training {model_name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )
        results.append({
            "Model": model_name,
            **metrics
        })
        save_model(
            model,
            model_name,
            MODEL_SAVE_PATH
        )
        print(f"{model_name} Completed\n")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="ROC AUC",
        ascending=False
    )
    print_header("Model Comparison")
    print(results_df)

    create_directory(REPORT_PATH)
    save_results(
        results_df,
        REPORT_PATH
    )
    print("\nModel comparison report saved successfully.")

    best_model_name = results_df.iloc[0]["Model"]
    best_model = models[best_model_name]
    save_model(
        best_model,
        "best_model",
        MODEL_SAVE_PATH
    )
    print(f"\nBest Model : {best_model_name}")

    plot_confusion_matrix(
        best_model,
        X_test,
        y_test
    )
    plot_roc_curve(
        best_model,
        X_test,
        y_test
    )
    importance_df = plot_feature_importance(
        best_model,
        preprocessor
    )
    if importance_df is not None:
        print("\nTop 10 Important Features")
        print(importance_df.head(10))
    print("\nTraining Completed Successfully.")
    return (
        best_model,
        preprocessor,
        X_test,
        y_test,
        results_df
    )


def predict_customer(customer_data):
    """
    Predict churn for a new customer.
    Parameters
    ----------
    customer_data : dict
        Dictionary containing customer information.
    Returns
    -------
    prediction : int
    probability : float
    """
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(
        os.path.join(
            MODEL_SAVE_PATH,
            "best_model.pkl"
        )
    )
    customer_df = pd.DataFrame([customer_data])
    customer_processed = preprocessor.transform(customer_df)
    prediction = model.predict(customer_processed)[0]
    probability = model.predict_proba(
        customer_processed
    )[0][1]
    return prediction, probability