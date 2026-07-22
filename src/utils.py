import os
import joblib
import pandas as pd


def load_data(data_path):
    return pd.read_csv(data_path)


def load_preprocessor(preprocessor_path):
    return joblib.load(preprocessor_path)


def save_model(model, model_name, model_path):
    os.makedirs(model_path, exist_ok=True)

    file_path = os.path.join(
        model_path,
        f"{model_name.lower().replace(' ', '_')}.pkl"
    )

    joblib.dump(model, file_path)


def create_directory(path):
    os.makedirs(path, exist_ok=True)


def save_results(results_df, report_path):
    os.makedirs(report_path, exist_ok=True)

    results_df.to_csv(
        os.path.join(report_path, "model_comparison.csv"),
        index=False
    )


def print_header(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)