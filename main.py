from src.model import train_model


def main():
    print("=" * 60)
    print("Telecom Customer Churn Prediction Pipeline")
    print("=" * 60)

    train_model()
    print("\nPipeline Completed Successfully.")


if __name__ == "__main__":
    main()