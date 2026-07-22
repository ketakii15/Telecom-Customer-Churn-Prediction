import pandas as pd
import joblib
from src.config import (
    PREPROCESSOR_PATH,
    MODEL_SAVE_PATH
)


preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(
    f"{MODEL_SAVE_PATH}/best_model.pkl"
)

new_customer = {

    "Gender": "Female",
    "Senior Citizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
    "Tenure Months": 8,
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Fiber optic",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection": "No",
    "Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "Contract": "Month-to-month",
    "Paperless Billing": "Yes",
    "Payment Method": "Electronic check",
    "Monthly Charges": 95.50,
    "Total Charges": 764.00,

    # Engineered Features

    "Is_New_Customer": 1,
    "Has_Family": 1,
    "Total_Services": 4,
    "High_Monthly_Charge": 1,
    "Long_Term_Customer": 0

}


new_customer = pd.DataFrame([new_customer])
new_customer_processed = preprocessor.transform(
    new_customer
)

prediction = model.predict(
    new_customer_processed
)[0]

probability = model.predict_proba(
    new_customer_processed
)[0][1]

print("=" * 50)

if prediction == 1:
    print("Prediction : Customer is likely to CHURN")
else:
    print("Prediction : Customer is likely to STAY")

print(f"Churn Probability : {probability:.2%}")

print("=" * 50)