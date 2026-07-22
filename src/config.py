
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "WithNewFeature_Dataset.csv"
MODEL_SAVE_PATH = BASE_DIR / "models"
PREPROCESSOR_PATH = MODEL_SAVE_PATH / "preprocessor.pkl"
REPORT_PATH = BASE_DIR / "reports"

TARGET = "Churn Value"
TEST_SIZE = 0.2
RANDOM_STATE = 42