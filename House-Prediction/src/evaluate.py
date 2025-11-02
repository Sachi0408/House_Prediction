# src/evaluate.py
import pandas as pd
import joblib
from pathlib import Path
from data_loader import load_test

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def make_submission(model_pkl=MODEL_DIR / "rf_model.joblib"):
    bundle = joblib.load(model_pkl)
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]

    test = load_test()
    ids = test["Id"].copy()
    X_test = test.drop(columns=["Id"])
    X_test_transformed = preprocessor.transform(X_test)
    preds = model.predict(X_test_transformed)

    submission = pd.DataFrame({"Id": ids, "SalePrice": preds})
    submission.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print("Submission saved to", OUTPUT_DIR / "submission.csv")

if __name__ == "__main__":
    make_submission()
