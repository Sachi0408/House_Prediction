import joblib
import pandas as pd
from pathlib import Path

# -------------------------------
# Load model and preprocessor
# -------------------------------
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
model_path = MODEL_DIR / "rf_model.joblib"

if not model_path.exists():
    raise FileNotFoundError(f"Model file not found: {model_path}. Please train the model first.")

bundle = joblib.load(model_path)
model = bundle["model"]
preprocessor = bundle["preprocessor"]

# -------------------------------
# Prediction function
# -------------------------------
def predict_samples(df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict SalePrice for a DataFrame of samples.
    df: pd.DataFrame with same columns as training data (excluding 'SalePrice')
    Returns: pd.DataFrame with Id (if present) and predicted SalePrice
    """
    # Keep Id column if it exists
    ids = df["Id"].copy() if "Id" in df.columns else None
    X = df.drop(columns=["Id"], errors="ignore")

    # Transform and predict
    X_transformed = preprocessor.transform(X)
    preds = model.predict(X_transformed)

    # Prepare output
    result = pd.DataFrame({"SalePrice": preds})
    if ids is not None:
        result.insert(0, "Id", ids)

    return result

# -------------------------------
# Standalone run (for testing)
# -------------------------------
if __name__ == "__main__":
    try:
        test_path = Path("data/raw/test.csv")
        if not test_path.exists():
            raise FileNotFoundError(f"Test file not found at {test_path}")

        test_df = pd.read_csv(test_path)
        predictions = predict_samples(test_df)

        out_path = Path("data/processed/test_predictions.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(out_path, index=False)

        print(f"Predictions generated successfully.")
        print(f"Predictions saved to: {out_path}")

    except Exception as e:
        print(f"Error: {e}")
