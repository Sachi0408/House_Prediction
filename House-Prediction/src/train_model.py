import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
import joblib
from pathlib import Path
from preprocess import separate_target
from data_loader import load_train  # your function to load CSV

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def rmse_cv(model, X, y, cv=5):
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    scores = -cross_val_score(model, X, y, scoring="neg_root_mean_squared_error", cv=kf)
    return scores

def main():
    # Load training data
    df = load_train()
    X, y = separate_target(df)

    # Load pre-fitted preprocessor
    preprocessor_dict = joblib.load("data/processed/preprocessor.joblib")
    preprocessor = preprocessor_dict["preprocessor"]

    # Transform features
    X_transformed = preprocessor.transform(X)
    print("Transformed X shape:", X_transformed.shape)

    # Initialize model
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)

    # Cross-validation
    print("Performing cross-validation...")
    scores = rmse_cv(model, X_transformed, y, cv=5)
    print("CV RMSE scores:", scores)
    print("CV RMSE mean:", np.mean(scores))

    # Fit on full data
    model.fit(X_transformed, y)

    # Save model and preprocessor
    joblib.dump({"model": model, "preprocessor": preprocessor}, MODEL_DIR / "rf_model.joblib")
    print("Model saved to", MODEL_DIR / "rf_model.joblib")

if __name__ == "__main__":
    main()
