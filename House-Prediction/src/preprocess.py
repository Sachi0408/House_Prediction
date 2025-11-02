import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from pathlib import Path
import joblib

DATA_DIR = Path(__file__).resolve().parents[1] / "data/raw"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data/processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def separate_target(df, target_col="SalePrice"):
    if target_col in df.columns:
        X = df.drop(columns=[target_col])
        y = df[target_col].copy()
    else:
        X = df.copy()
        y = None
    return X, y

def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "Id"]
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    # Numeric pipeline
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numeric_cols),
        ("cat", cat_pipeline, categorical_cols)
    ])

    return preprocessor, numeric_cols, categorical_cols

def fit_transform_save(df, save_path=PROCESSED_DIR / "preprocessor.joblib"):
    X, y = separate_target(df)
    preprocessor, num_cols, cat_cols = build_preprocessor(X)
    preprocessor.fit(X)  # Fit here
    joblib.dump({"preprocessor": preprocessor, "num_cols": num_cols, "cat_cols": cat_cols}, save_path)
    print("Preprocessor saved to", save_path)
    return preprocessor

if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "train.csv")
    fit_transform_save(df)
