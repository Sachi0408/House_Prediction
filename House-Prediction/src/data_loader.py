# src/data_loader.py
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

def load_train():
    return pd.read_csv(DATA_DIR / "train.csv")

def load_test():
    return pd.read_csv(DATA_DIR / "test.csv")

def quick_summary(df):
    print("Shape:", df.shape)
    print("\nColumns and dtypes:\n", df.dtypes)
    print("\nMissing values:\n", df.isnull().sum().sort_values(ascending=False).head(20))
    print("\nNumeric summary:\n", df.describe().T)

if __name__ == "__main__":
    df = load_train()
    quick_summary(df)
