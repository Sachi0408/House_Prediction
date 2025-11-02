import pandas as pd
from pathlib import Path

def load_train():
    """
    Load the training dataset from the raw data folder.
    Returns a pandas DataFrame.
    """
    data_path = Path("../data/raw/train.csv")  # relative path from notebooks folder
    df = pd.read_csv(data_path)
    print(f"✅ Loaded train.csv successfully — {df.shape[0]} rows and {df.shape[1]} columns.")
    return df
