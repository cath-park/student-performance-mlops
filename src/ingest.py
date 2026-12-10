"""Stage 1: load the raw student data from a defined source."""
import pandas as pd

RAW_PATH = "data/student_performance.csv"


def load_data(path=RAW_PATH):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns from {path}")
    return df


if __name__ == "__main__":
    load_data()
