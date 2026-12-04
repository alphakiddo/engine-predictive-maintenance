"""Register the dataset: validate expected columns and print a summary."""
import sys
import pandas as pd

DATA_PATH = "data/engine_data.csv"

EXPECTED_COLUMNS = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure",
    "Coolant pressure", "lub oil temp", "Coolant temp", "Engine Condition",
]


def register_data(path):
    df = pd.read_csv(path)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        print("VALIDATION FAILED. Missing columns:", missing)
        sys.exit(1)

    print("VALIDATION PASSED: all expected columns found.\n")
    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("\nTarget balance (Engine Condition):")
    print(df["Engine Condition"].value_counts(normalize=True).round(2))
    print("\nSummary statistics:\n", df.describe().round(2).T)
    return df


if __name__ == "__main__":
    register_data(DATA_PATH)
