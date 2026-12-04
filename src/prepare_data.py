"""Data preparation: load, clean, split and save the engine dataset."""
import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/engine_data.csv"
OUTPUT_DIR = "prepared_data"
TARGET = "Engine Condition"
TEST_SIZE = 0.20
RANDOM_STATE = 42
MAX_COOLANT_TEMP = 100  # readings above this are treated as sensor errors


def load_data(path):
    df = pd.read_csv(path)
    print(f"Loaded {path}: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def clean_data(df):
    rows_start = len(df)
    df = df.drop_duplicates()
    df = df[df["Coolant temp"] <= MAX_COOLANT_TEMP].reset_index(drop=True)
    print(f"Cleaning: {rows_start:,} rows -> {len(df):,} rows "
          f"({rows_start - len(df)} removed)")
    return df


def split_and_save(df):
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(f"{OUTPUT_DIR}/train.csv", index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(f"{OUTPUT_DIR}/test.csv", index=False)

    print(f"Train: {len(X_train):,} rows, faulty share {y_train.mean() * 100:.2f}%")
    print(f"Test:  {len(X_test):,} rows, faulty share {y_test.mean() * 100:.2f}%")
    print(f"Saved train.csv and test.csv in {OUTPUT_DIR}/")


if __name__ == "__main__":
    data = load_data(DATA_PATH)
    data = clean_data(data)
    split_and_save(data)
