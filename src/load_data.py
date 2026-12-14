from pathlib import Path
import pandas as pd

# Project constants
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "default of credit card clients.xls"

TARGET_COLUMN = "default payment next month"

EXPECTED_SHAPE = (30000, 25)

EXPECTED_COLUMNS = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE",
    "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4",
    "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    TARGET_COLUMN
]

def load_dataset():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_excel(
        DATA_PATH,
        engine="calamine",
        header=1
    )

    return df

def display_dataset_info(df):
    """Display the workbook location and a preview of the loaded data."""
    print("Dataset loaded successfully!")
    print("\nDataset path:", DATA_PATH)
    print("\nDataset shape:", df.shape)
    print("\nFirst 5 customer records:")
    print(df.head())
    print("\nColumn names:", df.columns.tolist())


def validate_dataset(df):
    """Check the Phase 4 schema, data quality and binary target."""
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected dataset shape: {df.shape}")
    if df.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError("Dataset column names or order do not match.")
    print("Dataset dimensions and columns: PASS")

    print("\nColumn data types:")
    print(df.dtypes)
    if not all(pd.api.types.is_integer_dtype(dtype) for dtype in df.dtypes):
        raise ValueError("Expected integer data in every workbook column.")

    missing = df.isna().sum()
    print("\nMissing values per column:")
    print(missing)
    print("Total missing values:", missing.sum())
    duplicates = df.duplicated().sum()
    print("Duplicate rows:", duplicates)
    print("Duplicate rows excluding ID:", df.drop(columns="ID").duplicated().sum())
    ids = df["ID"]
    print("Total customer IDs:", len(ids))
    print("Unique customer IDs:", ids.nunique())
    print("Customer IDs are unique:", ids.is_unique)

    y = df[TARGET_COLUMN]
    if y.isna().any():
        raise ValueError("Target contains missing values.")
    if missing.any() or duplicates or not ids.is_unique:
        raise ValueError("Found missing data, exact duplicates or repeated customer IDs.")
    print("Unique target values:", sorted(y.unique()))
    if set(y.unique()) != {0, 1}:
        raise ValueError("Unexpected target labels.")
    print("Target labels: PASS")
    print("\nTarget class counts:")
    print(y.value_counts().sort_index())
    print("\nTarget class percentages:")
    print(y.value_counts(normalize=True).sort_index().mul(100).round(2))


def main():
    df = load_dataset()
    display_dataset_info(df)
    validate_dataset(df)


if __name__ == "__main__":
    main()
