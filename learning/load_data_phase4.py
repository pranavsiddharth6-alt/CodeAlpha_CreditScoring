
from pathlib import Path
import pandas as pd

# Locate the project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Construct the dataset path
DATA_PATH = BASE_DIR / "data" / "raw" / "default of credit card clients.xls"

# Check whether the dataset exists
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

# Load the Excel dataset
df = pd.read_excel(
    DATA_PATH,
    engine="calamine",
    header=1
)

# Display basic dataset information
print("Dataset loaded successfully!")

print("\nDataset path:")
print(DATA_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 customer records:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())


# Dataset validation

print("\n--- DATASET VALIDATION ---")

# Check dataset dimensions
if df.shape == (30000, 25):
    print("Dataset dimensions: PASS")
else:
    raise ValueError(f"Unexpected dataset shape: {df.shape}")

# Expected dataset schema
EXPECTED_COLUMNS = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE",
    "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4",
    "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    "default payment next month"
]

# Validate column names
if df.columns.tolist() == EXPECTED_COLUMNS:
    print("Dataset columns: PASS")
else:
    raise ValueError("Dataset column names or order do not match.")

#
# Data quality validation

print("\n--- DATA QUALITY VALIDATION ---")

# Check missing values
print("\nMissing values per column:")
print(df.isna().sum())

total_missing = df.isna().sum().sum()
print("\nTotal missing values:", total_missing)

# Check exact duplicate rows
duplicate_rows = df.duplicated().sum()
print("\nDuplicate rows:", duplicate_rows)

# Check duplicates excluding customer ID
duplicates_without_id = df.drop(columns=["ID"]).duplicated().sum()

print("Duplicate rows excluding ID:", duplicates_without_id)

# Check customer ID uniqueness
print("\nTotal customer IDs:", len(df["ID"]))
print("Unique customer IDs:", df["ID"].nunique())
print("Customer IDs are unique:", df["ID"].is_unique)


# Target validation

print("\n--- TARGET VALIDATION ---")

TARGET_COLUMN = "default payment next month"

# Extract target column
y = df[TARGET_COLUMN]

# Inspect unique labels
print("Unique target values:", sorted(y.unique()))

# Check missing target values
if y.isna().any():
    raise ValueError("Target contains missing values.")

# Validate target classes
if set(y.unique()) == {0, 1}:
    print("Target labels: PASS")
else:
    raise ValueError("Unexpected target labels.")

# Count each target class
class_counts = y.value_counts().sort_index()

print("\nTarget class counts:")
print(class_counts)

# Calculate class percentages
class_percentages = y.value_counts(
    normalize=True
).sort_index() * 100

print("\nTarget class percentages:")
print(class_percentages.round(2))

print("\nTarget validation completed!")
