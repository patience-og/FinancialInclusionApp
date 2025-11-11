
import pandas as pd
import os

current_folder = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_folder, "Financial_inclusion_dataset.csv")

try:
    df = pd.read_csv("Financial_inclusion_dataset.csv", nrows=10000)
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("ERROR: CSV file not found. Make sure it's in the project folder.")
    exit()

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Dataset info ---")
print(df.info())

print("\n--- Missing values per column ---")
print(df.isnull().sum())

print("\n--- Duplicates ---")
print("Number of duplicate rows:", df.duplicated().sum())

target_column = "bank_account"  # Keep this column separate

numeric_cols = df.select_dtypes(include='number').columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

categorical_cols = [col for col in df.select_dtypes(include='object').columns if col != target_column]
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

df = df.drop_duplicates()

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

df.to_csv("financial_inclusion_preprocessed.csv", index=False)
print("Preprocessed CSV saved as 'financial_inclusion_preprocessed.csv'")
