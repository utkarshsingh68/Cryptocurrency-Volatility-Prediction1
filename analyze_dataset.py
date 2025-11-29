"""
Script to load and analyze the user's dataset
"""
import pandas as pd
import time

# Try multiple times in case file is locked
for attempt in range(3):
    try:
        print(f"Attempt {attempt + 1} to read dataset...")
        df = pd.read_csv('c:/crypto/data/dataset.csv')
        break
    except PermissionError:
        if attempt < 2:
            print("File locked, waiting 2 seconds...")
            time.sleep(2)
        else:
            print("\nFile is locked. Please:")
            print("1. Close Excel or any program that has the file open")
            print("2. Run this script again")
            exit(1)

print("\n" + "=" * 60)
print("DATASET ANALYSIS")
print("=" * 60)

print(f"\nShape: {df.shape}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print(f"\nColumn Names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

print(f"\nData Types:")
print(df.dtypes)

print(f"\nFirst 10 rows:")
print(df.head(10))

print(f"\nBasic Statistics:")
print(df.describe())

print(f"\nMissing Values:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("No missing values!")

print(f"\nDate Range (if date column exists):")
date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
if date_cols:
    for col in date_cols:
        try:
            df[col] = pd.to_datetime(df[col])
            print(f"  {col}: {df[col].min()} to {df[col].max()}")
        except:
            print(f"  {col}: Not a datetime column")

print("\n" + "=" * 60)
print("Analysis complete! File loaded successfully.")
print("=" * 60)
