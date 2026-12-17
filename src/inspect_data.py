
import pandas as pd

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

print("\n========== DATASET OVERVIEW ==========")

print("\nShape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five observations:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nFailure distribution:")
print(df["Machine failure"].value_counts())

print("\nFailure percentages:")
print(df["Machine failure"].value_counts(normalize=True) * 100)
