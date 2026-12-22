
import pandas as pd

# Load BUS-BRA metadata
df = pd.read_csv("data/BUSBRA/bus_data.csv")

print("\n========== DATASET INFORMATION ==========")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 10 records:")
print(df.head(10).to_string())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\n========== FIVE FOLD CSV ==========")

folds = pd.read_csv("data/BUSBRA/5-fold-cv.csv")

print("Shape:", folds.shape)
print("Columns:", folds.columns.tolist())
print(folds.head(10).to_string())
