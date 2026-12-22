
import pandas as pd

# Load metadata and cross-validation files
df = pd.read_csv("data/BUSBRA/bus_data.csv")
cv = pd.read_csv("data/BUSBRA/5-fold-cv.csv")

print("\n========== PATHOLOGY DISTRIBUTION ==========")
print(df["Pathology"].value_counts())

print("\n========== BI-RADS DISTRIBUTION ==========")
print(df["BIRADS"].value_counts().sort_index())

print("\n========== NUMBER OF CASES ==========")
print("Unique cases:", df["Case"].nunique())

print("\n========== K-FOLD DISTRIBUTION ==========")
print(cv["kFold"].value_counts().sort_index())

print("\n========== VALIDATION COLUMN DISTRIBUTION ==========")

for column in ["valid_1", "valid_2", "valid_3", "valid_4", "valid_5"]:
    print(f"\n{column}:")
    print(cv[column].value_counts(dropna=False))

print("\n========== CASE-LEVEL FOLD CONSISTENCY ==========")

merged = df[["ID", "Case"]].merge(
    cv[["ID", "kFold"]],
    on="ID"
)

print(
    "Cases with multiple kFold values:",
    (merged.groupby("Case")["kFold"].nunique() > 1).sum()
)

print("\n========== IMAGE/MASK ID EXAMPLES ==========")
print(df["ID"].head(10).tolist())
