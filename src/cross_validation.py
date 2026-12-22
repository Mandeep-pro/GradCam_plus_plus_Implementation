
import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Load metadata
data = pd.read_csv("data/BUSBRA/bus_data.csv")

X = data["ID"]
y = data["BIRADS"]
groups = data["Case"]

# Create output directory
output_dir = "data/splits"
os.makedirs(output_dir, exist_ok=True)

# Five-fold patient-level cross-validation
skf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

all_test_ids = []

for fold, (train_val_idx, test_idx) in enumerate(
    skf.split(X, y, groups),
    start=1
):

    train_val = data.iloc[train_val_idx].copy()
    test = data.iloc[test_idx].copy()

    # Separate training and validation
    inner_skf = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=fold
    )

    inner_train_idx, valid_idx = next(
        inner_skf.split(
            train_val["ID"],
            train_val["BIRADS"],
            train_val["Case"]
        )
    )

    train = train_val.iloc[inner_train_idx].copy()
    valid = train_val.iloc[valid_idx].copy()

    # Verify patient separation
    train_cases = set(train["Case"])
    valid_cases = set(valid["Case"])
    test_cases = set(test["Case"])

    assert train_cases.isdisjoint(valid_cases)
    assert train_cases.isdisjoint(test_cases)
    assert valid_cases.isdisjoint(test_cases)

    # Save each partition
    train.to_csv(
        f"{output_dir}/fold_{fold}_train.csv",
        index=False
    )

    valid.to_csv(
        f"{output_dir}/fold_{fold}_valid.csv",
        index=False
    )

    test.to_csv(
        f"{output_dir}/fold_{fold}_test.csv",
        index=False
    )

    all_test_ids.extend(test["ID"].tolist())

    print(f"Fold {fold} saved successfully.")

# Verify every image appears in exactly one test fold
assert len(all_test_ids) == len(data)
assert len(set(all_test_ids)) == len(data)

print("\nAll five folds saved successfully!")
print("Total test images across folds:", len(all_test_ids))
print("Unique test images:", len(set(all_test_ids)))
print("Patient leakage: None")
