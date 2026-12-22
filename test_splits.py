
from src.dataset import BUSBRADataset

# Select fold 1
fold = 1

train_dataset = BUSBRADataset(
    csv_file=f"data/splits/fold_{fold}_train.csv",
    image_dir="data/BUSBRA/Images",
    mask_dir="data/BUSBRA/Masks"
)

valid_dataset = BUSBRADataset(
    csv_file=f"data/splits/fold_{fold}_valid.csv",
    image_dir="data/BUSBRA/Images",
    mask_dir="data/BUSBRA/Masks"
)

test_dataset = BUSBRADataset(
    csv_file=f"data/splits/fold_{fold}_test.csv",
    image_dir="data/BUSBRA/Images",
    mask_dir="data/BUSBRA/Masks"
)

print("Fold:", fold)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(valid_dataset))
print("Testing samples:", len(test_dataset))

sample = train_dataset[0]

print("\nSample verification:")
print("Image shape:", sample["image"].shape)
print("Label:", sample["label"])
print("Mask shape:", sample["mask"].shape)
print("Image ID:", sample["id"])

print("\nFold dataset loading successfully!")
