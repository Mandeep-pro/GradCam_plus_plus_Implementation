
import torch
from torch.utils.data import DataLoader

from src.dataset import BUSBRADataset

# Load fold 1 training dataset
train_dataset = BUSBRADataset(
    csv_file="data/splits/fold_1_train.csv",
    image_dir="data/BUSBRA/Images",
    mask_dir="data/BUSBRA/Masks"
)

# Create DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

# Get one batch
batch = next(iter(train_loader))

print("Images shape:", batch["image"].shape)
print("Labels shape:", batch["label"].shape)
print("Masks shape:", batch["mask"].shape)

print("Labels:", batch["label"])
print("Image IDs:", batch["id"])

print("\nDataLoader working successfully!")
