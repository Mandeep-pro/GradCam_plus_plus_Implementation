
from src.dataset import BUSBRADataset

dataset = BUSBRADataset(
    csv_file="data/BUSBRA/bus_data.csv",
    image_dir="data/BUSBRA/Images",
    mask_dir="data/BUSBRA/Masks"
)

print("Total samples:", len(dataset))

sample = dataset[0]

print("\nImage shape:", sample["image"].shape)
print("Label:", sample["label"])
print("Mask shape:", sample["mask"].shape)
print("Image ID:", sample["id"])
print("Case:", sample["case"])

print("\nDataset loader working successfully!")
