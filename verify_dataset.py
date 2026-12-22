
import os
import pandas as pd
from PIL import Image
import numpy as np

IMAGE_DIR = "data/BUSBRA/Images"
MASK_DIR = "data/BUSBRA/Masks"

df = pd.read_csv("data/BUSBRA/bus_data.csv")

missing_masks = []
dimension_mismatches = []

print("Checking image-mask correspondence...\n")

for image_id in df["ID"]:

    image_name = image_id + ".png"
    mask_name = "mask_" + image_id.replace("bus_", "") + ".png"

    image_path = os.path.join(IMAGE_DIR, image_name)
    mask_path = os.path.join(MASK_DIR, mask_name)

    if not os.path.exists(image_path):
        print("Missing image:", image_name)
        continue

    if not os.path.exists(mask_path):
        missing_masks.append(mask_name)
        continue

    with Image.open(image_path) as image, Image.open(mask_path) as mask:

        if image.size != mask.size:
            dimension_mismatches.append(image_id)

print("Total records:", len(df))
print("Missing masks:", len(missing_masks))
print("Dimension mismatches:", len(dimension_mismatches))

print("\nDataset verification completed!")
