import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load validation split
data = pd.read_csv("data/splits/fold_1_valid.csv")

image_dir = "data/BUSBRA/Images"
mask_dir = "data/BUSBRA/Masks"
output_dir = "outputs/mask_verification"

os.makedirs(output_dir, exist_ok=True)

for birads in [2, 3, 4, 5]:

    samples = data[data["BIRADS"] == birads]

    if samples.empty:
        continue

    row = samples.iloc[0]
    image_id = str(row["ID"])

    image_path = os.path.join(
        image_dir, f"{image_id}.png"
    )

    mask_path = os.path.join(
        mask_dir,
        f"mask_{image_id.replace('bus_', '')}.png"
    )

    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print(f"Missing image or mask: {image_id}")
        continue

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    # Match mask dimensions to the original image
    mask = mask.resize(image.size, Image.Resampling.NEAREST)

    image = np.array(image)
    mask = np.array(mask)

    binary_mask = (mask > 0).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original Ultrasound")

    axes[1].imshow(binary_mask, cmap="gray")
    axes[1].set_title("Ground Truth Mask")

    axes[2].imshow(image)
    axes[2].imshow(
        binary_mask,
        cmap="Reds",
        alpha=0.4,
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    # Hide the background of the overlay
    axes[2].clear()
    axes[2].imshow(image)
    overlay = np.ma.masked_where(binary_mask == 0, binary_mask)
    axes[2].imshow(overlay, cmap="Reds", alpha=0.4, vmin=0, vmax=1)
    axes[2].set_title("Lesion Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"BI-RADS {birads} | {image_id}")
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"birads_{birads}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {save_path}")