
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Select one ultrasound image
image_name = "bus_0001-l.png"
mask_name = "mask_0001-l.png"

image_path = os.path.join(
    "data", "BUSBRA", "Images", image_name
)

mask_path = os.path.join(
    "data", "BUSBRA", "Masks", mask_name
)

# Load original image and mask
image = Image.open(image_path)
mask = Image.open(mask_path)

# Convert to NumPy arrays
image_array = np.array(image)
mask_array = np.array(mask)

# Print image information
print("IMAGE INFORMATION")
print("Mode:", image.mode)
print("Size:", image.size)
print("Shape:", image_array.shape)

print("\nMASK INFORMATION")
print("Mode:", mask.mode)
print("Size:", mask.size)
print("Shape:", mask_array.shape)

print("\nUnique mask pixel values:")
print(np.unique(mask_array))

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image_array, cmap="gray")
axes[0].set_title("Original Ultrasound Image")

axes[1].imshow(mask_array, cmap="gray")
axes[1].set_title("Ground Truth Mask")

axes[2].imshow(image_array, cmap="gray")

# Display mask as a red transparent overlay
if mask_array.ndim == 2:
    axes[2].imshow(
        mask_array > 0,
        cmap="Reds",
        alpha=0.4
    )
else:
    axes[2].imshow(
        np.any(mask_array > 0, axis=2),
        cmap="Reds",
        alpha=0.4
    )

axes[2].set_title("Image + Mask Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
