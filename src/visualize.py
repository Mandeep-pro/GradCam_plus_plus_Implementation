
import cv2
import numpy as np
import matplotlib.pyplot as plt


def visualize_heatmap(image, heatmap):

    # Convert heatmap to NumPy
    heatmap = heatmap.squeeze().cpu().numpy()

    # Resize heatmap to original image size
    heatmap = cv2.resize(
        heatmap,
        (image.shape[1], image.shape[0])
    )

    # Convert heatmap to 0-255
    heatmap = np.uint8(255 * heatmap)

    # Apply colour map
    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # Convert BGR to RGB
    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Overlay heatmap on original image
    overlay = cv2.addWeighted(
        image, 0.6,
        heatmap, 0.4,
        0
    )

    # Display results
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap)
    plt.title("Grad-CAM++ Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig("outputs/gradcam_result.png")
    plt.show()
