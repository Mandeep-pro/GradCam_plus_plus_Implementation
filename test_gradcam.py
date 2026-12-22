
import torch
import matplotlib.pyplot as plt
import os

from PIL import Image

from src.models import create_vgg16
from src.dataset import BUSBRADataset
from src.gradcam_plus_plus import GradCAMPlusPlus


def main():

    device = torch.device("cpu")
    torch.set_num_threads(8)

    # Load trained Weighted VGG16 model
    model = create_vgg16(
        num_classes=4,
        pretrained=False
    )

    checkpoint = torch.load(
        "outputs/best_vgg16_weighted_fold1.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    print("Weighted VGG16 model loaded successfully!")

    # Load test dataset
    test_dataset = BUSBRADataset(
        "data/splits/fold_1_test.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks"
    )

    # Select an image
    sample = test_dataset[0]

    image = sample["image"].unsqueeze(0).to(device)
    image.requires_grad_(True)

    image_id = sample["id"]
    true_label = sample["label"].item()
    mask = sample["mask"].squeeze().numpy()

    # Load original ultrasound image
    original_image = Image.open(
        f"data/BUSBRA/Images/{image_id}.png"
    ).convert("RGB")

    # Grad-CAM++ target layer
    target_layer = model.features[27]

    gradcam = GradCAMPlusPlus(
        model,
        target_layer
    )

    # Generate heatmap for predicted class
    predicted_heatmap, predicted_class = (
        gradcam.generate_heatmap(image)
    )

    predicted_heatmap = predicted_heatmap.detach().cpu().numpy()

    # Generate heatmap for actual class
    actual_heatmap, _ = gradcam.generate_heatmap(
        image,
        class_idx=true_label
    )

    actual_heatmap = actual_heatmap.detach().cpu().numpy()

    # Convert class indices to BI-RADS categories
    birads_map = {
        0: 2,
        1: 3,
        2: 4,
        3: 5
    }

    actual_birads = birads_map[true_label]
    predicted_birads = birads_map[predicted_class]

    print("Image ID:", image_id)
    print("Actual BI-RADS:", actual_birads)
    print("Predicted BI-RADS:", predicted_birads)

    # Create six-panel visualization
    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 10)
    )

    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title("Original Ultrasound")

    axes[0, 1].imshow(mask, cmap="gray")
    axes[0, 1].set_title("Ground Truth Mask")

    axes[0, 2].imshow(
        predicted_heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[0, 2].set_title(
        f"Predicted Class Heatmap (BI-RADS {predicted_birads})"
    )

    axes[1, 0].imshow(original_image)
    axes[1, 0].imshow(
        predicted_heatmap,
        cmap="jet",
        alpha=0.5,
        vmin=0,
        vmax=1
    )
    axes[1, 0].set_title("Predicted Class Overlay")

    axes[1, 1].imshow(
        actual_heatmap,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[1, 1].set_title(
        f"Actual Class Heatmap (BI-RADS {actual_birads})"
    )

    axes[1, 2].imshow(original_image)
    axes[1, 2].imshow(
        actual_heatmap,
        cmap="jet",
        alpha=0.5,
        vmin=0,
        vmax=1
    )
    axes[1, 2].set_title("Actual Class Overlay")

    for axis in axes.flat:
        axis.axis("off")

    fig.suptitle(
        f"Grad-CAM++ Comparison | Actual: BI-RADS {actual_birads} "
        f"| Predicted: BI-RADS {predicted_birads}",
        fontsize=15
    )

    plt.tight_layout()

    # Save visualization
    os.makedirs("outputs/gradcam", exist_ok=True)

    save_path = (
        f"outputs/gradcam/{image_id}_class_comparison.png"
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("Visualization saved at:", save_path)


if __name__ == "__main__":
    main()
