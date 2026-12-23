import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset import BUSBRADataset
from models import create_vgg16


def main():

    device = torch.device("cpu")
    torch.set_num_threads(8)

    # Load validation dataset
    dataset = BUSBRADataset(
        "data/splits/fold_1_valid.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks",
        augment=False
    )

    # Load trained model
    model = create_vgg16(
        num_classes=4,
        pretrained=False
    )

    model.load_state_dict(
        torch.load(
            "outputs/best_vgg16_weighted_augmented_fold1.pth",
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    # Store activations and gradients
    activations = {}
    gradients = {}

    def save_gradient(grad):
        gradients["value"] = grad.detach()

    def forward_hook(module, inputs, output):
        activations["value"] = output.detach()
        output.register_hook(save_gradient)

    target_layer = model.features[26]

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    # Select one validation image
    sample = dataset[0]

    image = sample["image"].unsqueeze(0).to(device)

    # Required because convolutional layers are frozen
    image.requires_grad_(True)

    model.zero_grad()

    outputs = model(image)

    predicted_class = outputs.argmax(dim=1).item()
    actual_class = sample["label"].item()

    probabilities = torch.softmax(outputs, dim=1)
    confidence = probabilities[0, predicted_class].item()

    # Backpropagate the predicted class score
    outputs[0, predicted_class].backward()

    A = activations["value"]
    G = gradients["value"]

    # Grad-CAM++ weights
    G2 = G ** 2
    G3 = G ** 3

    sum_A = A.sum(dim=(2, 3), keepdim=True)

    denominator = 2 * G2 + sum_A * G3

    alpha = G2 / (denominator + 1e-8)

    weights = (
        alpha * torch.relu(G)
    ).sum(dim=(2, 3), keepdim=True)

    # Generate class activation map
    cam = (weights * A).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)

    cam = torch.nn.functional.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze().cpu().numpy()

    cam = (cam - cam.min()) / (
        cam.max() - cam.min() + 1e-8
    )

    # Reverse ImageNet normalization
    original = image.detach().cpu().squeeze(0)

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    original = original * std + mean
    original = original.clamp(0, 1)
    original = original.permute(1, 2, 0).numpy()

    mask = sample["mask"].squeeze().numpy()

    # Visualization
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(original)
    axes[0].set_title("Original")

    axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM++")

    axes[2].imshow(original)
    axes[2].imshow(cam, cmap="jet", alpha=0.4,
                   vmin=0, vmax=1)
    axes[2].set_title("Overlay")

    axes[3].imshow(mask, cmap="gray")
    axes[3].set_title("Ground Truth Mask")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Actual: BI-RADS {actual_class + 2} | "
        f"Predicted: BI-RADS {predicted_class + 2} | "
        f"Confidence: {confidence:.2%}"
    )

    plt.tight_layout()

    os.makedirs("outputs/gradcam", exist_ok=True)

    plt.savefig(
        "outputs/gradcam/fold1_gradcam_sample.png",
        dpi=300,
        bbox_inches="tight"
    )

    handle.remove()

    print("Image ID:", sample["id"])
    print("Actual BI-RADS:", actual_class + 2)
    print("Predicted BI-RADS:", predicted_class + 2)
    print(f"Confidence: {confidence:.2%}")
    print("Grad-CAM++ visualization saved!")

    plt.show()


if __name__ == "__main__":
    main()