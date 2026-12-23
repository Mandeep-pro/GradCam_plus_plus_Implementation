import os
import torch
import matplotlib.pyplot as plt

from dataset import BUSBRADataset
from models import create_vgg16


def main():

    device = torch.device("cpu")
    torch.set_num_threads(8)

    dataset = BUSBRADataset(
        "data/splits/fold_1_valid.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks",
        augment=False
    )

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

    os.makedirs("outputs/gradcam", exist_ok=True)

    activations = {}
    gradients = {}

    def save_gradient(grad):
        gradients["value"] = grad.detach().clone()

    def forward_hook(module, inputs, output):
        activations["value"] = output.detach().clone()
        output.register_hook(save_gradient)

    target_layer = model.features[27]

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    # Track one correct and one incorrect example per class
    selected = set()

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    try:

        for index in range(len(dataset)):

            if len(selected) == 8:
                break

            sample = dataset[index]

            image = sample["image"].unsqueeze(0).to(device)
            actual = sample["label"].item()

            # First check prediction without gradients
            handle.remove()

            with torch.no_grad():
                outputs = model(image)
                predicted = outputs.argmax(dim=1).item()

            handle = target_layer.register_forward_hook(
                forward_hook
            )

            result = (
                "correct" if actual == predicted
                else "incorrect"
            )

            key = (actual, result)

            if key in selected:
                continue

            # Generate Grad-CAM++ for this example
            image.requires_grad_(True)
            model.zero_grad()

            outputs = model(image)

            confidence = torch.softmax(
                outputs, dim=1
            )[0, predicted].item()

            outputs[0, predicted].backward()

            A = activations["value"]
            G = gradients["value"]

            # Grad-CAM++ gradient-power formulation
            # Algebraically simplified for positive gradients
            positive_G = torch.relu(G)

            sum_A = A.sum(
                dim=(2, 3), keepdim=True
            )

            alpha = 1.0 / (
                2.0 + sum_A * positive_G
            )

            weights = (
                alpha * positive_G
            ).sum(dim=(2, 3), keepdim=True)

            cam = (weights * A).sum(
                dim=1, keepdim=True
            )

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

            # Reverse normalization
            original = image.detach().cpu().squeeze(0)
            original = (original * std + mean).clamp(0, 1)
            original = original.permute(1, 2, 0).numpy()

            mask = sample["mask"].squeeze().numpy()

            # Visualization
            fig, axes = plt.subplots(
                1, 4, figsize=(16, 4)
            )

            axes[0].imshow(original)
            axes[0].set_title("Original")

            axes[1].imshow(
                cam, cmap="jet", vmin=0, vmax=1
            )
            axes[1].set_title("Grad-CAM++")

            axes[2].imshow(original)
            axes[2].imshow(
                cam, cmap="jet", alpha=0.4,
                vmin=0, vmax=1
            )
            axes[2].set_title("Overlay")

            axes[3].imshow(mask, cmap="gray")
            axes[3].set_title("Ground Truth Mask")

            for ax in axes:
                ax.axis("off")

            fig.suptitle(
                f"Actual: BI-RADS {actual + 2} | "
                f"Predicted: BI-RADS {predicted + 2} | "
                f"Confidence: {confidence:.2%}"
            )

            fig.tight_layout(rect=[0, 0, 1, 0.92])

            filename = (
                f"outputs/gradcam/"
                f"birads{actual + 2}_{result}.png"
            )

            fig.savefig(
                filename,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

            selected.add(key)

            print(
                f"Saved: {filename} | "
                f"Predicted: {predicted + 2}"
            )

    finally:
        handle.remove()

    print(f"\nGenerated {len(selected)}/8 visualizations.")


if __name__ == "__main__":
    main()