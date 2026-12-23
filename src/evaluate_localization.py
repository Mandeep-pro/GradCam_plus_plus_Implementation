import os
import torch
import torch.nn.functional as F
import pandas as pd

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

    results = []

    try:

        for index in range(len(dataset)):

            sample = dataset[index]

            image = (
                sample["image"]
                .unsqueeze(0)
                .to(device)
                .requires_grad_(True)
            )

            actual = sample["label"].item()

            model.zero_grad()

            outputs = model(image)

            predicted = outputs.argmax(dim=1).item()

            outputs[0, predicted].backward()

            A = activations["value"]
            G = gradients["value"]

            # Positive-gradient Grad-CAM++ formulation
            positive_G = torch.relu(G)

            sum_A = A.sum(
                dim=(2, 3),
                keepdim=True
            )

            alpha = 1.0 / (
                2.0 + sum_A * positive_G
            )

            weights = (
                alpha * positive_G
            ).sum(dim=(2, 3), keepdim=True)

            cam = torch.relu(
                (weights * A).sum(
                    dim=1,
                    keepdim=True
                )
            )

            cam = F.interpolate(
                cam,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

            cam = cam.squeeze().cpu()

            # Normalize heatmap
            cam = cam - cam.min()
            maximum = cam.max().item()

            mask = sample["mask"].squeeze().cpu()

            # Exclude empty heatmaps from localization metrics
            if maximum <= 0 or mask.sum().item() == 0:

                results.append({
                    "ID": sample["id"],
                    "actual": actual + 2,
                    "predicted": predicted + 2,
                    "valid": False
                })

                continue

            cam = cam / maximum

            # Pointing game
            peak_index = cam.argmax().item()

            peak_y = peak_index // cam.shape[1]
            peak_x = peak_index % cam.shape[1]

            pointing_hit = mask[
                peak_y, peak_x
            ].item()

            # Fraction of heatmap energy inside lesion
            energy_inside = (
                (cam * mask).sum() / cam.sum()
            ).item()

            mask_area = mask.mean().item()

            results.append({
                "ID": sample["id"],
                "actual": actual + 2,
                "predicted": predicted + 2,
                "valid": True,
                "pointing_hit": pointing_hit,
                "energy_inside": energy_inside,
                "mask_area": mask_area
            })

            if (index + 1) % 25 == 0:
                print(
                    f"Processed {index + 1}/"
                    f"{len(dataset)} images"
                )

    finally:
        handle.remove()

    df = pd.DataFrame(results)

    os.makedirs(
        "outputs/evaluation",
        exist_ok=True
    )

    df.to_csv(
        "outputs/evaluation/fold1_localization.csv",
        index=False
    )

    valid = df[df["valid"] == True]

    print("\nLocalization Evaluation")
    print("-----------------------")

    print("Total images:", len(df))
    print("Valid images:", len(valid))
    print("Excluded images:", len(df) - len(valid))

    if len(valid) == 0:
        print("No valid localization maps.")
        return

    print(
        f"Pointing game accuracy: "
        f"{valid['pointing_hit'].mean():.2%}"
    )

    print(
        f"Mean energy inside mask: "
        f"{valid['energy_inside'].mean():.2%}"
    )

    print(
        f"Mean mask area: "
        f"{valid['mask_area'].mean():.2%}"
    )

    print("\nClass-wise results:")

    print(
        valid.groupby("actual")[
            ["pointing_hit", "energy_inside", "mask_area"]
        ].mean()
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    main()