import torch

from dataset import BUSBRADataset
from models import create_vgg16


def main():

    torch.set_num_threads(8)
    device = torch.device("cpu")

    # Load validation dataset
    dataset = BUSBRADataset(
        "data/splits/fold_1_valid.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks",
        augment=False
    )

    # Create model architecture
    model = create_vgg16(
        num_classes=4,
        pretrained=False
    )

    # Load trained checkpoint
    model.load_state_dict(
        torch.load(
            "outputs/best_vgg16_weighted_augmented_fold1.pth",
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    # Select a BI-RADS 4 image
    sample = None

    for i in range(len(dataset)):
        if int(dataset.data.iloc[i]["BIRADS"]) == 4:
            sample = dataset[i]
            break

    if sample is None:
        print("No BI-RADS 4 image found.")
        return

    # Prepare input
    image = (
        sample["image"]
        .unsqueeze(0)
        .to(device)
        .requires_grad_(True)
    )

    saved = {}

    # Capture target layer activations
    def hook(module, inputs, output):
        saved["A"] = output

    handle = model.features[27].register_forward_hook(hook)

    try:
        outputs = model(image)
        predicted = outputs.argmax(dim=1).item()

        A = saved["A"]

        G = torch.autograd.grad(
            outputs[0, predicted],
            A
        )[0]

        # Existing simplified weighting formula
        positive_G = G.relu()

        sum_A = A.sum(
            dim=(2, 3),
            keepdim=True
        )

        alpha = 1.0 / (2.0 + sum_A * positive_G)

        weights = (alpha * positive_G).sum(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * A).sum(dim=1).relu()

        # Diagnostic output
        print("Image ID:", sample["id"])
        print("Actual BI-RADS:", sample["label"].item() + 2)
        print("Predicted BI-RADS:", predicted + 2)
        print("Activation shape:", A.shape)

        print(
            "Gradient spatial range:",
            (G.amax((2, 3)) - G.amin((2, 3))).abs().max().item()
        )

        print(
            "Positive gradient fraction:",
            (G > 0).float().mean().item()
        )

        print("CAM minimum:", cam.min().item())
        print("CAM maximum:", cam.max().item())

    finally:
        handle.remove()


if __name__ == "__main__":
    main()