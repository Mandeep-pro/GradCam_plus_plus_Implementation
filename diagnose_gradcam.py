
import torch
import numpy as np

from src.models import create_vgg16
from src.dataset import BUSBRADataset
from src.gradcam_plus_plus import GradCAMPlusPlus


def main():

    device = torch.device("cpu")

    model = create_vgg16(
        num_classes=4,
        pretrained=False
    )

    checkpoint = torch.load(
        "outputs/best_vgg16_fold1.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    dataset = BUSBRADataset(
        "data/splits/fold_1_test.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks"
    )

    # Check VGG16 feature layers
    print("\nChecking VGG16 feature layers:")

    sample = dataset[0]
    test_image = sample["image"].unsqueeze(0)

    with torch.no_grad():

        x = test_image

        for i in range(31):

            x = model.features[i](x)

            if i in [26, 27, 28, 29, 30]:

                print(
                    f"Layer {i}: "
                    f"Min = {x.min().item():.6f}, "
                    f"Max = {x.max().item():.6f}, "
                    f"Mean = {x.mean().item():.6f}"
                )

    # Initialize Grad-CAM++
    gradcam = GradCAMPlusPlus(
        model,
        model.features[29]
    )

    for index in range(3):

        sample = dataset[index]

        image = sample["image"].unsqueeze(0)
        image.requires_grad_(True)

        heatmap, predicted_class = gradcam.generate_heatmap(image)

        print("\nImage:", sample["id"])

        print("Activation min:", gradcam.activations.min().item())
        print("Activation max:", gradcam.activations.max().item())

        print("Gradient min:", gradcam.gradients.min().item())
        print("Gradient max:", gradcam.gradients.max().item())

        print("Heatmap max:", heatmap.max().item())
        print("Predicted class:", predicted_class)


if __name__ == "__main__":
    main()
