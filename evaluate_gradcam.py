
import torch
import numpy as np
import pandas as pd

from src.models import create_vgg16
from src.dataset import BUSBRADataset
from src.gradcam_plus_plus import GradCAMPlusPlus


def calculate_iou(predicted_mask, true_mask):

    intersection = np.logical_and(
        predicted_mask, true_mask
    ).sum()

    union = np.logical_or(
        predicted_mask, true_mask
    ).sum()

    return intersection / (union + 1e-8)


def calculate_dice(predicted_mask, true_mask):

    intersection = np.logical_and(
        predicted_mask, true_mask
    ).sum()

    total = predicted_mask.sum() + true_mask.sum()

    return (2 * intersection) / (total + 1e-8)


def main():

    device = torch.device("cpu")
    torch.set_num_threads(8)

    # Load trained model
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

    print("Model loaded successfully!")

    # Load complete test dataset
    dataset = BUSBRADataset(
        "data/splits/fold_1_test.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks"
    )

    print("Total test images:", len(dataset))

    # Grad-CAM++ target layer
    target_layer = model.features[27]

    gradcam = GradCAMPlusPlus(
        model,
        target_layer
    )

    # Fixed threshold for this evaluation
    threshold = 0.3

    iou_scores = []
    dice_scores = []

    results = []

    num_images = len(dataset)

    # Evaluate all test images
    for index in range(num_images):

        sample = dataset[index]

        image = sample["image"].unsqueeze(0).to(device)
        image.requires_grad_(True)

        true_mask = (
            sample["mask"].squeeze().numpy() >= 0.5
        )

        heatmap, predicted_class = gradcam.generate_heatmap(image)

        heatmap = heatmap.detach().cpu().numpy()

        predicted_mask = heatmap >= threshold

        iou = calculate_iou(
            predicted_mask,
            true_mask
        )

        dice = calculate_dice(
            predicted_mask,
            true_mask
        )

        iou_scores.append(iou)
        dice_scores.append(dice)

        results.append({
            "Image_ID": sample["id"],
            "Actual_Class": int(sample["label"].item()),
            "Predicted_Class": int(predicted_class),
            "IoU": float(iou),
            "Dice": float(dice)
        })

        if (index + 1) % 25 == 0 or index + 1 == num_images:

            print(
                f"Processed {index + 1}/{num_images} images"
            )

    # Final evaluation
    mean_iou = np.mean(iou_scores)
    mean_dice = np.mean(dice_scores)

    zero_overlap = sum(score == 0 for score in iou_scores)

    print("\n========== FINAL RESULTS ==========")

    print("Total Images:", num_images)
    print("Threshold:", threshold)

    print("Mean IoU:", round(mean_iou, 4))
    print("Mean Dice:", round(mean_dice, 4))

    print("Images with zero IoU:", zero_overlap)

    # Save individual results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "outputs/gradcam/evaluation_results.csv",
        index=False
    )

    print(
        "\nDetailed results saved to:"
        " outputs/gradcam/evaluation_results.csv"
    )


if __name__ == "__main__":
    main()
