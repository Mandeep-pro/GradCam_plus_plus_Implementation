import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

from dataset import BUSBRADataset
from models import create_vgg16


def main():

    device = torch.device("cpu")
    torch.set_num_threads(8)

    checkpoint_path = (
        "outputs/best_vgg16_weighted_augmented_fold1.pth"
    )

    valid_dataset = BUSBRADataset(
        "data/splits/fold_1_valid.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks",
        augment=False
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    # Create the same architecture
    model = create_vgg16(
        num_classes=4,
        pretrained=False
    )

    # Load the best saved weights
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    actual_labels = []
    predicted_labels = []

    # Inference only
    with torch.no_grad():

        for batch in valid_loader:

            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            actual_labels.extend(
                labels.cpu().numpy()
            )

            predicted_labels.extend(
                predictions.cpu().numpy()
            )

    class_names = [
        "BI-RADS 2",
        "BI-RADS 3",
        "BI-RADS 4",
        "BI-RADS 5"
    ]

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    macro_f1 = f1_score(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )

    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3],
        target_names=class_names,
        zero_division=0
    )

    cm = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3]
    )

    print("\nEvaluation Results")
    print("--------------------------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(cm)

    os.makedirs("outputs/evaluation", exist_ok=True)

    # Save evaluation report
    with open(
        "outputs/evaluation/fold1_report.txt", "w"
    ) as file:

        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Macro F1: {macro_f1:.4f}\n\n")
        file.write(report)

    # Save confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("Augmented VGG16 - Fold 1")
    plt.tight_layout()

    plt.savefig(
        "outputs/evaluation/fold1_confusion_matrix.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()