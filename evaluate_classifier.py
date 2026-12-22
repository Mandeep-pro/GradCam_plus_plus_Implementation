
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.models import create_vgg16
from src.dataset import BUSBRADataset


def main():

    device = torch.device("cpu")
    torch.set_num_threads(8)

    # Load test dataset
    test_dataset = BUSBRADataset(
        "data/splits/fold_1_test.csv",
        "data/BUSBRA/Images",
        "data/BUSBRA/Masks"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    # Load selected Weighted VGG16 model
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
    model.to(device)
    model.eval()

    print("Weighted VGG16 loaded successfully!")
    print("Evaluating on test dataset...")
    print("Total test samples:", len(test_dataset))

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for batch in test_loader:

            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            actual_labels.extend(labels.cpu().numpy())
            predicted_labels.extend(predictions.cpu().numpy())

    # Calculate metrics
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

    weighted_f1 = f1_score(
        actual_labels,
        predicted_labels,
        labels=[0, 1, 2, 3],
        average="weighted",
        zero_division=0
    )

    print("\n================================")
    print("FINAL TEST RESULTS - WEIGHTED VGG16")
    print("================================")

    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print(f"Weighted F1 Score: {weighted_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=[0, 1, 2, 3],
            target_names=[
                "BI-RADS 2",
                "BI-RADS 3",
                "BI-RADS 4",
                "BI-RADS 5"
            ],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            actual_labels,
            predicted_labels,
            labels=[0, 1, 2, 3]
        )
    )


if __name__ == "__main__":
    main()
