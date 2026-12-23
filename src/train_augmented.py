
import os
import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from dataset import BUSBRADataset
from models import create_vgg16


def main():

    # CPU configuration
    device = torch.device("cpu")
    torch.set_num_threads(8)

    batch_size = 8
    epochs = 8
    learning_rate = 0.001

    # Dataset paths
    image_dir = "data/BUSBRA/Images"
    mask_dir = "data/BUSBRA/Masks"

    train_dataset = BUSBRADataset(
    "data/splits/fold_1_train.csv",
    image_dir,
    mask_dir,
    augment=True
)

    valid_dataset = BUSBRADataset(
    "data/splits/fold_1_valid.csv",
    image_dir,
    mask_dir,
    augment=False
)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Calculate class weights from training data only
    labels = [
        train_dataset.label_map[int(value)]
        for value in train_dataset.data["BIRADS"]
    ]

    class_counts = np.bincount(
        labels,
        minlength=4
    )

    class_weights = len(labels) / (
        4.0 * class_counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print("Training class counts:", class_counts)
    print("Class weights:", class_weights.tolist())

    # Load model
    model = create_vgg16(
        num_classes=4,
        pretrained=True
    )

    model = model.to(device)

    # Weighted loss function
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=learning_rate
    )

    os.makedirs("outputs", exist_ok=True)

    best_macro_f1 = -1.0

    checkpoint_path = (
        "outputs/best_vgg16_weighted_augmented_fold1.pth"
    )

    for epoch in range(epochs):

        # Training
        model.train()

        # Keep frozen feature extractor in evaluation mode
        model.features.eval()

        train_loss = 0.0
        train_correct = 0

        for batch in train_loader:

            images = batch["image"].to(device)
            batch_labels = batch["label"].to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                batch_labels
            )

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            train_correct += (
                predictions == batch_labels
            ).sum().item()

        train_loss /= len(train_dataset)

        train_accuracy = (
            train_correct / len(train_dataset)
        )

        # Validation
        model.eval()

        valid_loss = 0.0

        actual_labels = []
        predicted_labels = []

        with torch.no_grad():

            for batch in valid_loader:

                images = batch["image"].to(device)
                batch_labels = batch["label"].to(device)

                outputs = model(images)

                loss = criterion(
                    outputs,
                    batch_labels
                )

                valid_loss += (
                    loss.item() * images.size(0)
                )

                predictions = outputs.argmax(dim=1)

                actual_labels.extend(
                    batch_labels.cpu().numpy()
                )

                predicted_labels.extend(
                    predictions.cpu().numpy()
                )

        valid_loss /= len(valid_dataset)

        valid_accuracy = np.mean(
            np.array(actual_labels) ==
            np.array(predicted_labels)
        )

        valid_macro_f1 = f1_score(
            actual_labels,
            predicted_labels,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Validation Loss: {valid_loss:.4f}")
        print(f"Validation Accuracy: {valid_accuracy:.4f}")
        print(f"Validation Macro F1: {valid_macro_f1:.4f}")

        # Save model with best validation macro F1
        if valid_macro_f1 > best_macro_f1:

            best_macro_f1 = valid_macro_f1

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print("Best weighted model saved!")

    print("\nWeighted training completed!")

    print(
        f"Best Validation Macro F1: "
        f"{best_macro_f1:.4f}"
    )

    print("Checkpoint:", checkpoint_path)


if __name__ == "__main__":
    main()
