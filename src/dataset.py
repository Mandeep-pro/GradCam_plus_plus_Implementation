import os
import random
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF


class BUSBRADataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_dir,
        mask_dir,
        augment=False
    ):

        self.data = pd.read_csv(csv_file)

        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.augment = augment

        self.label_map = {
            2: 0,
            3: 1,
            4: 2,
            5: 3
        }

        self.color_jitter = transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        )

        self.image_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]
        image_id = row["ID"]

        image_name = image_id + ".png"

        mask_name = (
            "mask_"
            + image_id.replace("bus_", "")
            + ".png"
        )

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        mask_path = os.path.join(
            self.mask_dir,
            mask_name
        )

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Resize image and mask
        image = TF.resize(
            image,
            (224, 224),
            interpolation=InterpolationMode.BILINEAR
        )

        mask = TF.resize(
            mask,
            (224, 224),
            interpolation=InterpolationMode.NEAREST
        )

        # Training-only augmentation
        if self.augment:

            # Horizontal flip: 50% probability
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            # Same rotation angle for image and mask
            angle = random.uniform(-10, 10)

            image = TF.rotate(
                image,
                angle,
                interpolation=InterpolationMode.BILINEAR
            )

            mask = TF.rotate(
                mask,
                angle,
                interpolation=InterpolationMode.NEAREST
            )

            # Brightness and contrast: image only
            image = self.color_jitter(image)

        # Convert image to normalized tensor
        image = self.image_transform(image)

        # Convert mask to binary tensor
        mask = TF.pil_to_tensor(mask).float() / 255.0
        mask = (mask > 0.5).float()

        # BI-RADS label
        label = self.label_map[int(row["BIRADS"])]
        label = torch.tensor(label, dtype=torch.long)

        return {
            "image": image,
            "label": label,
            "mask": mask,
            "id": image_id,
            "case": row["Case"]
        }