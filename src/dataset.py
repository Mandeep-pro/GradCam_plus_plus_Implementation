
import os
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF


class BUSBRADataset(Dataset):

    def __init__(self, csv_file, image_dir, mask_dir):

        self.data = pd.read_csv(csv_file)

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        # BI-RADS classification: four classes
        self.label_map = {
            2: 0,
            3: 1,
            4: 2,
            5: 3
        }

        # Image preprocessing for VGG16
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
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
            "mask_" +
            image_id.replace("bus_", "") +
            ".png"
        )

        image_path = os.path.join(
            self.image_dir, image_name
        )

        mask_path = os.path.join(
            self.mask_dir, mask_name
        )

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.image_transform(image)

        mask = TF.resize(
            mask,
            (224, 224),
            interpolation=InterpolationMode.NEAREST
        )

        mask = TF.pil_to_tensor(mask).float() / 255.0
        mask = (mask > 0.5).float()

        # Convert BI-RADS category into numerical label
        label = self.label_map[int(row["BIRADS"])]

        label = torch.tensor(label, dtype=torch.long)

        return {
            "image": image,
            "label": label,
            "mask": mask,
            "id": image_id,
            "case": row["Case"]
        }
