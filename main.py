
import torch

from PIL import Image
from torchvision import models

from src.model import load_model
from src.gradcam_plus_plus import GradCAMPlusPlus
from src.visualize import visualize_heatmap


# Load pretrained VGG16
model, target_layer = load_model()

# Get preprocessing and ImageNet labels
weights = models.VGG16_Weights.DEFAULT
preprocess = weights.transforms()
categories = weights.meta["categories"]

# Load image
image_path = "data/sample.jpg"

image = Image.open(image_path).convert("RGB")

# Preprocess image
input_tensor = preprocess(image).unsqueeze(0)

# Initialize Grad-CAM++
gradcam = GradCAMPlusPlus(model, target_layer)

# Generate heatmap
heatmap, class_index = gradcam.generate(input_tensor)

# Get predicted label
predicted_class = categories[class_index]

print("Predicted class:", predicted_class)

# Convert original image to NumPy
image_np = __import__("numpy").array(image)

# Visualize results
visualize_heatmap(image_np, heatmap)

probabilities = torch.softmax(
    model(input_tensor), dim=1
)

top5_prob, top5_indices = torch.topk(
    probabilities, 5
)

print("\nTop 5 Predictions:")

for prob, index in zip(top5_prob[0], top5_indices[0]):
    print(
        categories[index.item()],
        f"{prob.item() * 100:.2f}%"
    )