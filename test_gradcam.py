
import torch

from src.model import load_model
from src.gradcam_plus_plus import GradCAMPlusPlus

# Load VGG16
model, target_layer = load_model()

# Initialize Grad-CAM++
gradcam = GradCAMPlusPlus(model, target_layer)

# Create sample input
input_tensor = torch.randn(1, 3, 224, 224)

# Generate heatmap
heatmap, class_index = gradcam.generate(input_tensor)

# Display results
print("Predicted class:", class_index)
print("Heatmap shape:", heatmap.shape)
print("Heatmap minimum:", heatmap.min().item())
print("Heatmap maximum:", heatmap.max().item())
