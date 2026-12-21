
import torch

from src.model import load_model
from src.gradcam_plus_plus import GradCAMPlusPlus

# Load VGG16
model, target_layer = load_model()

# Initialize Grad-CAM++
gradcam = GradCAMPlusPlus(model, target_layer)

# Create sample input
input_tensor = torch.randn(1, 3, 224, 224)

# Forward pass
output = model(input_tensor)

# Get predicted class
class_index = output.argmax(dim=1).item()

# Backward pass
model.zero_grad()

score = output[0, class_index]
score.backward()

# Print results
print("Feature maps shape:", gradcam.activations.shape)
print("Gradients shape:", gradcam.gradients.shape)

print("Predicted class index:", class_index)
