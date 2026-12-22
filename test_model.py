
import torch
from src.models import create_vgg16

# Create VGG16 model
model = create_vgg16(num_classes=4, pretrained=True)

# Set evaluation mode
model.eval()

# Create dummy input
dummy_input = torch.randn(1, 3, 224, 224)

# Forward pass
with torch.no_grad():
    output = model(dummy_input)

# Display results
print("Model loaded successfully!")
print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Model evaluation mode:", model.training is False)
