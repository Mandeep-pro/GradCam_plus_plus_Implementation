
from src.model import load_model

model, target_layer = load_model()

print("VGG16 loaded successfully!")

print("Target layer:")
print(target_layer)

print("Model evaluation mode:", not model.training)