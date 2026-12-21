
import torch
import torch.nn as nn
from torchvision import models

def load_model():

    # Load pretrained VGG16
    weights = models.VGG16_Weights.DEFAULT

    model = models.vgg16(weights=weights)

    # Set model to evaluation mode
    model.eval()

    # Select the last convolutional layer
    target_layer = model.features[28]

    return model, target_layer