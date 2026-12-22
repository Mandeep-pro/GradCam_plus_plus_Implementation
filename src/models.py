
import torch.nn as nn
from torchvision import models


def create_vgg16(num_classes=4, pretrained=True):

    weights = (
        models.VGG16_Weights.DEFAULT
        if pretrained else None
    )

    model = models.vgg16(weights=weights)

    # Keep VGG16 layers 0 to 27
    # Remove the problematic final convolution block
    model.features = nn.Sequential(
        *list(model.features.children())[:28]
    )

    # Freeze pretrained convolutional layers
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Global average pooling
    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    # Lightweight classifier
    model.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )

    return model
