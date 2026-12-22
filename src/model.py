
import torch.nn as nn
from torchvision import models


def create_vgg16(num_classes=4, pretrained=True):

    weights = (
        models.VGG16_Weights.DEFAULT
        if pretrained else None
    )

    model = models.vgg16(weights=weights)

    # Freeze convolutional feature extractor
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Replace large original classifier
    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    model.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )

    return model
