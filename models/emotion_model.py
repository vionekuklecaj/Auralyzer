import torch.nn as nn
from torchvision import models 

def create_model(num_classes=7):
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = True

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )

    return model
   