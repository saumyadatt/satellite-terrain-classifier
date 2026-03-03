import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes=10):
    """
    Load a pretrained ResNet18 model and adapt it for our 10 terrain classes.
    """
    # Load ResNet18 with pretrained ImageNet weights
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze all the existing layers — we don't want to change what it already knows
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final layer with our own for 10 classes
    # ResNet18's final layer outputs 512 features — we map those to 10 classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model

if __name__ == '__main__':
    model = get_model()
    print(model.fc)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")