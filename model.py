import torch
import torch.nn as nn
from torchvision import models


def load_model(model_path="best_real_resnet18.pth"):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)
    model.eval()

    image_size = checkpoint["image_size"]
    mean = checkpoint["normalization_mean"]
    std = checkpoint["normalization_std"]

    return model, class_names, device, image_size, mean, std