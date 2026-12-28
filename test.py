import sys
import torch

from PIL import Image
from torchvision import transforms

from model import load_model


def predict_image(image_path):

    model, class_names, device, image_size, mean, std = load_model()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    image = Image.open(image_path).convert("RGB")

    image = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():

        outputs = model(image)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = class_names[predicted.item()]

    print("\nPlant Disease Prediction")
    print("-----------------------")
    print("Predicted Class:", predicted_class)
    print(f"Confidence: {confidence.item() * 100:.2f}%")


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python test.py <image_path>")
    else:
        predict_image(sys.argv[1])