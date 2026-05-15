import sys
import torch
from PIL import Image
from torchvision import transforms

from models.emotion_model import create_model


music_recommendations = {
    "angry": [
        "Intro III - NF",
        "Duality - Slipknot",
        "Lose Yourself - Eminem"
    ],
    "disgust": [
        "bad guy - Billie Eilish",
        "Toxic - Britney Spears",
        "Seven Nation Army - The White Stripes"
    ],
    "fear": [
        "Fix You - Coldplay",
        "Lovely - Billie Eilish",
        "The Night We Met - Lord Huron"
    ],
    "happy": [
        "Riptide - Vance Joy",
        "Levitating - Dua Lipa",
        "Sun is shining - Bob Marley"
    ],
    "neutral": [
        "Sunflower - Post Malone",
        "Yellow - Coldplay",
        "Ocean Eyes - Billie Eilish"
    ],
    "sad": [
        "Someone Like You - Adele",
        "Let Her Go - Passenger",
        "All I Want - Kodaline"
    ],
    "surprise": [
        "Blinding Lights - The Weeknd",
        "Starboy - The Weeknd",
        "Wake Me Up - Avicii"
    ]
}


class_names = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])


def predict_image(image_path):
    model = create_model(num_classes=len(class_names))
    model.load_state_dict(torch.load("saved_models/emotion_model.pth", weights_only=True))
    model = model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    emotion = class_names[predicted.item()]
    confidence = confidence.item() * 100


    return emotion, confidence


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py image_path")
        sys.exit()

    image_path = sys.argv[1]

    emotion, confidence = predict_image(image_path)

    print(f"\nDetected Emotion: {emotion}")
    print(f"Confidence: {confidence:.2f}%")

    print("\nRecommended Songs:")
    for song in music_recommendations[emotion]:
        print(f"- {song}")