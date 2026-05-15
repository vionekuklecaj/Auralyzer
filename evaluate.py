import torch
from sklearn.metrics import accuracy_score, classification_report
from models.emotion_model import create_model
from utils.dataloader import get_dataloaders


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, test_loader, class_names = get_dataloaders()

model = create_model(num_classes=len(class_names))

model.load_state_dict(torch.load("saved_models/emotion_model.pth", weights_only=True))

model = model.to(device)

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = accuracy_score(all_labels, all_preds)

print(f"\nAccuracy: {accuracy:.4f}\n")

print(classification_report(all_labels, all_preds, target_names=class_names))