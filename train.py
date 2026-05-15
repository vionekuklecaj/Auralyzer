import torch
import torch.nn as nn
import torch.optim as optim

from models.emotion_model import create_model
from utils.dataloader import get_dataloaders


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

train_loader, test_loader, class_names = get_dataloaders()

model = create_model(num_classes=len(class_names))
model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.0001)

epochs = 20

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    print(f"Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss:.4f}")

torch.save(model.state_dict(), "saved_models/emotion_model.pth")

print("Model saved successfully!")