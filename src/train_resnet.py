import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

from src.dataset import train_loader, val_loader
from src.models.resnet_model import ResNetTransfer


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


# Model
model = ResNetTransfer(num_classes=25)

model.to(device)


# Loss function
criterion = nn.CrossEntropyLoss()


# Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)


# Training parameters
num_epochs = 5

best_val_accuracy = 0.0


# Lists for plotting
train_losses = []

train_accuracies = []

val_accuracies = []


# Training loop
for epoch in range(num_epochs):

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total

    avg_loss = running_loss / len(train_loader)

    # ---------------- VALIDATION ----------------

    model.eval()

    val_correct = 0

    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)

            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total

    # Save values
    train_losses.append(avg_loss)

    train_accuracies.append(train_accuracy)

    val_accuracies.append(val_accuracy)

    # Save best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "src/models/best_resnet_model.pth"
        )

    # Print results
    print(f"\nEpoch [{epoch+1}/{num_epochs}]")

    print(f"Loss: {avg_loss:.4f}")

    print(f"Training Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

print("\nTraining completed.")

print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")


# ---------------- PLOTS ----------------

epochs = range(1, num_epochs + 1)

# Loss curve
plt.figure(figsize=(8, 5))

plt.plot(epochs, train_losses, marker='o')

plt.title("Training Loss Curve")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.savefig("results/loss_curve.png", dpi=300)

plt.show()


# Accuracy curve
plt.figure(figsize=(8, 5))

plt.plot(epochs, train_accuracies, marker='o', label="Training Accuracy")

plt.plot(epochs, val_accuracies, marker='o', label="Validation Accuracy")

plt.title("Training and Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.legend()

plt.grid(True)

plt.savefig("results/accuracy_curve.png", dpi=300)

plt.show()