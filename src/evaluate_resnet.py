import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from src.dataset import test_loader
from src.models.resnet_model import ResNetTransfer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = ResNetTransfer(num_classes=25)
model.load_state_dict(torch.load("src/models/best_resnet_model.pth", map_location=device))
model.to(device)
model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

accuracy = accuracy_score(all_labels, all_predictions)
f1_macro = f1_score(all_labels, all_predictions, average="macro")
f1_weighted = f1_score(all_labels, all_predictions, average="weighted")

print("\nTest Results")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1-score: {f1_macro:.4f}")
print(f"Weighted F1-score: {f1_weighted:.4f}")

print("\nClassification Report:")
print(classification_report(all_labels, all_predictions))

cm = confusion_matrix(all_labels, all_predictions)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(xticks_rotation=90)

plt.title("Confusion Matrix - ResNet18")
plt.tight_layout()
plt.savefig("results/resnet_confusion_matrix.png", dpi=300)
plt.show()