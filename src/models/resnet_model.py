import torch
import torch.nn as nn

from torchvision import models


class ResNetTransfer(nn.Module):

    def __init__(self, num_classes=25):

        super(ResNetTransfer, self).__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Freeze feature extractor
        for param in self.model.parameters():

            param.requires_grad = False

        # Replace final layer
        in_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(

            nn.Linear(in_features, 256),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes)

        )

    def forward(self, x):

        return self.model(x)


# Test
if __name__ == "__main__":

    model = ResNetTransfer(num_classes=25)

    x = torch.randn(32, 3, 224, 224)

    output = model(x)

    print("Output shape:", output.shape)