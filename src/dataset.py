import os
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split

from torchvision import transforms


class DogBreedDataset(Dataset):

    def __init__(self, csv_file, images_folder, transform=None):

        self.df = pd.read_csv(csv_file)

        self.images_folder = images_folder

        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        image_name = self.df.iloc[idx]["file_name"]

        image_path = os.path.join(self.images_folder, image_name)

        image = Image.open(image_path).convert("RGB")

        label = self.df.iloc[idx]["label_id"]

        label = int(label) - 1

        if self.transform:

            image = self.transform(image)

        return image, label


# Image preprocessing
transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# Create dataset
dataset = DogBreedDataset(

    csv_file="data/target.csv",

    images_folder="data/images",

    transform=transform
)

print("Total dataset size:", len(dataset))


# Split dataset
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(

    dataset,
    [train_size, val_size, test_size]
)

print("Train size:", len(train_dataset))
print("Validation size:", len(val_dataset))
print("Test size:", len(test_dataset))


# DataLoaders
train_loader = DataLoader(

    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(

    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(

    test_dataset,
    batch_size=32,
    shuffle=False
)


# Test one batch
images, labels = next(iter(train_loader))

print("\nBatch image shape:", images.shape)

print("Batch labels shape:", labels.shape)