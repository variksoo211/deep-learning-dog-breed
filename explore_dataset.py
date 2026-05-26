import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import os

# Load CSV
df = pd.read_csv("data/target.csv")

# Basic info
print(df.head())

print("\nNumber of images:")
print(len(df))

print("\nNumber of classes:")
print(df["label_name"].nunique())

# Class distribution
class_counts = df["label_name"].value_counts()

print("\nClass distribution:")
print(class_counts)

# Plot distribution
plt.figure(figsize=(12,6))
class_counts.plot(kind='bar')

plt.title("Number of Images per Class")
plt.xlabel("Dog Breed")
plt.ylabel("Count")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Show sample images
images_folder = "data/images"

plt.figure(figsize=(12,12))

for i in range(9):

    image_name = df.iloc[i]["file_name"]

    image_path = os.path.join(images_folder, image_name)

    image = Image.open(image_path)

    label = df.iloc[i]["label_name"]

    plt.subplot(3,3,i+1)

    plt.imshow(image)

    plt.title(label)

    plt.axis("off")

plt.tight_layout()
plt.show()