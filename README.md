![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

# Fine-Grained Dog Breed Classification using Deep Learning
 
## Project Overview

This project focuses on fine-grained image classification using Deep Learning techniques.  
The objective is to classify dog images into 25 different dog breed categories using Convolutional Neural Networks and Transfer Learning approaches.

The project was developed for the course:

- Deep Learning - Applicazioni a Biologia e Medicina
- Deep Learning - Applicazioni a Finanza e Diritto

University of Urbino Carlo Bo  
Academic Year 2025/2026

Student: Youssef Aidi  
Professors: Prof. Sara Montagna, Dr. Christel Sirocchi

---

## Dataset Description

The dataset contains:

- 4978 dog images
- 25 dog breed classes
- CSV annotation file containing image labels

The task is a fine-grained multi-class classification problem.

The dataset presents:

- high intra-class variability
- strong visual similarity between breeds
- variations in pose, lighting conditions, scale, and background

---

## Project Objectives

The project aims to:

- explore and analyse the dataset
- preprocess and augment image data
- implement and compare multiple deep learning architectures
- evaluate model performance using different metrics
- analyse the impact of transfer learning and hyperparameters

---

## Implemented Architectures

### 1. Baseline CNN

A Convolutional Neural Network implemented from scratch using:

- convolutional layers
- ReLU activations
- max pooling
- dropout regularization
- fully connected layers

### 2. ResNet18 Transfer Learning

A pretrained ResNet18 model using ImageNet weights.

The final classifier was replaced and fine-tuned for the 25 dog breed classes.

Transfer learning was used to:

- improve generalization
- accelerate convergence
- achieve higher classification accuracy

---

## Project Structure

```text
deep-learning-dog-breed/
│
├── data/
├── figures/
├── report/
├── results/
│
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── train.py
│   ├── train_resnet.py
│   ├── train_resnet_lr0001.py
│   ├── evaluate_resnet.py
│   │
│   └── models/
│       ├── __init__.py
│       ├── cnn_model.py
│       ├── resnet_model.py
│       ├── best_cnn_model.pth
│       └── best_resnet_model.pth
│
├── requirements.txt
├── README.md
└── main.tex
````

---

## Installation

### Clone repository

```bash
git clone <repository_link>
cd deep-learning-dog-breed
```

### Create virtual environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### Linux / MacOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Training

### Train baseline CNN

```bash
python -m src.train
```

### Train ResNet18 transfer learning model

```bash
python -m src.train_resnet
```

### Train ResNet18 with learning rate 0.0001

```bash
python -m src.train_resnet_lr0001
```

---

## Evaluation

### Evaluate ResNet18 on test set

```bash
python -m src.evaluate_resnet
```

This script computes:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion matrix

---

## Experimental Results

### Baseline CNN

* Validation Accuracy: **10.72%**

### ResNet18 Transfer Learning

* Validation Accuracy: **90.08%**
* Test Accuracy: **91.18%**

Transfer learning significantly outperformed the baseline CNN.

---

## Training Curves

### Accuracy Curve

![Accuracy Curve](figures/accuracy_curve.png)

### Loss Curve

![Loss Curve](figures/loss_curve.png)

---

## Confusion Matrix

![Confusion Matrix](figures/resnet_confusion_matrix.png)

---

## Hyperparameter Tuning

Two learning rates were compared:

| Learning Rate | Validation Accuracy |
| ------------- | ------------------- |
| 0.001         | 90.08%              |
| 0.0001        | 86.46%              |

The learning rate of 0.001 produced faster convergence and better overall performance.

---

## Evaluation Metrics

The following metrics were used:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

---

## Technologies Used

* Python
* PyTorch
* Torchvision
* Scikit-learn
* Matplotlib
* NumPy
* Pandas

---

## Future Improvements

Possible future extensions include:

* EfficientNet architectures
* Vision Transformers
* Grad-CAM explainability
* stronger data augmentation
* automated hyperparameter optimization
* additional fine-grained datasets

---

## Conclusion

This project demonstrates the effectiveness of Deep Learning and Transfer Learning techniques for fine-grained image classification tasks.

The results show that pretrained architectures significantly improve performance compared to CNNs trained entirely from scratch.

The project also provided practical experience with:

* PyTorch
* transfer learning
* experimental evaluation
* scientific reporting methodologies