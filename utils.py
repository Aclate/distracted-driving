import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# --------------------------------------------------
# Dataset locations
# --------------------------------------------------

DATASET_PATH = "dataset"

TRAIN_DIR = os.path.join(DATASET_PATH, "train")
VALID_DIR = os.path.join(DATASET_PATH, "valid")


# --------------------------------------------------
# Image settings
# --------------------------------------------------

IMAGE_SIZE = 224

BATCH_SIZE = 16


# --------------------------------------------------
# Training image transformations
# --------------------------------------------------

train_transform = transforms.Compose([

    # MobileNet expects 224x224 images
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    # Randomly modify images to prevent overfitting
    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    # Convert image to PyTorch tensor
    transforms.ToTensor(),

    # ImageNet normalization
    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# --------------------------------------------------
# Validation transformations
# --------------------------------------------------

valid_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# --------------------------------------------------
# Create datasets
# --------------------------------------------------

def get_datasets():

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )


    valid_dataset = datasets.ImageFolder(
        VALID_DIR,
        transform=valid_transform
    )


    return train_dataset, valid_dataset



# --------------------------------------------------
# Create DataLoaders
# --------------------------------------------------

def get_dataloaders():

    train_dataset, valid_dataset = get_datasets()


    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=2,

        pin_memory=True
    )


    valid_loader = DataLoader(

        valid_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=2,

        pin_memory=True
    )


    return train_loader, valid_loader



# --------------------------------------------------
# Class names
# --------------------------------------------------

CLASS_NAMES = [

    "safe driving",

    "texting right",

    "talking phone right",

    "texting left",

    "talking phone left",

    "operating radio",

    "drinking",

    "reaching behind",

    "hair makeup",

    "talking passenger"

]
