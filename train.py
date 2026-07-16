import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from torchvision.models import (
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights
)

from tqdm import tqdm

from utils import get_dataloaders


# -------------------------
# Settings
# -------------------------

EPOCHS = 20

LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


MODEL_PATH = "best_model.pth"


# -------------------------
# Load data
# -------------------------

train_loader, valid_loader = get_dataloaders()


print("Using device:", DEVICE)


# -------------------------
# Load model
# -------------------------

weights = MobileNet_V3_Large_Weights.DEFAULT

model = mobilenet_v3_large(
    weights=weights
)


# Replace classifier

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    10
)


model = model.to(DEVICE)


# -------------------------
# Training setup
# -------------------------

criterion = nn.CrossEntropyLoss()


optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    patience=2,
    factor=0.5
)


# Mixed precision

scaler = torch.cuda.amp.GradScaler()


best_accuracy = 0


# -------------------------
# Training loop
# -------------------------

for epoch in range(EPOCHS):

    print(
        f"\nEpoch {epoch+1}/{EPOCHS}"
    )


    model.train()

    running_loss = 0


    for images, labels in tqdm(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)


        optimizer.zero_grad()


        with torch.cuda.amp.autocast():

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )


        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()


        running_loss += loss.item()


    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    correct = 0

    total = 0


    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)


            outputs = model(images)


            _, predicted = torch.max(
                outputs,
                1
            )


            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()


    accuracy = (
        100 * correct / total
    )


    scheduler.step(
        accuracy
    )


    print(
        "Validation accuracy:",
        accuracy
    )


    if accuracy > best_accuracy:

        best_accuracy = accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print(
            "Saved new best model"
        )


print(
    "Training complete"
)

print(
    "Best accuracy:",
    best_accuracy
)
