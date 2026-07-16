import torch
import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights
)

from sklearn.metrics import confusion_matrix, classification_report

from utils import get_dataloaders


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


_, valid_loader = get_dataloaders()


# Load model

model = mobilenet_v3_large(
    weights=None
)


model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    10
)


model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=DEVICE
    )
)


model.to(DEVICE)

model.eval()


all_predictions = []
all_labels = []


with torch.no_grad():

    for images, labels in valid_loader:

        images = images.to(DEVICE)


        outputs = model(images)


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


print(
    classification_report(
        all_labels,
        all_predictions
    )
)


print("Confusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)
