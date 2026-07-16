import torch
import torch.nn as nn

from PIL import Image

from torchvision import transforms
from torchvision.models import mobilenet_v3_large


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


CLASSES = [
    "safe driving",
    "texting right hand",
    "phone right hand",
    "texting left hand",
    "phone left hand",
    "radio",
    "drinking",
    "reaching behind",
    "hair makeup",
    "talking passenger"
]


# Load model architecture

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


# Same preprocessing as training

transform = transforms.Compose(
    [
        transforms.Resize((224,224)),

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
    ]
)


image_path = "test_images/texting-driving.jpeg"


image = Image.open(
    image_path
).convert("RGB")


input_tensor = transform(
    image
)


input_tensor = input_tensor.unsqueeze(0)


input_tensor = input_tensor.to(
    DEVICE
)


with torch.no_grad():

    output = model(
        input_tensor
    )


probabilities = torch.nn.functional.softmax(
    output,
    dim=1
)


confidence, prediction = torch.max(
    probabilities,
    1
)


print(
    "Prediction:",
    CLASSES[prediction.item()]
)


print(
    "Confidence:",
    round(
        confidence.item()*100,
        2
    ),
    "%"
)
