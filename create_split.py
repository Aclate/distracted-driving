import os
import random
import shutil


SOURCE_DIR = "dataset/imgs/train"

TRAIN_DIR = "dataset/train"
VALID_DIR = "dataset/valid"


VALID_RATIO = 0.2


CLASSES = [
    "c0",
    "c1",
    "c2",
    "c3",
    "c4",
    "c5",
    "c6",
    "c7",
    "c8",
    "c9"
]


random.seed(42)


for class_name in CLASSES:

    source_class = os.path.join(
        SOURCE_DIR,
        class_name
    )


    train_class = os.path.join(
        TRAIN_DIR,
        class_name
    )


    valid_class = os.path.join(
        VALID_DIR,
        class_name
    )


    os.makedirs(
        train_class,
        exist_ok=True
    )

    os.makedirs(
        valid_class,
        exist_ok=True
    )


    images = os.listdir(source_class)


    random.shuffle(images)


    split_index = int(
        len(images) * VALID_RATIO
    )


    valid_images = images[:split_index]

    train_images = images[split_index:]


    for image in train_images:

        shutil.copy2(
            os.path.join(source_class, image),
            os.path.join(train_class, image)
        )


    for image in valid_images:

        shutil.copy2(
            os.path.join(source_class, image),
            os.path.join(valid_class, image)
        )


    print(
        class_name,
        "| train:",
        len(train_images),
        "| validation:",
        len(valid_images)
    )


print("Dataset split complete")
