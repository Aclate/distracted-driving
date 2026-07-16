import os
import hashlib


def get_hashes(folder):

    hashes = set()

    for root, dirs, files in os.walk(folder):

        for file in files:

            if file.endswith(".jpg"):

                path = os.path.join(root, file)

                with open(path, "rb") as f:
                    hashes.add(
                        hashlib.md5(f.read()).hexdigest()
                    )

    return hashes


train_hashes = get_hashes("dataset/train")
valid_hashes = get_hashes("dataset/valid")


overlap = train_hashes.intersection(valid_hashes)


print("Training images:", len(train_hashes))
print("Validation images:", len(valid_hashes))
print("Duplicate images:", len(overlap))
