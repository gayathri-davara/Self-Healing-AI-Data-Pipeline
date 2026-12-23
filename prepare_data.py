"""Download Imagenette once and check it.   python prepare_data.py"""
from pipeline.data import make_dataset, make_val_dataset

train, val = make_dataset("cpu"), make_val_dataset()
print(f"Imagenette: {len(train)} training images, {len(val)} validation images")
if len(train) < 9000 or len(val) < 3000:
    raise SystemExit("The dataset looks incomplete. Delete the data folder and run this again.")
x, y = train[0]
print("One augmented training sample:", tuple(x.shape), "label", y)
print("Ready.")
