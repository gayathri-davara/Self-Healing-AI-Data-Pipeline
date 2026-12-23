"""Imagenette data, augmentation and a DataLoader that can be rebuilt mid-epoch."""
import os

import kornia.augmentation as K
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T

ROOT = "./data"
SIZE = 128                                   # training crop
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet statistics


def _imagenette(split, tf):
    return torchvision.datasets.Imagenette(
        ROOT, split=split, size="160px", transform=tf,
        download=not os.path.exists(f"{ROOT}/imagenette2-160"))


def make_dataset(aug, smoke=False):
    """aug='cpu': workers do all augmentation. aug='gpu': workers only decode and resize.
    smoke=True uses random images, only to test that the code runs."""
    if aug == "cpu":
        tf = T.Compose([T.RandomResizedCrop(SIZE), T.RandomHorizontalFlip(),
                        T.ColorJitter(0.3, 0.3, 0.3), T.RandomRotation(15),
                        T.ToTensor(), T.Normalize(MEAN, STD)])
    else:
        # Images must share one size to be batched; the random crop happens on the GPU.
        tf = T.Compose([T.Resize((160, 160)), T.PILToTensor()])
    if smoke:
        return torchvision.datasets.FakeData(256, (3, 160, 160), 10, transform=tf)
    return _imagenette("train", tf)


def make_val_dataset(smoke=False):
    tf = T.Compose([T.Resize(146), T.CenterCrop(SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])
    if smoke:
        return torchvision.datasets.FakeData(64, (3, 160, 160), 10, transform=tf)
    return _imagenette("val", tf)


class GpuAugment(nn.Module):
    """The same kinds of augmentation as the CPU path, applied to a whole batch."""

    def __init__(self):
        super().__init__()
        self.ops = nn.Sequential(
            K.RandomResizedCrop((SIZE, SIZE)), K.RandomHorizontalFlip(),
            K.ColorJitter(0.3, 0.3, 0.3), K.RandomRotation(15.0),
            K.Normalize(torch.tensor(MEAN), torch.tensor(STD)))

    @torch.no_grad()
    def forward(self, x):
        return self.ops(x.float() / 255.0)


class Feeder:
    """Endless batches. The image order is fixed per epoch, so the loader can be
    rebuilt without repeating or skipping images."""

    def __init__(self, batch_size, workers, aug="cpu", seed=0, smoke=False):
        self.batch_size, self.seed, self.smoke = batch_size, seed, smoke
        self.datasets = {}
        self.epoch, self.done = 0, 0  # done = batches already used this epoch
        self.iterator = None
        self.configure(workers, aug)
        self.steps_per_epoch = len(self.datasets[aug]) // batch_size

    @property
    def config(self):
        return {"workers": self.workers, "aug": self.aug}

    def configure(self, workers, aug):
        self.workers, self.aug = workers, aug
        if aug not in self.datasets:
            self.datasets[aug] = make_dataset(aug, self.smoke)
        self.iterator = None  # drops the old workers; rebuilt on the next batch

    def _build(self):
        ds = self.datasets[self.aug]
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(ds), generator=g).tolist()
        loader = torch.utils.data.DataLoader(
            ds, batch_size=self.batch_size, sampler=order[self.done * self.batch_size:],
            drop_last=True, num_workers=self.workers,
            pin_memory=torch.cuda.is_available())
        self.iterator = iter(loader)

    def next(self):
        if self.done >= self.steps_per_epoch:
            self.epoch, self.done, self.iterator = self.epoch + 1, 0, None
        if self.iterator is None:
            self._build()
        batch = next(self.iterator)
        self.done += 1
        return batch
