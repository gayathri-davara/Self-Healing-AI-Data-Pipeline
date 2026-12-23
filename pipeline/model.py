import torch.nn as nn


def make_model():
    def block(c_in, c_out, pool):
        layers = [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]
        if pool:
            layers.append(nn.MaxPool2d(2))
        return layers

    return nn.Sequential(
        *block(3, 64, False), *block(64, 128, True),
        *block(128, 256, True), *block(256, 256, False),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10))
