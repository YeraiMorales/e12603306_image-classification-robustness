"""Checkpoint-compatible SmallCNN and model restoration."""

from copy import deepcopy

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        layers = []
        channels = 3
        for size in (width, 2 * width, 4 * width):
            layers.extend([nn.Conv2d(channels, size, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
            channels = size
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels * 4 * 4, 10)

    def forward(self, images):
        return self.classifier(self.features(images).flatten(1))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def frozen(state, device):
    model = SmallCNN(state["config"].get("width", 32))
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).requires_grad_(False).eval()


def initialize(device, width, rate, base=None, decay=0.0):
    model = SmallCNN(width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    if base is not None:
        model.load_state_dict(base["model_state_dict"])
        # CPU Adam can share storage with its input state. Every branch needs its own copy.
        optimizer.load_state_dict(deepcopy(base["optimizer_state_dict"]))
    for group in optimizer.param_groups:
        group.update(lr=rate, weight_decay=decay)
    return model, optimizer
