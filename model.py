"""PyTorch model definition for eye landmark regression."""

import torch
from torch import nn
from torch.nn import functional as F


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class EyeTrackerHighRes(nn.Module):
    def __init__(self):
        super(EyeTrackerHighRes, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1), Mish(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), Mish(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), Mish(), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1), Mish(), nn.MaxPool2d(2),
            nn.Flatten()
        )
        self.fc_input_size = 512 * 8 * 8
        self.head_pupil = nn.Sequential(nn.Linear(self.fc_input_size, 256), Mish(), nn.Linear(256, 2))
        self.head_lid_upper = nn.Sequential(nn.Linear(self.fc_input_size, 256), Mish(), nn.Dropout(0.2), nn.Linear(256, 2))
        self.head_lid_lower = nn.Sequential(nn.Linear(self.fc_input_size, 256), Mish(), nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, x):
        feat = self.features(x)
        return torch.cat([self.head_pupil(feat), self.head_lid_upper(feat), self.head_lid_lower(feat)], dim=1)
