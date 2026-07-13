from __future__ import annotations

import torch
import torch.nn as nn

BS = 1
C_IN = 32
H = 160
W = 160


class C3K2(nn.Module):
    def __init__(self, seed: int | None = 0):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.conv = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=1)
        self.conv1 = nn.Conv2d(in_channels=16, out_channels=8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        x = x * torch.sigmoid(x)
        x0, x1 = x.split(x.size(1) // 2, dim=1)
        x2 = self.conv1(x1)
        x2 = x2 * torch.sigmoid(x2)
        x2 = self.conv2(x2)
        x2 = x2 * torch.sigmoid(x2)
        x2 = x2 + x1
        x = torch.cat([x0, x1, x2], dim=1)
        return x
