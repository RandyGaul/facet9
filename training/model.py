"""
model.py -- TinyUNet for pixel art normal map generation.

A small fully convolutional U-Net that classifies each pixel into one of 9
discrete normal directions. Works at any input resolution divisible by 4.

Architecture:
    Encoder: 3 levels (32 -> 64 -> 128 channels)
    Decoder: 3 levels with skip connections (128 -> 64 -> 32)
    Output: 1x1 conv -> 9 classes (softmax applied at loss, not here)

Total parameters: ~473K
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two 3x3 convolutions each followed by BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class TinyUNet(nn.Module):
    """
    Small U-Net for per-pixel 9-class normal direction classification.

    Input:  (B, 4, H, W) -- premultiplied RGBA
    Output: (B, 9, H, W) -- raw logits (no softmax)

    H and W must be divisible by 4 (two 2x pooling levels).
    """

    def __init__(self, in_channels=4, num_classes=9):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock(in_channels, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.dec2 = ConvBlock(128 + 64, 64)
        self.dec1 = ConvBlock(64 + 32, 32)

        # Output head
        self.out_conv = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        # Encoder path
        e1 = self.enc1(x)                          # 32  x H   x W
        e2 = self.enc2(self.pool(e1))               # 64  x H/2 x W/2
        e3 = self.enc3(self.pool(e2))               # 128 x H/4 x W/4

        # Decoder path with skip connections
        d2 = F.interpolate(e3, scale_factor=2, mode='nearest')
        d2 = self.dec2(torch.cat([d2, e2], dim=1))  # 64  x H/2 x W/2

        d1 = F.interpolate(d2, scale_factor=2, mode='nearest')
        d1 = self.dec1(torch.cat([d1, e1], dim=1))  # 32  x H   x W

        return self.out_conv(d1)                     # 9   x H   x W


if __name__ == '__main__':
    model = TinyUNet()

    # Parameter count
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print()

    # Forward pass test at various resolutions
    print("Forward pass tests:")
    for size in [8, 16, 32, 64, 128, 256]:
        x = torch.randn(1, 4, size, size)
        y = model(x)
        assert y.shape == (1, 9, size, size), f"Bad shape at {size}: {y.shape}"
        print(f"  {size:>3}x{size:<3}: input {tuple(x.shape)} -> output {tuple(y.shape)}")

    # Verify non-divisible-by-4 is handled
    print()
    for bad in [6, 7, 13]:
        try:
            y = model(torch.randn(1, 4, bad, bad))
            print(f"  {bad}x{bad}: WARNING -- produced {tuple(y.shape)} (may have rounding artifacts)")
        except Exception as e:
            print(f"  {bad}x{bad}: correctly rejected -- {type(e).__name__}")

    print("\nAll checks passed.")
