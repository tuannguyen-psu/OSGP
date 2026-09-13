import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np

class MNIST_CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # x: [B, 1, 28, 28]
        self.layers = nn.Sequential(
            # [B, 32, 28, 28]
            nn.Conv2d(1,  32, kernel_size = 5, padding=2),
            nn.ReLU(),
            # [B, 32, 14, 14]
            nn.MaxPool2d(2, 2),

            # [B, 64, 14, 14]
            nn.Conv2d(32, 64, 5, padding=2),
            nn.ReLU(),
            # [B, 64, 7, 7]
            nn.MaxPool2d(2, 2),

            # [B, 64*7*7]
            nn.Flatten(),
            # [B, 512]
            nn.Linear(64*7*7, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            # [B, 10]
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.layers(x)


model = MNIST_CNN()
print(p.shape for p in model.parameters())
total_params = sum(p.numel() for p in model.parameters())
print(total_params)