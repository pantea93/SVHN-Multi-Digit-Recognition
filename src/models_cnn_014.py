
import torch
import torch.nn as nn

from models import ResidualBlock


class SVHN_WideSpatialCNN(nn.Module):

    def __init__(self, max_digits=6):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                3, 48,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        self.features = nn.Sequential(
            ResidualBlock(48, 48),
            ResidualBlock(48, 48),

            ResidualBlock(48, 96, stride=2),
            ResidualBlock(96, 96),

            ResidualBlock(96, 192, stride=2),
            ResidualBlock(192, 192),

            ResidualBlock(192, 384, stride=2),
            ResidualBlock(384, 384)
        )

        # Preserve four horizontal spatial regions
        self.pool = nn.AdaptiveAvgPool2d((1, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.length_head = nn.Linear(
            256, max_digits
        )

        self.digit_heads = nn.ModuleList([
            nn.Linear(256, 10)
            for _ in range(max_digits)
        ])

    def forward(self, x):

        x = self.stem(x)
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        length_logits = self.length_head(x)

        digit_logits = torch.stack(
            [head(x) for head in self.digit_heads],
            dim=1
        )

        return length_logits, digit_logits
