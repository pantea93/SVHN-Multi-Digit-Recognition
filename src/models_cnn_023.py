"""
CNN-023: Expanded spatial pooling architecture.

Extends SVHN_WideSpatialCNN with 2 x 4 adaptive
average pooling and an expanded classifier input.

The constructor creates the architecture only.
Pretrained weights must be restored separately
from a compatible CNN-023 checkpoint.
"""

import torch.nn as nn

from models_cnn_014 import SVHN_WideSpatialCNN


class SVHN_ExpandedSpatialCNN023(SVHN_WideSpatialCNN):

    def __init__(self, max_digits=6):

        super().__init__(max_digits=max_digits)

        # Preserve separate upper and lower regions.
        self.set_submodule(
            "pool",
            nn.AdaptiveAvgPool2d((2, 4))
        )

        # Expand the classifier input.
        self.set_submodule(
            "classifier.1",
            nn.Linear(
                in_features=384 * 2 * 4,
                out_features=256,
                bias=True
            )
        )
