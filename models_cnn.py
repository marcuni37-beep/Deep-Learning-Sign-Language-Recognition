"""
THE CNN MODELS: the small CNN built from scratch (lectures Week 3 "CNN", Week 4 "Regularization", Week 5 "CNN 2") and the pre-trained ResNet18 (transfer learning, Week 6).

The network is ONE nn.Sequential (like the MLP in our first assignment), with 4 groups of layers:
    Conv 3x3  ->  BatchNorm  ->  ReLU  ->  MaxPool 2x2
Each group halves the image: 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4.
Then:
    Global Average Pooling (Week 3, slide 66: one number per channel)
    -> Flatten -> Dropout (Week 4) -> Linear layer with one output per class.

We make 3 SIZES of the same network. Only the number of filters changes, the 4 groups stay the same.
So in the report we can plot "number of parameters vs accuracy on our photos".

    tiny   :  8 -> 16 -> 32 ->  64 filters   (about 26 thousand parameters)
    small  : 16 -> 32 -> 64 -> 128 filters   (about 100 thousand)
    medium : 32 -> 64 -> 128 -> 256 filters  (about 400 thousand)
(For comparison, ResNet18 has about 11 MILLION.)
"""

import torch
from torch import nn
from torchvision import models

WIDTHS = {
    "tiny":   [8, 16, 32, 64],
    "small":  [16, 32, 64, 128],
    "medium": [32, 64, 128, 256],
}

class SmallCNN(nn.Module):
    def __init__(self, n_classes, widths=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        w1, w2, w3, w4 = widths          # e.g. tiny: w1=8, w2=16, w3=32, w4=64

        self.conv_relu_stack = nn.Sequential(
            # group 1: 3 input channels (R, G, B) -> w1 channels, image 64x64 -> 32x32
            nn.Conv2d(3, w1, kernel_size=3, padding=1),   # w1 filters 3x3, padding=1 keeps the size
            nn.BatchNorm2d(w1),                           # keeps the values on a stable scale (Week 4)
            nn.ReLU(),                                    # negative values -> 0
            nn.MaxPool2d(2),                              # keeps the max of each 2x2 square: halves the image

            # group 2: w1 -> w2 channels, 32x32 -> 16x16
            nn.Conv2d(w1, w2, kernel_size=3, padding=1),
            nn.BatchNorm2d(w2),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # group 3: w2 -> w3 channels, 16x16 -> 8x8
            nn.Conv2d(w2, w3, kernel_size=3, padding=1),
            nn.BatchNorm2d(w3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # group 4: w3 -> w4 channels, 8x8 -> 4x4
            nn.Conv2d(w3, w4, kernel_size=3, padding=1),
            nn.BatchNorm2d(w4),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # final part: from feature maps to the class scores
            nn.AdaptiveAvgPool2d(1),      # global average pooling: each 4x4 channel -> 1 number (w4 numbers)
            nn.Flatten(),                 # (batch, w4, 1, 1) -> (batch, w4)
            nn.Dropout(dropout),          # switches off 30% of the values at random, only during training, against overfitting
            nn.Linear(w4, n_classes),     # one score ("logit") per class
        )

    def forward(self, x):
        # x: (batch, 3, 64, 64)  ->  logits: (batch, n_classes)
        # no softmax here: it is already inside CrossEntropyLoss
        logits = self.conv_relu_stack(x)
        return logits


def build_model(name, n_classes, dropout=0.3):
    """Build the network from its name: "tiny", "small", "medium" or "resnet18".
    The training script (03) and the prediction script (04) both use this function."""

    # small CNN from scratch (3 sizes)
    if name in WIDTHS:
        model = SmallCNN(n_classes, WIDTHS[name], dropout)

    # ResNet18 pre-trained on ImageNet: transfer learning as in Week 6, slide 29
    elif name == "resnet18":
        # load the pre-trained model (same as models.resnet18(pretrained=True) in the slide,
        # in the new versions of torchvision it is written like this)
        model_ft = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # freezing parameters: these weights will NOT change during training, so the network can keep everything it learned from ImageNet
        for param in model_ft.parameters():
            param.requires_grad = False

        # replace the last fully connected layer: 1000 ImageNet classes -> our classes
        # (the new layer is NOT frozen, so it is the only part that is trained)
        num_ftrs = model_ft.fc.in_features      # 512 for ResNet18
        model_ft.fc = nn.Linear(num_ftrs, n_classes)

        model = model_ft

    else:
        raise ValueError(f"unknown model '{name}'")

    return model


def count_parameters(model, only_trainable=False):
    """Number of parameters (weights) of the network.
    only_trainable=True: count only the weights that are trained (for the ResNet with frozen layers).
    To compare the models we use the TOTAL."""
    total = 0
    for param in model.parameters():
        if only_trainable == False:          # count all the weights
            total = total + param.numel()
        elif param.requires_grad == True:    # count only the weights that are not frozen
            total = total + param.numel()
    return total


