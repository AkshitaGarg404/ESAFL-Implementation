"""
Neural network models used in the paper (Section VI-A-1, "Datasets and Models").

  * MNIST    -> "a two-layer deep neural network with a hidden layer size of 100"
  * CIFAR-10 -> "the LeNet-5 model ... two convolutional layers followed by
                 three fully connected layers"

The paper gives no further architectural details (activation, pooling type,
channel counts). We use the textbook versions; the activation choice is an
ASSUMPTION exposed in config.env (MLP_ACTIVATION / LENET_ACTIVATION).
"""

import torch.nn as nn


def _activation(name: str) -> nn.Module:
    """Map a config string ("relu" / "tanh" / "sigmoid") to a torch module."""
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unknown activation '{name}'")


class MLP(nn.Module):
    """Two-layer DNN for MNIST: 784 -> hidden(100) -> 10.

    "Two-layer" = two weight layers (input->hidden, hidden->output).
    """

    def __init__(self, hidden: int = 100, activation: str = "relu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                 # 1x28x28 image -> 784 vector
            nn.Linear(28 * 28, hidden),   # weight layer 1
            _activation(activation),
            nn.Linear(hidden, 10),        # weight layer 2 -> 10 class logits
        )

    def forward(self, x):
        return self.net(x)


class LeNet5(nn.Module):
    """Classic LeNet-5 adapted to 3x32x32 CIFAR-10 images.

    2 conv layers (6 and 16 filters, 5x5) + 3 FC layers (120, 84, 10).
    """

    def __init__(self, activation: str = "relu"):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),    # 3x32x32 -> 6x28x28
            _activation(activation),
            nn.MaxPool2d(2),                   # -> 6x14x14
            nn.Conv2d(6, 16, kernel_size=5),   # -> 16x10x10
            _activation(activation),
            nn.MaxPool2d(2),                   # -> 16x5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            _activation(activation),
            nn.Linear(120, 84),
            _activation(activation),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(cfg) -> nn.Module:
    """Return a fresh (randomly initialised) model for cfg.DATASET."""
    if cfg.DATASET == "mnist":
        return MLP(hidden=cfg.MLP_HIDDEN, activation=cfg.MLP_ACTIVATION)
    if cfg.DATASET == "cifar10":
        return LeNet5(activation=cfg.LENET_ACTIVATION)
    raise ValueError(f"Unknown dataset '{cfg.DATASET}'")
