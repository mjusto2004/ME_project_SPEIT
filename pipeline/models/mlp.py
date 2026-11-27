
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_inputs = 3, n_outputs = 560):
        super().__init__()

        self.n_inputs = n_inputs
        self.n_outputs = n_outputs

        self.network = nn.Sequential(
            nn.Linear(self.n_inputs, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, self.n_outputs)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    model = MLP()

    # Test with 10 simulations
    x = torch.randn(10, 3)
    y = model(x)

    print(model)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
