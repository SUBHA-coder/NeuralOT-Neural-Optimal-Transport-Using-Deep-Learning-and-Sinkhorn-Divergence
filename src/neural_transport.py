import torch
import torch.nn as nn
import numpy as np

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


class NeuralTransport(nn.Module):
    """
    Residual neural network for learning
    a nonlinear transport mapping.

    T(x) = x + f_theta(x)
    """

    def __init__(
        self,
        input_dim=2,
        hidden_dim=128,
        num_layers=3
    ):

        super().__init__()

        layers = []

        current_dim = input_dim

        # Hidden layers
        for _ in range(num_layers):

            layers.append(
                nn.Linear(current_dim, hidden_dim)
            )

            layers.append(nn.Tanh())

            current_dim = hidden_dim

        # Output displacement
        layers.append(
            nn.Linear(hidden_dim, input_dim)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        displacement = self.network(x)

        transported = x + displacement

        return transported


def load_source_data():

    source = np.load(
        DATA_DIR / "source.npy"
    )

    source_tensor = torch.tensor(
        source,
        dtype=torch.float32
    )

    return source_tensor


def main():

    print("========== NEURAL TRANSPORT ARCHITECTURE ==========")

    # Reproducibility
    torch.manual_seed(42)

    # Load source distribution
    source = load_source_data()

    print("\nSource tensor shape:", source.shape)

    # Initialize model
    model = NeuralTransport(
        input_dim=2,
        hidden_dim=128,
        num_layers=3
    )

    print("\n========== MODEL ARCHITECTURE ==========")

    print(model)

    # Count trainable parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_params)

    # Test forward pass
    with torch.no_grad():

        transported = model(source)

    print("\n========== FORWARD PASS TEST ==========")

    print("Input shape:", source.shape)

    print("Output shape:", transported.shape)

    print("\nFirst 5 source samples:")
    print(source[:5])

    print("\nFirst 5 transported samples:")
    print(transported[:5])

    # Check output validity
    assert transported.shape == source.shape

    assert torch.isfinite(transported).all()

    print("\nForward pass successful!")

    print(
        "\nNote: Model is not trained yet."
    )


if __name__ == "__main__":
    main()