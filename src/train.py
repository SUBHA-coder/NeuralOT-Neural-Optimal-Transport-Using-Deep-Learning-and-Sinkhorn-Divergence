import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from geomloss import SamplesLoss

from src.neural_transport import NeuralTransport


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"

MODEL_DIR.mkdir(exist_ok=True)
VIS_DIR.mkdir(exist_ok=True)


def train_model():

    print("========== NEURAL OPTIMAL TRANSPORT TRAINING ==========")

    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    # Load datasets
    source = np.load(DATA_DIR / "source.npy")
    target = np.load(DATA_DIR / "target.npy")

    source = torch.tensor(
        source,
        dtype=torch.float32,
        device=device
    )

    target = torch.tensor(
        target,
        dtype=torch.float32,
        device=device
    )

    print("Source shape:", source.shape)
    print("Target shape:", target.shape)

    # Initialize neural transport network
    model = NeuralTransport(
        input_dim=2,
        hidden_dim=128,
        num_layers=3
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Debiased Sinkhorn divergence
    sinkhorn_loss = SamplesLoss(
        loss="sinkhorn",
        p=2,
        blur=0.5,
        debias=True
    )

    epochs = 300
    batch_size = 256
    lambda_transport = 0.01

    history = []

    print("\n========== TRAINING STARTED ==========")

    for epoch in range(epochs):

        model.train()

        source_indices = torch.randperm(
            len(source),
            device=device
        )[:batch_size]

        target_indices = torch.randperm(
            len(target),
            device=device
        )[:batch_size]

        x = source[source_indices]
        y = target[target_indices]

        optimizer.zero_grad()

        # Neural transport
        transported = model(x)

        # Distribution matching loss
        distribution_loss = sinkhorn_loss(
            transported,
            y
        )

        # Squared displacement cost
        transport_cost = torch.mean(
            torch.sum(
                (transported - x) ** 2,
                dim=1
            )
        )

        # Combined objective
        total_loss = (
            distribution_loss
            + lambda_transport * transport_cost
        )

        total_loss.backward()

        optimizer.step()

        history.append(total_loss.item())

        if (epoch + 1) % 25 == 0:

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Total Loss: {total_loss.item():.6f} "
                f"Sinkhorn: {distribution_loss.item():.6f} "
                f"Transport Cost: {transport_cost.item():.6f}"
            )

    # Save trained model
    model_path = MODEL_DIR / "neural_transport.pt"

    torch.save(
        model.state_dict(),
        model_path
    )

    print("\nModel saved:", model_path)

    # Save training history
    np.save(
        DATA_DIR / "training_history.npy",
        np.array(history)
    )

    # Plot training curve
    plt.figure(figsize=(9, 5))

    plt.plot(history)

    plt.title("NeuralOT-AI Training Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Total Loss")

    plt.grid(alpha=0.3)

    plot_path = VIS_DIR / "training_loss.png"

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Training plot saved:", plot_path)

    print("\nNeural Optimal Transport training completed!")


if __name__ == "__main__":
    train_model()