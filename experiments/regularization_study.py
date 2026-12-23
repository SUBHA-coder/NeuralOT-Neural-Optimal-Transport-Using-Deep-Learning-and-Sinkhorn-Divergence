import numpy as np
import pandas as pd
import torch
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


def train_with_regularization(
    source,
    target,
    lambda_value,
    epochs=200,
    batch_size=256
):

    # Same initialization for every experiment
    torch.manual_seed(42)

    model = NeuralTransport(
        input_dim=2,
        hidden_dim=128,
        num_layers=3
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    sinkhorn = SamplesLoss(
        loss="sinkhorn",
        p=2,
        blur=0.5,
        debias=True
    )

    history = []

    for epoch in range(epochs):

        model.train()

        source_idx = torch.randperm(
            len(source)
        )[:batch_size]

        target_idx = torch.randperm(
            len(target)
        )[:batch_size]

        x = source[source_idx]
        y = target[target_idx]

        optimizer.zero_grad()

        transported = model(x)

        distribution_loss = sinkhorn(
            transported,
            y
        )

        displacement_cost = torch.mean(
            torch.sum(
                (transported - x) ** 2,
                dim=1
            )
        )

        total_loss = (
            distribution_loss
            + lambda_value * displacement_cost
        )

        total_loss.backward()

        optimizer.step()

        history.append(total_loss.item())

    return model, history


def run_study():

    print("========== REGULARIZATION STUDY ==========")

    source = torch.tensor(
        np.load(DATA_DIR / "source.npy"),
        dtype=torch.float32
    )

    target = torch.tensor(
        np.load(DATA_DIR / "target.npy"),
        dtype=torch.float32
    )

    lambda_values = [
        0.0,
        0.001,
        0.01,
        0.1,
        1.0
    ]

    sinkhorn = SamplesLoss(
        loss="sinkhorn",
        p=2,
        blur=0.5,
        debias=True
    )

    results = []

    plt.figure(figsize=(10, 6))

    for lambda_value in lambda_values:

        print(f"\nTraining lambda = {lambda_value}")

        model, history = train_with_regularization(
            source,
            target,
            lambda_value
        )

        model.eval()

        with torch.no_grad():

            transported = model(source)

            distribution_error = sinkhorn(
                transported,
                target
            ).item()

            displacement_cost = torch.mean(
                torch.sum(
                    (transported - source) ** 2,
                    dim=1
                )
            ).item()

        print(
            f"Sinkhorn Divergence: {distribution_error:.6f}"
        )

        print(
            f"Transport Cost: {displacement_cost:.6f}"
        )

        results.append({
            "lambda": lambda_value,
            "sinkhorn_divergence": distribution_error,
            "transport_cost": displacement_cost,
            "final_training_loss": history[-1]
        })

        # Save each trained model
        model_path = (
            MODEL_DIR /
            f"neural_transport_lambda_{lambda_value}.pt"
        )

        torch.save(
            model.state_dict(),
            model_path
        )

        plt.plot(
            history,
            label=f"lambda={lambda_value}"
        )

    df = pd.DataFrame(results)

    csv_path = DATA_DIR / "regularization_results.csv"

    df.to_csv(
        csv_path,
        index=False
    )

    plt.xlabel("Epoch")
    plt.ylabel("Total Training Loss")
    plt.title("Regularization Sensitivity: Training Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plot_path = VIS_DIR / "regularization_training.png"

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Trade-off visualization
    plt.figure(figsize=(8, 6))

    plt.plot(
        df["transport_cost"],
        df["sinkhorn_divergence"],
        marker="o"
    )

    for _, row in df.iterrows():

        plt.annotate(
            f"λ={row['lambda']}",
            (
                row["transport_cost"],
                row["sinkhorn_divergence"]
            )
        )

    plt.xlabel("Transport Cost")
    plt.ylabel("Sinkhorn Divergence")

    plt.title("Distribution Matching vs Transport Cost")

    plt.grid(alpha=0.3)

    tradeoff_path = VIS_DIR / "regularization_tradeoff.png"

    plt.savefig(
        tradeoff_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n========== FINAL RESULTS ==========")

    print(df.to_string(index=False))

    print("\nResults saved:", csv_path)
    print("Training plot:", plot_path)
    print("Trade-off plot:", tradeoff_path)

    print("\nRegularization study completed!")


if __name__ == "__main__":
    run_study()