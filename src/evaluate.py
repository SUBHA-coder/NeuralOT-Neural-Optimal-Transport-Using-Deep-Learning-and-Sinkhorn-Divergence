import numpy as np
import torch
import matplotlib.pyplot as plt
import ot

from pathlib import Path
from geomloss import SamplesLoss

from src.neural_transport import NeuralTransport
from src.optimal_transport import (
    load_data,
    compute_cost_matrix,
    compute_sinkhorn_transport,
    calculate_transport_cost
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"

VIS_DIR.mkdir(exist_ok=True)


def load_model(device):

    model = NeuralTransport(
        input_dim=2,
        hidden_dim=128,
        num_layers=3
    ).to(device)

    model_path = MODEL_DIR / "neural_transport.pt"

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


def evaluate():

    print("========== NEURAL OT EVALUATION ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    # Same deterministic subset used in classical baseline
    source, target = load_data(n_samples=500)

    print("Source shape:", source.shape)
    print("Target shape:", target.shape)

    model = load_model(device)

    source_tensor = torch.tensor(
        source,
        dtype=torch.float32,
        device=device
    )

    target_tensor = torch.tensor(
        target,
        dtype=torch.float32,
        device=device
    )

    # Generate transported samples
    with torch.no_grad():
        transported_tensor = model(source_tensor)

    transported = transported_tensor.cpu().numpy()

    # Neural transport displacement cost
    neural_transport_cost = np.mean(
        np.sum(
            (transported - source) ** 2,
            axis=1
        )
    )

    # Distribution matching loss
    sinkhorn = SamplesLoss(
        loss="sinkhorn",
        p=2,
        blur=0.5,
        debias=True
    )

    with torch.no_grad():

        neural_sinkhorn = sinkhorn(
            transported_tensor,
            target_tensor
        ).item()

        source_sinkhorn = sinkhorn(
            source_tensor,
            target_tensor
        ).item()

    # Classical Sinkhorn baseline
    cost_matrix = compute_cost_matrix(
        source,
        target
    )

    plan, a, b = compute_sinkhorn_transport(
        cost_matrix,
        reg=1.0
    )

    classical_cost = calculate_transport_cost(
        plan,
        cost_matrix
    )

    # Distribution statistics
    mean_difference = np.linalg.norm(
        transported.mean(axis=0)
        - target.mean(axis=0)
    )

    covariance_difference = np.linalg.norm(
        np.cov(transported.T)
        - np.cov(target.T),
        ord="fro"
    )

    print("\n========== DISTRIBUTION MATCHING ==========")

    print(f"Source Sinkhorn Divergence: {source_sinkhorn:.6f}")
    print(f"Neural Sinkhorn Divergence: {neural_sinkhorn:.6f}")

    print(f"Mean Difference: {mean_difference:.6f}")
    print(f"Covariance Difference: {covariance_difference:.6f}")

    print("\n========== TRANSPORT COST COMPARISON ==========")

    print(f"Classical Sinkhorn Cost: {classical_cost:.6f}")
    print(f"Neural Displacement Cost: {neural_transport_cost:.6f}")

    print(
        "\nNote: Classical cost uses a soft coupling, "
        "while neural cost uses a deterministic mapping."
    )

    # Save metrics
    np.savez(
        DATA_DIR / "evaluation_metrics.npz",
        source_sinkhorn=source_sinkhorn,
        neural_sinkhorn=neural_sinkhorn,
        classical_cost=classical_cost,
        neural_transport_cost=neural_transport_cost,
        mean_difference=mean_difference,
        covariance_difference=covariance_difference
    )

    # Visualization
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5)
    )

    datasets = [
        (source, "Source Distribution", "blue"),
        (target, "Target Distribution", "red"),
        (transported, "Neural Transported Distribution", "green")
    ]

    for ax, (data, title, color) in zip(axes, datasets):

        ax.scatter(
            data[:, 0],
            data[:, 1],
            s=12,
            alpha=0.5,
            color=color
        )

        ax.set_title(title)
        ax.set_xlabel("Feature X1")
        ax.set_ylabel("Feature X2")
        ax.grid(alpha=0.3)
        ax.set_aspect("equal", adjustable="box")

    # Consistent coordinate limits
    combined = np.vstack(
        [source, target, transported]
    )

    x_min, y_min = combined.min(axis=0) - 0.5
    x_max, y_max = combined.max(axis=0) + 0.5

    for ax in axes:
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

    plt.tight_layout()

    output_path = VIS_DIR / "neural_transport_evaluation.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nVisualization saved:", output_path)

    print("\nNeural OT evaluation completed!")


if __name__ == "__main__":
    evaluate()