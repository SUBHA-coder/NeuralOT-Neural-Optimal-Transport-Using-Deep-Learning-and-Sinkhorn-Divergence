import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import ot

from geomloss import SamplesLoss

from src.neural_transport import NeuralTransport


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

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "neural_transport.pt",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


def run_experiment():

    print("========== CLASSICAL VS NEURAL OT ==========")

    device = torch.device("cpu")

    print("\nDevice:", device)

    source = np.load(DATA_DIR / "source.npy").astype(np.float64)
    target = np.load(DATA_DIR / "target.npy").astype(np.float64)

    model = load_model(device)

    sinkhorn_divergence = SamplesLoss(
        loss="sinkhorn",
        p=2,
        blur=0.5,
        debias=True
    )

    sample_sizes = [100, 250, 500, 1000]

    rng = np.random.default_rng(42)

    results = []

    for n in sample_sizes:

        print(f"\n========== SAMPLE SIZE: {n} ==========")

        source_idx = rng.choice(
            len(source),
            size=n,
            replace=False
        )

        target_idx = rng.choice(
            len(target),
            size=n,
            replace=False
        )

        x = source[source_idx]
        y = target[target_idx]

        # Classical Sinkhorn
        a = np.ones(n) / n
        b = np.ones(n) / n

        start = time.perf_counter()

        cost_matrix = ot.dist(
            x,
            y,
            metric="sqeuclidean"
        )

        plan = ot.sinkhorn(
            a,
            b,
            cost_matrix,
            reg=1.0,
            method="sinkhorn_log",
            numItermax=3000,
            stopThr=1e-9
        )

        classical_time = time.perf_counter() - start

        classical_cost = np.sum(
            plan * cost_matrix
        )

        # Neural transport inference
        x_tensor = torch.tensor(
            x,
            dtype=torch.float32,
            device=device
        )

        y_tensor = torch.tensor(
            y,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():

            # Warm up PyTorch
            _ = model(x_tensor)

            start = time.perf_counter()

            transported_tensor = model(x_tensor)

            neural_time = time.perf_counter() - start

            neural_sinkhorn = sinkhorn_divergence(
                transported_tensor,
                y_tensor
            ).item()

        transported = transported_tensor.numpy()

        neural_cost = np.mean(
            np.sum(
                (transported - x) ** 2,
                axis=1
            )
        )

        print(f"Classical time: {classical_time:.6f} sec")
        print(f"Neural inference time: {neural_time:.6f} sec")

        print(f"Classical transport cost: {classical_cost:.6f}")
        print(f"Neural displacement cost: {neural_cost:.6f}")

        print(f"Neural Sinkhorn divergence: {neural_sinkhorn:.6f}")

        results.append({
            "sample_size": n,
            "classical_time": classical_time,
            "neural_time": neural_time,
            "classical_cost": classical_cost,
            "neural_cost": neural_cost,
            "neural_sinkhorn": neural_sinkhorn
        })

    df = pd.DataFrame(results)

    output_csv = DATA_DIR / "classical_vs_neural.csv"

    df.to_csv(
        output_csv,
        index=False
    )

    print("\n========== FINAL RESULTS ==========")

    print(df.to_string(index=False))

    print("\nResults saved:", output_csv)

    # Plot computational time
    plt.figure(figsize=(9, 5))

    plt.plot(
        df["sample_size"],
        df["classical_time"],
        marker="o",
        label="Classical Sinkhorn"
    )

    plt.plot(
        df["sample_size"],
        df["neural_time"],
        marker="o",
        label="Neural Inference"
    )

    plt.xlabel("Number of Samples")
    plt.ylabel("Execution Time (seconds)")

    plt.title("Classical vs Neural OT: Runtime Comparison")

    plt.legend()
    plt.grid(alpha=0.3)

    plot_path = VIS_DIR / "runtime_comparison.png"

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Runtime plot saved:", plot_path)

    print("\nResearch experiment completed!")


if __name__ == "__main__":
    run_experiment()