import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from geomloss import SamplesLoss

from src.neural_transport import NeuralTransport
from src.data_generator import generate_gaussian_mixture


# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"

DATA_DIR.mkdir(exist_ok=True)
VIS_DIR.mkdir(exist_ok=True)


# =====================================================
# GENERATE TEST DISTRIBUTIONS
# =====================================================

def generate_test_data(
    scenario,
    n_samples=1000
):

    source_centers = [
        [-2.0, 0.0],
        [2.0, 0.0]
    ]

    target_centers = [
        [-2.0, 3.0],
        [2.0, 3.0],
        [0.0, 5.0]
    ]

    source_std = 0.6

    if scenario == "unseen":

        pass

    elif scenario == "mean_shift":

        source_centers = [
            [-1.0, 0.0],
            [3.0, 0.0]
        ]

    elif scenario == "variance_shift":

        source_std = 1.2

    elif scenario == "combined_shift":

        source_centers = [
            [-1.0, 0.0],
            [3.0, 0.0]
        ]

        source_std = 1.2

    else:

        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    source = generate_gaussian_mixture(
        n_samples=n_samples,
        centers=source_centers,
        std=source_std,
        seed=2026
    )

    target = generate_gaussian_mixture(
        n_samples=n_samples,
        centers=target_centers,
        std=0.6,
        seed=2027
    )

    return source, target


# =====================================================
# LOAD TRAINED NEURAL TRANSPORT MODEL
# =====================================================

def load_model():

    model = NeuralTransport(
        input_dim=2,
        hidden_dim=128,
        num_layers=3
    )

    model_path = (
        MODEL_DIR /
        "neural_transport_lambda_0.01.pt"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model


# =====================================================
# CALCULATE DISTRIBUTION STATISTICS
# =====================================================

def calculate_statistics(
    transported,
    target
):

    mean_difference = np.linalg.norm(
        transported.mean(axis=0)
        - target.mean(axis=0)
    )

    covariance_difference = np.linalg.norm(
        np.cov(transported.T)
        - np.cov(target.T),
        ord="fro"
    )

    return mean_difference, covariance_difference


# =====================================================
# RUN DISTRIBUTION SHIFT EXPERIMENT
# =====================================================

def run_experiment():

    print(
        "========== DISTRIBUTION SHIFT ANALYSIS =========="
    )

    torch.manual_seed(42)
    np.random.seed(42)

    model = load_model()

    sinkhorn = SamplesLoss(
        loss="sinkhorn",
        p=2,
        blur=0.5,
        debias=True
    )

    scenarios = [
        "unseen",
        "mean_shift",
        "variance_shift",
        "combined_shift"
    ]

    results = []

    fig, axes = plt.subplots(
        4,
        3,
        figsize=(15, 18)
    )

    for row, scenario in enumerate(scenarios):

        print(
            f"\n========== {scenario.upper()} =========="
        )

        # Generate new samples
        source, target = generate_test_data(
            scenario=scenario,
            n_samples=1000
        )

        source_tensor = torch.tensor(
            source,
            dtype=torch.float32
        )

        target_tensor = torch.tensor(
            target,
            dtype=torch.float32
        )

        # =================================================
        # NEURAL TRANSPORT
        # =================================================

        with torch.no_grad():

            transported_tensor = model(
                source_tensor
            )

            before_divergence = sinkhorn(
                source_tensor,
                target_tensor
            ).item()

            after_divergence = sinkhorn(
                transported_tensor,
                target_tensor
            ).item()

        transported = transported_tensor.cpu().numpy()

        # =================================================
        # TRANSPORT COST
        # =================================================

        transport_cost = np.mean(
            np.sum(
                (transported - source) ** 2,
                axis=1
            )
        )

        # =================================================
        # IMPROVEMENT
        # =================================================

        improvement = (
            (before_divergence - after_divergence)
            / max(abs(before_divergence), 1e-12)
        ) * 100

        # =================================================
        # DISTRIBUTION STATISTICS
        # =================================================

        mean_diff, covariance_diff = calculate_statistics(
            transported,
            target
        )

        # =================================================
        # PRINT RESULTS
        # =================================================

        print(
            f"Before Sinkhorn: {before_divergence:.6f}"
        )

        print(
            f"After Sinkhorn: {after_divergence:.6f}"
        )

        print(
            f"Improvement: {improvement:.2f}%"
        )

        print(
            f"Transport Cost: {transport_cost:.6f}"
        )

        print(
            f"Mean Difference: {mean_diff:.6f}"
        )

        print(
            f"Covariance Difference: {covariance_diff:.6f}"
        )

        # =================================================
        # STORE RESULTS
        # =================================================

        results.append({

            "scenario": scenario,

            "before_sinkhorn": before_divergence,

            "after_sinkhorn": after_divergence,

            "improvement_percent": improvement,

            "transport_cost": transport_cost,

            "mean_difference": mean_diff,

            "covariance_difference": covariance_diff

        })

        # =================================================
        # VISUALIZATION
        # =================================================

        datasets = [

            (
                source,
                "Source Distribution",
                "blue"
            ),

            (
                target,
                "Target Distribution",
                "red"
            ),

            (
                transported,
                "Transported Distribution",
                "green"
            )

        ]

        for col, (data, title, color) in enumerate(datasets):

            ax = axes[row, col]

            ax.scatter(
                data[:, 0],
                data[:, 1],
                s=8,
                alpha=0.4,
                color=color
            )

            ax.set_title(
                f"{scenario}: {title}"
            )

            ax.set_xlabel("Feature X1")
            ax.set_ylabel("Feature X2")

            ax.grid(alpha=0.3)

            ax.set_aspect(
                "equal",
                adjustable="box"
            )

        # =================================================
        # CONSISTENT AXIS LIMITS
        # =================================================

        combined = np.vstack(
            [
                source,
                target,
                transported
            ]
        )

        lower = combined.min(axis=0) - 0.5
        upper = combined.max(axis=0) + 0.5

        for ax in axes[row]:

            ax.set_xlim(
                lower[0],
                upper[0]
            )

            ax.set_ylim(
                lower[1],
                upper[1]
            )

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    df = pd.DataFrame(results)

    csv_path = (
        DATA_DIR /
        "distribution_shift_results.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # =====================================================
    # SAVE VISUALIZATION
    # =====================================================

    plt.tight_layout()

    plot_path = (
        VIS_DIR /
        "distribution_shift_analysis.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =====================================================
    # FINAL RESULTS
    # =====================================================

    print(
        "\n========== FINAL RESULTS =========="
    )

    print(
        df.to_string(index=False)
    )

    print(
        "\nResults saved:",
        csv_path
    )

    print(
        "Visualization saved:",
        plot_path
    )

    print(
        "\nDistribution shift analysis completed!"
    )


if __name__ == "__main__":

    run_experiment()
