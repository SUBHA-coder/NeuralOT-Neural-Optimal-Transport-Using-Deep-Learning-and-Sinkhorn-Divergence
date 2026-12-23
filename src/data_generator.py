import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VIS_DIR = BASE_DIR / "visualizations"

DATA_DIR.mkdir(exist_ok=True)
VIS_DIR.mkdir(exist_ok=True)


def generate_gaussian_mixture(
    n_samples,
    centers,
    std=0.5,
    seed=42
):
    """
    Generate samples from a 2D Gaussian mixture.

    Each Gaussian component receives approximately
    the same number of samples.
    """

    rng = np.random.default_rng(seed)

    centers = np.asarray(centers, dtype=float)

    n_components = len(centers)

    # Randomly assign samples to Gaussian components
    component_ids = rng.integers(
        low=0,
        high=n_components,
        size=n_samples
    )

    # Generate Gaussian noise
    noise = rng.normal(
        loc=0.0,
        scale=std,
        size=(n_samples, 2)
    )

    # Add corresponding Gaussian centers
    samples = centers[component_ids] + noise

    return samples.astype(np.float32)


def generate_distributions(n_samples=3000):

    # Source distribution: two Gaussian clusters
    source_centers = [
        [-2.0, 0.0],
        [2.0, 0.0]
    ]

    # Target distribution: three Gaussian clusters
    target_centers = [
        [-2.0, 3.0],
        [2.0, 3.0],
        [0.0, 5.0]
    ]

    source = generate_gaussian_mixture(
        n_samples=n_samples,
        centers=source_centers,
        std=0.6,
        seed=42
    )

    target = generate_gaussian_mixture(
        n_samples=n_samples,
        centers=target_centers,
        std=0.6,
        seed=123
    )

    return source, target


def visualize_distributions(source, target):

    plt.figure(figsize=(10, 7))

    plt.scatter(
        source[:, 0],
        source[:, 1],
        alpha=0.35,
        s=10,
        label="Source Distribution",
        color="blue"
    )

    plt.scatter(
        target[:, 0],
        target[:, 1],
        alpha=0.35,
        s=10,
        label="Target Distribution",
        color="red"
    )

    plt.title("NeuralOT-AI: Source vs Target Distributions")
    plt.xlabel("Feature X1")
    plt.ylabel("Feature X2")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.axis("equal")

    output_path = VIS_DIR / "source_target.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"Visualization saved: {output_path}")


def main():

    print("========== NEURAL OT DATA GENERATION ==========")

    source, target = generate_distributions()

    print("\nSource shape:", source.shape)
    print("Target shape:", target.shape)

    print("\nSource mean:", source.mean(axis=0))
    print("Target mean:", target.mean(axis=0))

    print("\nSource covariance:")
    print(np.cov(source.T))

    print("\nTarget covariance:")
    print(np.cov(target.T))

    # Save datasets
    np.save(DATA_DIR / "source.npy", source)
    np.save(DATA_DIR / "target.npy", target)

    print("\nDatasets saved successfully.")

    visualize_distributions(source, target)


if __name__ == "__main__":
    main()