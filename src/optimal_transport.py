import numpy as np
import matplotlib.pyplot as plt
import ot

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
VIS_DIR = BASE_DIR / "visualizations"

VIS_DIR.mkdir(exist_ok=True)


def load_data(n_samples=500):

    source = np.load(DATA_DIR / "source.npy")
    target = np.load(DATA_DIR / "target.npy")

    # Use reproducible random subsets
    rng = np.random.default_rng(42)

    source_idx = rng.choice(
        len(source),
        size=n_samples,
        replace=False
    )

    target_idx = rng.choice(
        len(target),
        size=n_samples,
        replace=False
    )

    source = source[source_idx].astype(np.float64)
    target = target[target_idx].astype(np.float64)

    return source, target


def compute_cost_matrix(source, target):

    # Squared Euclidean distance
    cost_matrix = ot.dist(
        source,
        target,
        metric="sqeuclidean"
    )

    return cost_matrix


def compute_sinkhorn_transport(cost_matrix, reg=1.0):

    n_source, n_target = cost_matrix.shape

    # Uniform probability weights
    a = np.ones(n_source) / n_source
    b = np.ones(n_target) / n_target

    # Numerically stable Sinkhorn solver
    transport_plan = ot.sinkhorn(
        a,
        b,
        cost_matrix,
        reg=reg,
        method="sinkhorn_log",
        numItermax=3000,
        stopThr=1e-9
    )

    return transport_plan, a, b


def calculate_transport_cost(transport_plan, cost_matrix):

    return np.sum(transport_plan * cost_matrix)


def visualize_transport(source, target, transport_plan):

    plt.figure(figsize=(11, 8))

    plt.scatter(
        source[:, 0],
        source[:, 1],
        color="blue",
        alpha=0.7,
        s=15,
        label="Source"
    )

    plt.scatter(
        target[:, 0],
        target[:, 1],
        color="red",
        alpha=0.7,
        s=15,
        label="Target"
    )

    # Display strongest transport connections
    n_connections = 100

    flat_indices = np.argsort(
        transport_plan.ravel()
    )[-n_connections:]

    rows, cols = np.unravel_index(
        flat_indices,
        transport_plan.shape
    )

    max_weight = transport_plan.max()

    for i, j in zip(rows, cols):

        weight = transport_plan[i, j]

        plt.plot(
            [source[i, 0], target[j, 0]],
            [source[i, 1], target[j, 1]],
            color="green",
            alpha=0.1 + 0.6 * weight / max_weight,
            linewidth=0.7
        )

    plt.title("NeuralOT-AI: Sinkhorn Optimal Transport")

    plt.xlabel("Feature X1")
    plt.ylabel("Feature X2")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.axis("equal")

    output_path = VIS_DIR / "sinkhorn_transport.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"\nVisualization saved: {output_path}")


def main():

    print("========== CLASSICAL OPTIMAL TRANSPORT ==========")

    source, target = load_data()

    print("\nSource shape:", source.shape)
    print("Target shape:", target.shape)

    cost_matrix = compute_cost_matrix(source, target)

    print("\nCost matrix shape:", cost_matrix.shape)

    print("Minimum pairwise cost:", cost_matrix.min())
    print("Maximum pairwise cost:", cost_matrix.max())

    transport_plan, a, b = compute_sinkhorn_transport(
        cost_matrix,
        reg=1.0
    )

    transport_cost = calculate_transport_cost(
        transport_plan,
        cost_matrix
    )

    print("\n========== SINKHORN RESULTS ==========")

    print("Transport plan shape:", transport_plan.shape)

    print("Total transported mass:", transport_plan.sum())

    print("Transport cost:", transport_cost)

    print(
        "Source marginal error:",
        np.max(np.abs(transport_plan.sum(axis=1) - a))
    )

    print(
        "Target marginal error:",
        np.max(np.abs(transport_plan.sum(axis=0) - b))
    )

    # Save transport plan and baseline metrics
    np.save(
        DATA_DIR / "sinkhorn_plan.npy",
        transport_plan
    )

    np.savez(
        DATA_DIR / "sinkhorn_baseline.npz",
        transport_cost=transport_cost,
        regularization=1.0,
        n_samples=len(source)
    )

    visualize_transport(
        source,
        target,
        transport_plan
    )

    print("\nClassical Optimal Transport completed!")


if __name__ == "__main__":
    main()