import numpy as np
import pandas as pd

from pathlib import Path


# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# =====================================================
# LOAD EXPERIMENT RESULTS
# =====================================================

def load_results():

    required_files = {
        "evaluation": DATA_DIR / "evaluation_metrics.npz",
        "comparison": DATA_DIR / "classical_vs_neural.csv",
        "regularization": DATA_DIR / "regularization_results.csv",
        "distribution_shift": DATA_DIR / "distribution_shift_results.csv"
    }

    for name, path in required_files.items():

        if not path.exists():

            raise FileNotFoundError(
                f"Missing {name} results: {path}"
            )

    with np.load(required_files["evaluation"]) as data:

        evaluation = {
            key: float(data[key])
            for key in data.files
        }

    comparison = pd.read_csv(
        required_files["comparison"]
    )

    regularization = pd.read_csv(
        required_files["regularization"]
    )

    distribution_shift = pd.read_csv(
        required_files["distribution_shift"]
    )

    return (
        evaluation,
        comparison,
        regularization,
        distribution_shift
    )


# =====================================================
# FINAL RESEARCH EVALUATION
# =====================================================

def main():

    print("========== NEURALOT-AI FINAL RESEARCH EVALUATION ==========")

    (
        evaluation,
        comparison,
        regularization,
        distribution_shift
    ) = load_results()

    # =================================================
    # DISTRIBUTION MATCHING
    # =================================================

    source_div = evaluation["source_sinkhorn"]
    neural_div = evaluation["neural_sinkhorn"]

    improvement = (
        (source_div - neural_div) / source_div
    ) * 100

    print("\n========== DISTRIBUTION MATCHING ==========")

    print(f"Original Sinkhorn Divergence: {source_div:.6f}")
    print(f"Neural Sinkhorn Divergence: {neural_div:.6f}")
    print(f"Improvement: {improvement:.2f}%")

    # =================================================
    # TRANSPORT COST
    # =================================================

    classical_cost = evaluation["classical_cost"]
    neural_cost = evaluation["neural_transport_cost"]

    print("\n========== TRANSPORT COST ==========")

    print(f"Classical Sinkhorn Cost: {classical_cost:.6f}")
    print(f"Neural Displacement Cost: {neural_cost:.6f}")

    # =================================================
    # COMPUTATIONAL SCALABILITY
    # =================================================

    comparison = comparison.sort_values(
        "sample_size"
    )

    largest = comparison.iloc[-1]

    speedup = (
        largest["classical_time"]
        / largest["neural_time"]
    )

    print("\n========== COMPUTATIONAL SCALABILITY ==========")

    print(f"Largest Sample Size: {int(largest['sample_size'])}")

    print(
        f"Classical Time: {largest['classical_time']:.6f} sec"
    )

    print(
        f"Neural Inference Time: {largest['neural_time']:.6f} sec"
    )

    print(f"Measured Speedup: {speedup:.2f}x")

    # =================================================
    # REGULARIZATION ANALYSIS
    # =================================================

    best_row = regularization.loc[
        regularization["sinkhorn_divergence"].idxmin()
    ]

    best_lambda = best_row["lambda"]

    print("\n========== REGULARIZATION ANALYSIS ==========")

    print(f"Lowest-divergence Lambda: {best_lambda}")

    print(
        f"Sinkhorn Divergence: "
        f"{best_row['sinkhorn_divergence']:.6f}"
    )

    print(
        f"Transport Cost: "
        f"{best_row['transport_cost']:.6f}"
    )

    # =================================================
    # DISTRIBUTION SHIFT ANALYSIS
    # =================================================

    print("\n========== DISTRIBUTION SHIFT ==========")

    print(
        distribution_shift.to_string(index=False)
    )

    worst_shift = distribution_shift.loc[
        distribution_shift["after_sinkhorn"].idxmax()
    ]

    print(
        "\nHighest Post-Transport Divergence:",
        worst_shift["scenario"]
    )

    print(
        "Divergence:",
        f"{worst_shift['after_sinkhorn']:.6f}"
    )

    # =================================================
    # GENERATE RESEARCH REPORT
    # =================================================

    report = f"""
# NeuralOT-AI: Final Research Evaluation

## 1. Distribution Matching

Original Sinkhorn divergence: {source_div:.6f}

Neural Sinkhorn divergence: {neural_div:.6f}

Distribution mismatch reduction: {improvement:.2f}%

## 2. Transport Cost

Classical Sinkhorn coupling cost: {classical_cost:.6f}

Neural displacement cost: {neural_cost:.6f}

These costs describe different transport mechanisms.

The classical method satisfies the discrete marginal
constraints, while the neural mapping only approximately
matches the target distribution.

A lower neural displacement cost does not prove
superior optimal transport performance.

## 3. Computational Scalability

Largest tested sample size: {int(largest['sample_size'])}

Classical Sinkhorn runtime: {largest['classical_time']:.6f} seconds

Neural inference runtime: {largest['neural_time']:.6f} seconds

Measured inference speedup: {speedup:.2f}x

This comparison excludes neural training time and
distribution-matching evaluation.

## 4. Regularization Analysis

Lowest-divergence regularization parameter: {best_lambda}

Sinkhorn divergence: {best_row['sinkhorn_divergence']:.6f}

Transport cost: {best_row['transport_cost']:.6f}

The selected lambda minimizes measured divergence
among the tested configurations.

This does not establish statistical optimality.

## 5. Distribution Shift

{distribution_shift.to_string(index=False)}

Highest post-transport divergence scenario:
{worst_shift['scenario']}

Post-transport divergence:
{worst_shift['after_sinkhorn']:.6f}

## 6. Research Conclusions

1. Neural transport substantially improved distribution
   alignment on the tested Gaussian mixtures.

2. A residual neural network learned a deterministic
   nonlinear mapping between distributions.

3. Neural inference was substantially faster than
   solving a fresh discrete Sinkhorn problem.

4. Regularization controlled the trade-off between
   displacement cost and distribution alignment.

5. Distribution shifts reduced transport quality,
   particularly when cluster locations changed.

## 7. Limitations

- Experiments use synthetic two-dimensional data.
- The neural model is not guaranteed to recover
  the exact optimal transport map.
- Runtime measurements exclude neural training.
- Results are based on limited random seeds.
- The regularization study evaluates training data.
- Distribution-shift experiments retain a fixed target.

## 8. Future Research

- Independent held-out validation
- Multiple random-seed experiments
- Higher-dimensional probability distributions
- Neural Monge map estimation
- Input-convex neural networks
- Wasserstein-2 estimation
- Statistical confidence intervals
"""

    report_path = (
        REPORT_DIR /
        "final_research_evaluation.md"
    )

    report_path.write_text(
        report.strip(),
        encoding="utf-8"
    )

    print("\n========== REPORT GENERATED ==========")

    print("Report saved:", report_path)

    print("\nFinal research evaluation completed!")


if __name__ == "__main__":
    main()