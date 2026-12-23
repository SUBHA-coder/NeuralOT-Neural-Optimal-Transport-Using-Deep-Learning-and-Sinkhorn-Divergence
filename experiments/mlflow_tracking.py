import mlflow
import numpy as np
import pandas as pd

from pathlib import Path


# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualizations"

# SQLite tracking database
MLFLOW_DB = BASE_DIR / "mlflow.db"

# Configure MLflow SQLite backend
mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

EXPERIMENT_NAME = "NeuralOT-AI-Research"

mlflow.set_experiment(EXPERIMENT_NAME)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def log_file_if_exists(path):

    if path.exists():

        mlflow.log_artifact(str(path))

        print(f"Logged artifact: {path.name}")

    else:

        print(f"Skipping missing file: {path.name}")


def log_numeric_metrics(row, exclude_columns=None):

    if exclude_columns is None:
        exclude_columns = []

    for column, value in row.items():

        if column in exclude_columns:
            continue

        if pd.api.types.is_number(value):

            if np.isfinite(value):

                mlflow.log_metric(
                    str(column),
                    float(value)
                )


# =====================================================
# EXPERIMENT 1: NEURAL OT BASELINE
# =====================================================

def log_baseline():

    print("\n========== LOGGING NEURAL OT BASELINE ==========")

    metrics_path = DATA_DIR / "evaluation_metrics.npz"

    if not metrics_path.exists():

        print("Baseline metrics not found.")
        return

    with np.load(metrics_path) as metrics:

        with mlflow.start_run(
            run_name="Neural_OT_Baseline"
        ):

            mlflow.log_params({

                "model": "Residual Neural Transport",

                "input_dim": 2,

                "hidden_dim": 128,

                "hidden_layers": 3,

                "epochs": 300,

                "batch_size": 256,

                "learning_rate": 0.001,

                "lambda_transport": 0.01,

                "sinkhorn_blur": 0.5

            })

            for key in metrics.files:

                value = float(metrics[key])

                if np.isfinite(value):

                    mlflow.log_metric(
                        key,
                        value
                    )

            log_file_if_exists(
                MODEL_DIR / "neural_transport.pt"
            )

            log_file_if_exists(
                VIS_DIR / "training_loss.png"
            )

            log_file_if_exists(
                VIS_DIR / "neural_transport_evaluation.png"
            )

            log_file_if_exists(
                DATA_DIR / "training_history.npy"
            )

    print("Baseline logged successfully.")


# =====================================================
# EXPERIMENT 2: CLASSICAL VS NEURAL
# =====================================================

def log_classical_vs_neural():

    print("\n========== LOGGING CLASSICAL VS NEURAL ==========")

    csv_path = DATA_DIR / "classical_vs_neural.csv"

    if not csv_path.exists():

        print("Comparison results not found.")
        return

    df = pd.read_csv(csv_path)

    for _, row in df.iterrows():

        sample_size = int(row["sample_size"])

        with mlflow.start_run(
            run_name=f"Comparison_N_{sample_size}"
        ):

            mlflow.log_params({

                "experiment_type": "classical_vs_neural",

                "sample_size": sample_size,

                "classical_algorithm": "Sinkhorn",

                "neural_model": "Residual Neural Transport",

                "classical_regularization": 1.0

            })

            log_numeric_metrics(
                row,
                exclude_columns=["sample_size"]
            )

            log_file_if_exists(
                csv_path
            )

            log_file_if_exists(
                VIS_DIR / "runtime_comparison.png"
            )

    print("Classical vs Neural experiments logged.")


# =====================================================
# EXPERIMENT 3: REGULARIZATION STUDY
# =====================================================

def log_regularization_study():

    print("\n========== LOGGING REGULARIZATION STUDY ==========")

    csv_path = DATA_DIR / "regularization_results.csv"

    if not csv_path.exists():

        print("Regularization results not found.")
        return

    df = pd.read_csv(csv_path)

    for _, row in df.iterrows():

        lambda_value = float(row["lambda"])

        with mlflow.start_run(
            run_name=f"Regularization_Lambda_{lambda_value}"
        ):

            mlflow.log_params({

                "experiment_type": "regularization_study",

                "lambda_transport": lambda_value,

                "epochs": 200,

                "batch_size": 256,

                "learning_rate": 0.001

            })

            log_numeric_metrics(
                row,
                exclude_columns=["lambda"]
            )

            model_path = (
                MODEL_DIR /
                f"neural_transport_lambda_{lambda_value}.pt"
            )

            log_file_if_exists(model_path)

            log_file_if_exists(csv_path)

            log_file_if_exists(
                VIS_DIR / "regularization_training.png"
            )

            log_file_if_exists(
                VIS_DIR / "regularization_tradeoff.png"
            )

    print("Regularization study logged successfully.")


# =====================================================
# EXPERIMENT 4: DISTRIBUTION SHIFT
# =====================================================

def log_distribution_shift():

    print("\n========== LOGGING DISTRIBUTION SHIFT ==========")

    csv_path = DATA_DIR / "distribution_shift_results.csv"

    if not csv_path.exists():

        print("Distribution shift results not found.")
        return

    df = pd.read_csv(csv_path)

    for _, row in df.iterrows():

        scenario = row["scenario"]

        with mlflow.start_run(
            run_name=f"Distribution_Shift_{scenario}"
        ):

            mlflow.log_params({

                "experiment_type": "distribution_shift",

                "scenario": scenario,

                "model_lambda": 0.01,

                "test_samples": 1000,

                "model_type": "Neural Transport"

            })

            log_numeric_metrics(
                row,
                exclude_columns=["scenario"]
            )

            log_file_if_exists(csv_path)

            log_file_if_exists(
                VIS_DIR / "distribution_shift_analysis.png"
            )

    print("Distribution shift experiments logged.")


# =====================================================
# MAIN
# =====================================================

def main():

    print("========== NEURALOT-AI MLFLOW TRACKING ==========")

    print("\nTracking URI:", mlflow.get_tracking_uri())

    print("Experiment:", EXPERIMENT_NAME)

    log_baseline()

    log_classical_vs_neural()

    log_regularization_study()

    log_distribution_shift()

    print("\n========== TRACKING COMPLETED ==========")

    print("All available research results logged.")

    print("\nLaunch MLflow using:")

    print(
        "mlflow ui --backend-store-uri ./mlruns --port 5000"
    )


if __name__ == "__main__":

    main()