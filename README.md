
# NeuralOT-AI

## Neural Optimal Transport Using Deep Learning and Sinkhorn Divergence

NeuralOT-AI is a research-oriented machine learning project that investigates how neural networks can learn transport mappings between probability distributions.

The project combines optimal transport theory, probability, linear algebra, Wasserstein geometry, and deep learning to study distribution matching, transportation cost, computational efficiency, and robustness under distribution shift.

A residual neural network is trained using Sinkhorn divergence and transport-cost regularization. Its performance is evaluated against classical entropy-regularized optimal transport using the Sinkhorn algorithm.

## 1. Research Objective

The central research question is:

**Can neural networks learn computationally efficient transport mappings between complex probability distributions while maintaining distribution alignment and generalizing to unseen samples?**

The project investigates:

- Neural distribution matching
- Classical versus neural optimal transport
- Sinkhorn divergence optimization
- Transportation cost minimization
- Regularization sensitivity
- Computational scalability
- Generalization under distribution shift

## 2. Technology Stack

- Python 3.12
- PyTorch
- NumPy
- Pandas
- SciPy
- Python Optimal Transport (POT)
- GeomLoss
- Matplotlib
- Scikit-learn
- MLflow

## 3. Mathematical Foundation

### Optimal Transport

Given two probability distributions P and Q, optimal transport seeks a coupling that minimizes transportation cost.

The squared 2-Wasserstein distance is:

W₂²(P,Q) = inf E[||X-Y||²]

where the infimum is taken over all couplings with marginals P and Q.

### Neural Transport

Instead of calculating a transport coupling for every new dataset, NeuralOT-AI learns a parameterized transport mapping:

Tθ(x) = x + fθ(x)

where:

- x is the source sample.
- fθ is a neural network.
- Tθ(x) is the transported sample.
- θ represents trainable parameters.

### Training Objective

The neural network minimizes:

L(θ) = Sε(Tθ#P,Q) + λ E[||Tθ(X)-X||²]

where:

- Sε is Sinkhorn divergence.
- λ controls transport-cost regularization.
- Tθ#P is the pushforward of P through the neural mapping.

The objective balances distribution alignment and transportation cost.

This formulation learns an approximate transport mapping. It does not guarantee recovery of the exact optimal transport map.

## 4. Project Architecture

Source Probability Distribution
          |
          v
Gaussian Mixture Data Generation
          |
          v
Residual Neural Transport Network
          |
          v
Transported Probability Distribution
          |
          v
Sinkhorn Divergence Calculation
          |
          v
Transport Cost Regularization
          |
          v
Combined Training Objective
          |
          v
PyTorch Automatic Differentiation
          |
          v
Adam Optimization
          |
          v
Trained Neural Transport Model
          |
          v
Research Evaluation
          |
          +-- Classical Sinkhorn Comparison
          |
          +-- Regularization Sensitivity
          |
          +-- Distribution Shift Analysis
          |
          +-- Computational Scalability
          |
          +-- MLflow Experiment Tracking

## 5. Neural Network Architecture

The neural transport model uses a residual multilayer perceptron.

Architecture:

Input Layer: 2 features

Hidden Layer 1: 128 neurons + Tanh

Hidden Layer 2: 128 neurons + Tanh

Hidden Layer 3: 128 neurons + Tanh

Output Layer: 2 displacement values

Residual Connection:

Output = Input + Predicted Displacement

Total trainable parameters: 33,666

The residual architecture allows the model to learn how source samples should move toward the target distribution.

## 6. Dataset

The project uses synthetic two-dimensional Gaussian mixture distributions.

### Source Distribution

Two Gaussian components centered approximately at:

(-2, 0)

(2, 0)

### Target Distribution

Three Gaussian components centered approximately at:

(-2, 3)

(2, 3)

(0, 5)

Each distribution contains 3,000 generated samples.

The component standard deviation is 0.6.

Synthetic distributions provide a controlled environment for studying transport behavior.

## 7. Installation

Clone the repository:

```bash
git clone <repository-url>
cd NeuralOT-AI
```

Create a Python virtual environment:

```powershell
py -3.12 -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## 8. Running the Project

### Step 1: Generate Distributions

```powershell
python -m src.data_generator
```

### Step 2: Classical Optimal Transport

```powershell
python -m src.optimal_transport
```

### Step 3: Verify Neural Architecture

```powershell
python -m src.neural_transport
```

### Step 4: Train Neural Transport

```powershell
python -m src.train
```

### Step 5: Evaluate Neural Transport

```powershell
python -m src.evaluate
```

### Step 6: Classical vs Neural Comparison

```powershell
python -m experiments.classical_vs_neural
```

### Step 7: Regularization Study

```powershell
python -m experiments.regularization_study
```

### Step 8: Distribution Shift Analysis

```powershell
python -m experiments.distribution_shift
```

### Step 9: MLflow Tracking

```powershell
python -m experiments.mlflow_tracking
```

Launch MLflow:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Step 10: Final Research Evaluation

```powershell
python -m experiments.final_evaluation
```

## 9. Experimental Results

### Distribution Matching

| Metric                          |   Result |
| ------------------------------- | -------: |
| Original Sinkhorn divergence    | 6.979126 |
| Neural Sinkhorn divergence      | 0.088098 |
| Distribution mismatch reduction |   98.74% |
| Mean difference                 | 0.270541 |
| Covariance difference           | 0.559081 |

The trained neural network substantially reduced distribution mismatch on the evaluated samples.

### Transport Cost

| Method                      |      Cost |
| --------------------------- | --------: |
| Classical Sinkhorn coupling | 14.757880 |
| Neural displacement mapping | 13.489193 |

These costs represent different transport mechanisms.

The classical method satisfies the discrete marginal constraints, while the neural method approximately matches the target distribution.

Therefore, the lower neural displacement cost does not establish superiority over classical optimal transport.

### Computational Scalability

| Samples | Classical Sinkhorn | Neural Inference |
| ------- | -----------------: | ---------------: |
| 100     |         0.087755 s |       0.000183 s |
| 250     |         0.358312 s |       0.000581 s |
| 500     |         2.182065 s |       0.000524 s |
| 1000    |         6.834275 s |       0.001014 s |

At 1,000 samples, neural inference was approximately 6,740 times faster than solving the classical Sinkhorn problem.

This comparison excludes neural training and distribution-matching evaluation.

### Regularization Sensitivity

| Lambda | Sinkhorn Divergence | Transport Cost |
| ------ | ------------------: | -------------: |
| 0.000  |            0.057960 |      14.652175 |
| 0.001  |            0.057598 |      14.593382 |
| 0.010  |            0.056857 |      14.079027 |
| 0.100  |            0.234518 |      10.019358 |
| 1.000  |            3.291796 |       1.462924 |

Lambda = 0.01 achieved the lowest divergence among the tested configurations.

### Distribution Shift Analysis

| Scenario       | Before Sinkhorn | After Sinkhorn | Improvement |
| -------------- | --------------: | -------------: | ----------: |
| Unseen         |        7.240222 |       0.064426 |      99.11% |
| Mean Shift     |        7.623029 |       1.211482 |      84.11% |
| Variance Shift |        7.432228 |       0.504042 |      93.22% |
| Combined Shift |        7.804375 |       1.275102 |      83.66% |

The model generalized well to unseen samples from the original distributions.

Performance deteriorated under shifted distributions, particularly when source cluster locations changed.

## 10. Experiment Tracking

MLflow is used to organize:

- Neural transport baseline metrics
- Classical versus neural comparisons
- Regularization experiments
- Distribution-shift experiments
- Model checkpoints
- Research visualizations

Experiment name:

NeuralOT-AI-Research

Tracking backend:

SQLite

## 11. Research Conclusions

1. Neural networks can learn useful deterministic mappings between probability distributions.
2. Sinkhorn divergence provides a differentiable objective for distribution matching.
3. Residual neural networks can learn nonlinear transport transformations.
4. Neural inference can be considerably faster than repeatedly solving discrete optimal transport problems.
5. Transport-cost regularization introduces a trade-off between displacement minimization and distribution alignment.
6. Distribution shift can substantially reduce the quality of a learned transport mapping.

## 12. Limitations

- Experiments use synthetic two-dimensional distributions.
- Results are based on limited random seeds.
- The neural mapping is not guaranteed to be the exact optimal transport map.
- The regularization study uses training-data evaluation.
- Runtime comparisons exclude neural training cost.
- Shift experiments use a fixed target distribution.
- Larger-scale and higher-dimensional evaluation remains necessary.

## 13. Future Research

Potential extensions include:

- Input Convex Neural Networks
- Neural Monge map estimation
- Wasserstein-2 estimation
- Higher-dimensional optimal transport
- Conditional optimal transport
- Domain adaptation
- Unbalanced optimal transport
- Multiple-seed statistical evaluation
- GPU acceleration
- Real-world distribution alignment

## 14. Project Status

Core implementation: Completed

Neural training: Completed

Classical comparison: Completed

Regularization study: Completed

Distribution shift analysis: Completed

MLflow integration: Completed

Research evaluation: Implemented

## Author

Subhadip Das

Software Engineer | Applied Machine Learning | Deep Learning | Applied Mathematics
