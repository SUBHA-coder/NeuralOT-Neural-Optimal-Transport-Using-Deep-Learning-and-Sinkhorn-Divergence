
# NeuralOT-AI: Research Documentation

## Neural Optimal Transport Through Residual Neural Networks and Sinkhorn Divergence

### Abstract

Optimal Transport provides a mathematical framework for comparing probability distributions and determining how probability mass can be transferred between them at minimum cost.

However, classical discrete optimal transport algorithms may become computationally expensive as the number of samples increases.

NeuralOT-AI investigates an alternative approach in which a residual neural network learns a deterministic transport mapping between source and target probability distributions.

The model is optimized using a differentiable Sinkhorn divergence objective combined with squared displacement regularization.

Experiments investigate distribution alignment, transport cost, computational scalability, regularization sensitivity, and robustness under distribution shift.

On the evaluated synthetic Gaussian mixtures, the neural model reduced Sinkhorn divergence from 6.979126 to 0.088098, corresponding to a 98.74% reduction.

The experiments also demonstrated substantial neural inference speed advantages compared with solving a new discrete Sinkhorn problem.

However, distribution shifts reduced alignment quality, highlighting limitations in generalization.

---

# 1. Introduction

Optimal Transport is an important mathematical framework connecting probability theory, geometry, optimization, and machine learning.

It provides a principled way to compare probability distributions by considering the minimum cost required to transform one distribution into another.

Unlike conventional distance measures that compare individual samples or probability densities directly, optimal transport incorporates the geometry of the underlying space.

Applications include:

- Generative modeling
- Domain adaptation
- Distribution alignment
- Computer vision
- Scientific machine learning
- Statistical inference

The primary challenge is that classical optimal transport methods often require constructing and optimizing transport plans between large numbers of samples.

Neural Optimal Transport investigates whether parameterized neural mappings can provide reusable approximations to transport transformations.

---

# 2. Mathematical Foundations

## 2.1 Probability Measures

Let:

P and Q

represent probability distributions defined on a measurable space.

In this project, both distributions are defined over:

R²

A random variable X follows the source distribution:

X ~ P

A random variable Y follows the target distribution:

Y ~ Q

The objective is to construct a transformation that maps samples from P into a distribution resembling Q.

---

## 2.2 Gaussian Mixture Models

The synthetic distributions are generated using Gaussian mixtures.

A Gaussian mixture distribution is:

P(x) = Σₖ wₖ N(x | μₖ, Σₖ)

where:

- wₖ represents the mixture weight.
- μₖ represents the mean vector.
- Σₖ represents the covariance matrix.
- K represents the number of Gaussian components.

The mixture weights satisfy:

Σₖ wₖ = 1

### Source Distribution

The source contains two Gaussian components:

μ₁ = [-2, 0]

μ₂ = [2, 0]

### Target Distribution

The target contains three Gaussian components:

μ₁ = [-2, 3]

μ₂ = [2, 3]

μ₃ = [0, 5]

The standard deviation of each component is:

σ = 0.6

The component covariance matrix is:

Σ = 0.36 I

where I is the 2 × 2 identity matrix.

This creates a nonlinear distribution-matching problem because the source and target have different mixture structures.

---

# 3. Classical Optimal Transport

## 3.1 Kantorovich Formulation

The Kantorovich formulation seeks a joint probability distribution π over source and target samples.

The optimization problem is:

minimize Eπ[c(X,Y)]

subject to:

π having marginals P and Q.

For squared Euclidean transportation cost:

c(x,y) = ||x-y||²

The squared Wasserstein-2 distance is:

W₂²(P,Q) = inf Eπ[||X-Y||²]

The infimum is taken over all valid couplings.

---

## 3.2 Discrete Optimal Transport

Given source samples:

X = {x₁, x₂, ..., xₙ}

and target samples:

Y = {y₁, y₂, ..., yₘ}

we define a transportation cost matrix:

Cᵢⱼ = ||xᵢ-yⱼ||²

For 500 source and 500 target samples:

C ∈ R^(500×500)

The transport plan is:

π ∈ R^(500×500)

The discrete optimization problem is:

minimize Σᵢⱼ πᵢⱼ Cᵢⱼ

subject to:

π1 = a

πᵀ1 = b

πᵢⱼ ≥ 0

where a and b represent source and target probability weights.

---

## 3.3 Entropic Regularization

The project uses entropy-regularized optimal transport.

The objective is:

minimize:

Σᵢⱼ πᵢⱼ Cᵢⱼ
+
ε Σᵢⱼ πᵢⱼ(log πᵢⱼ - 1)

subject to valid marginal constraints.

The regularization parameter ε controls the smoothness of the coupling.

Larger regularization generally produces more diffuse transport plans.

Smaller regularization approaches the unregularized transport objective but may increase numerical difficulty.

---

## 3.4 Sinkhorn Algorithm

The Sinkhorn algorithm solves entropy-regularized optimal transport using iterative matrix scaling.

Define the Gibbs kernel:

Kᵢⱼ = exp(-Cᵢⱼ/ε)

The transport plan can be represented as:

π = diag(u) K diag(v)

The scaling vectors are updated iteratively:

u = a / (Kv)

v = b / (Kᵀu)

where division is elementwise.

The iterations enforce the marginal constraints.

NeuralOT-AI uses the numerically stable logarithmic Sinkhorn implementation available through Python Optimal Transport.

### Experimental Results

Number of source samples: 500

Number of target samples: 500

Cost matrix dimensions: 500 × 500

Total transported mass: 1.000000

Transport cost: 14.757880

Source marginal error: approximately 4.34 × 10⁻¹⁸

Target marginal error: approximately 2.73 × 10⁻¹¹

The small marginal errors confirm that the computed coupling closely satisfies the prescribed probability weights.

---

# 4. Neural Optimal Transport

## 4.1 Neural Transport Mapping

The neural network learns a deterministic transformation:

Tθ: R² → R²

The mapping is parameterized by neural network weights θ.

The architecture uses a residual formulation:

Tθ(x) = x + fθ(x)

where fθ predicts the displacement of each input point.

Residual mappings provide a convenient parameterization because the network learns how far and in which direction samples should move.

---

## 4.2 Neural Network Architecture

The model contains:

Input dimension: 2

Hidden dimension: 128

Hidden layers: 3

Activation: Tanh

Output dimension: 2

Trainable parameters: 33,666

For a hidden layer:

hₖ₊₁ = tanh(Wₖhₖ + bₖ)

The final layer predicts displacement:

dθ(x) = Wout h + bout

The transported sample is:

Tθ(x) = x + dθ(x)

---

# 5. Sinkhorn Divergence

## 5.1 Motivation

Entropy-regularized optimal transport provides a smooth approximation to optimal transport.

However, the regularized transport cost between a distribution and itself is generally nonzero.

Sinkhorn divergence corrects this entropic bias.

Define the regularized transport functional:

OTε(P,Q)

The Sinkhorn divergence is:

Sε(P,Q) =
OTε(P,Q)
---------

0.5 OTε(P,P)
-------------

0.5 OTε(Q,Q)

This provides a differentiable measure of distribution discrepancy.

The project uses GeomLoss with:

loss = sinkhorn

p = 2

blur = 0.5

debias = True

GeomLoss uses its own cost normalization and regularization parameterization.

Therefore, its Sinkhorn divergence values should not be interpreted as directly equivalent to the classical POT transport cost.

---

# 6. Neural Training Objective

The training objective is:

L(θ) =
Sε(Tθ#P,Q)
+
λ E[||Tθ(X)-X||²]

The first term encourages distribution matching.

The second term penalizes excessive movement.

The parameter λ determines the relative importance of transportation cost.

### Optimization Configuration

Optimizer: Adam

Learning rate: 0.001

Epochs: 300

Batch size: 256

Transport regularization: 0.01

Training framework: PyTorch

Loss implementation: GeomLoss

### Optimization Procedure

1. Sample a minibatch from the source distribution.
2. Sample a minibatch from the target distribution.
3. Apply the neural transport mapping.
4. Compute Sinkhorn divergence.
5. Compute squared displacement cost.
6. Combine both losses.
7. Calculate gradients through automatic differentiation.
8. Update parameters using Adam.

---

# 7. Neural Training Results

At epoch 25:

Total loss: 0.538644

Sinkhorn divergence: 0.366739

Transport cost: 17.190495

At epoch 300:

Total loss: 0.189155

Sinkhorn divergence: 0.059323

Transport cost: 12.983253

The reported total loss decreased by approximately 64.9%.

Because training uses random minibatches, the loss is not expected to decrease monotonically.

---

# 8. Distribution Matching Evaluation

The trained model was evaluated on 500 source and target samples.

### Results

Original Sinkhorn divergence:

6.979126

Neural Sinkhorn divergence:

0.088098

Distribution mismatch reduction:

98.74%

Mean difference:

0.270541

Covariance difference:

0.559081

The results demonstrate substantial distribution alignment improvement on the evaluated samples.

However, low divergence does not guarantee exact optimal transport.

---

# 9. Classical vs Neural Transport

## 9.1 Transport Cost

Classical Sinkhorn coupling cost:

14.757880

Neural displacement cost:

13.489193

The neural displacement cost was numerically lower.

However, the methods solve different constrained optimization problems.

The classical coupling satisfies the discrete marginal constraints.

The neural mapping only approximately matches the target distribution.

Therefore, lower displacement cost cannot be interpreted as proof of superior optimal transport.

---

## 9.2 Computational Complexity

Classical discrete Sinkhorn constructs a pairwise cost matrix.

Memory complexity:

O(N²)

For a fixed neural network architecture, inference scales approximately linearly with the number of input samples:

O(N)

The neural network avoids constructing a full pairwise cost matrix during inference.

However, training requires substantial computation and differentiable distribution matching.

---

## 9.3 Runtime Results

| Samples | Classical Runtime | Neural Inference |
| ------- | ----------------: | ---------------: |
| 100     |          0.087755 |         0.000183 |
| 250     |          0.358312 |         0.000581 |
| 500     |          2.182065 |         0.000524 |
| 1000    |          6.834275 |         0.001014 |

At 1,000 samples:

Measured speedup ≈ 6,740×

This result compares classical solver execution with pretrained neural inference.

It excludes training time and distribution-matching evaluation.

The measurements should not be interpreted as an end-to-end speedup.

---

# 10. Regularization Sensitivity

The project investigates:

λ ∈ {0, 0.001, 0.01, 0.1, 1.0}

### Results

| Lambda | Sinkhorn Divergence | Transport Cost |
| ------ | ------------------: | -------------: |
| 0.000  |            0.057960 |      14.652175 |
| 0.001  |            0.057598 |      14.593382 |
| 0.010  |            0.056857 |      14.079027 |
| 0.100  |            0.234518 |      10.019358 |
| 1.000  |            3.291796 |       1.462924 |

### Interpretation

Small regularization values prioritize distribution matching.

Large regularization values strongly discourage movement.

At λ = 1.0, displacement cost was low, but distribution mismatch was substantially higher.

Among the tested configurations, λ = 0.01 achieved the lowest Sinkhorn divergence.

This finding is based on the experimental configuration and does not establish a universally optimal regularization value.

---

# 11. Distribution Shift and Generalization

Distribution shift occurs when the probability distribution encountered during evaluation differs from the distribution used during training.

The project evaluates four scenarios.

## 11.1 Unseen Samples

Fresh samples are generated from the original source and target distributions.

Before Sinkhorn:

7.240222

After Sinkhorn:

0.064426

Improvement:

99.11%

This indicates strong generalization to new samples drawn from the original distributions.

## 11.2 Mean Shift

The source Gaussian centers are shifted horizontally.

Before Sinkhorn:

7.623029

After Sinkhorn:

1.211482

Improvement:

84.11%

Mean difference:

1.328108

The increased divergence indicates reduced alignment quality.

## 11.3 Variance Shift

The source standard deviation increases from:

0.6 to 1.2

Before Sinkhorn:

7.432228

After Sinkhorn:

0.504042

Improvement:

93.22%

Covariance difference:

2.807950

The model still improves distribution alignment, but covariance mismatch increases.

## 11.4 Combined Shift

Both source cluster locations and variance change.

Before Sinkhorn:

7.804375

After Sinkhorn:

1.275102

Improvement:

83.66%

Covariance difference:

3.349648

This scenario produced the highest post-transport Sinkhorn divergence among the tested shifts.

---

# 12. Experiment Tracking

MLflow is used to organize the research experiments.

Tracking backend:

SQLite

Database:

mlflow.db

Experiment name:

NeuralOT-AI-Research

Tracked experiment groups:

1. Neural transport baseline
2. Classical versus neural comparison
3. Regularization sensitivity
4. Distribution shift

Tracked information includes:

- Model parameters
- Training configurations
- Evaluation metrics
- Model checkpoints
- CSV results
- Visualization artifacts

---

# 13. Research Findings

The experiments support the following conclusions.

### Finding 1: Neural Distribution Matching

A residual neural network can learn a useful nonlinear mapping between synthetic probability distributions.

### Finding 2: Differentiable Optimal Transport Objectives

Sinkhorn divergence provides a practical differentiable objective for neural distribution matching.

### Finding 3: Computational Efficiency

Pretrained neural transport inference can be substantially faster than solving a new discrete Sinkhorn problem.

### Finding 4: Regularization Trade-off

Transport-cost regularization controls the trade-off between minimizing movement and achieving distribution alignment.

### Finding 5: Generalization Limitations

A learned mapping can generalize to fresh samples from its training distribution while becoming less accurate under distribution shift.

---

# 14. Research Limitations

The study has several limitations.

1. Experiments use synthetic two-dimensional Gaussian mixtures.
2. Only a limited number of random seeds were evaluated.
3. The neural mapping is not guaranteed to recover the exact Monge optimal transport map.
4. The regularization experiment evaluates distributions used during training.
5. Computational comparisons exclude neural training costs.
6. The classical and neural methods have different feasibility constraints.
7. Distribution-shift experiments retain a fixed target distribution.
8. Statistical confidence intervals were not calculated.
9. Higher-dimensional and real-world datasets were not evaluated.

---

# 15. Future Research Directions

## 15.1 Input Convex Neural Networks

Investigate transport maps parameterized as gradients of convex potentials.

For suitable absolutely continuous source distributions and quadratic transport cost, Brenier's theorem motivates maps of the form:

T(x) = ∇φ(x)

where φ is convex.

## 15.2 Higher-Dimensional Transport

Extend experiments from R² to higher-dimensional feature spaces.

Investigate how transport quality and computational cost change with dimensionality.

## 15.3 Conditional Optimal Transport

Learn transport mappings conditioned on contextual variables.

This could support domain adaptation and conditional generative modeling.

## 15.4 Statistical Evaluation

Repeat experiments across multiple random seeds.

Report:

- Mean performance
- Standard deviation
- Confidence intervals
- Runtime variability

## 15.5 Real-World Applications

Potential research extensions include:

- Domain adaptation
- Generative modeling
- Scientific data alignment
- Distribution shift correction
- Multimodal distribution matching

---

# 16. Final Conclusion

NeuralOT-AI demonstrates how optimal transport theory can be combined with deep learning to learn reusable transformations between probability distributions.

The project integrates classical Sinkhorn optimization, residual neural networks, differentiable Sinkhorn divergence, regularization analysis, computational benchmarking, and distribution-shift evaluation.

The experiments demonstrate strong distribution alignment on synthetic Gaussian mixtures and substantial computational advantages during pretrained neural inference.

At the same time, the results reveal important limitations.

Neural transport does not automatically guarantee exact optimality, and performance can deteriorate when the source distribution changes.

These findings motivate further investigation into mathematically constrained neural transport architectures, higher-dimensional datasets, and statistically rigorous evaluation.

---

# Research Project

NeuralOT-AI

Neural Optimal Transport Using Deep Learning and Sinkhorn Divergence

Author: Subhadip Das

Research Areas:

Applied Mathematics, Probability Theory, Optimal Transport, Deep Learning, Scientific Machine Learning
