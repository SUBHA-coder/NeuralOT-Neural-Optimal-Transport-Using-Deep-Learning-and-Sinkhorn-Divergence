# NeuralOT-AI: Final Research Evaluation

## 1. Distribution Matching

Original Sinkhorn divergence: 6.979126

Neural Sinkhorn divergence: 0.088098

Distribution mismatch reduction: 98.74%

## 2. Transport Cost

Classical Sinkhorn coupling cost: 14.757880

Neural displacement cost: 13.489193

These costs describe different transport mechanisms.

The classical method satisfies the discrete marginal
constraints, while the neural mapping only approximately
matches the target distribution.

A lower neural displacement cost does not prove
superior optimal transport performance.

## 3. Computational Scalability

Largest tested sample size: 1000

Classical Sinkhorn runtime: 6.834275 seconds

Neural inference runtime: 0.001014 seconds

Measured inference speedup: 6739.25x

This comparison excludes neural training time and
distribution-matching evaluation.

## 4. Regularization Analysis

Lowest-divergence regularization parameter: 0.01

Sinkhorn divergence: 0.056857

Transport cost: 14.079027

The selected lambda minimizes measured divergence
among the tested configurations.

This does not establish statistical optimality.

## 5. Distribution Shift

      scenario  before_sinkhorn  after_sinkhorn  improvement_percent  transport_cost  mean_difference  covariance_difference
        unseen         7.240222        0.064426            99.110168       13.825011         0.073047               0.422353
    mean_shift         7.623029        1.211482            84.107602       14.971946         1.328108               2.023213
variance_shift         7.432228        0.504042            93.218160       13.609102         0.228570               2.807950
combined_shift         7.804375        1.275102            83.661707       13.395305         1.156929               3.349648

Highest post-transport divergence scenario:
combined_shift

Post-transport divergence:
1.275102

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