# Federated Learning for Multi-Site Smart Buildings

Comparing **FedAvg**, **FedProx**, and **SCAFFOLD** under increasing data heterogeneity, simulated across a portfolio of 20 sites using [Flower](https://flower.ai/).

## Why this project

Imagine a company that operates 20 buildings, branches, or plants. Each site collects its own operational data — sensor readings, usage patterns, equipment behavior — and each site's data looks a bit different, because a warehouse behaves differently from an office, and a branch in one city sees different patterns than one in another. No single site has enough data (or the right variety of data) to train a good model alone, but no one wants to ship raw data to a central server either, for privacy, bandwidth, or contractual reasons.

**Federated learning (FL)** is a way to train one shared model across all these sites without moving the raw data: each site trains locally on its own data, and only the trained model updates (not the data) are sent to a central coordinator, which combines them into an improved shared model. This repeats over several rounds.

This project simulates that setting on FashionMNIST, treating each of 20 data partitions as a "site." It controls exactly how different the sites' data distributions are, and compares three FL algorithms that are designed to handle that heterogeneity differently.

This scenario connects to my own background before moving into AI: I worked with multi-branch banking and retail networks and commercial real estate portfolios, where every site is a bit different but decisions still need a consistent, portfolio-wide model — the same structural problem this project addresses technically.

## The core problem: non-IID data

In the easiest case, every site's data looks statistically similar (IID). In reality, it usually doesn't — this is called **non-IID data**, and it makes federated training harder: each site's local model tends to drift toward what's best for its own data, and naively averaging these drifted models can converge slowly or to a worse solution ("client drift").

To study this, the 20 sites' data is generated using a **Dirichlet distribution** (parameter α) over FashionMNIST's 10 classes:

- **α = 100** → almost IID. Every site sees roughly the same mix of classes.
- **α = 1** → moderate heterogeneity. Sites have noticeably different class proportions.
- **α = 0.01** → severe heterogeneity. Some sites see almost only 1–2 classes.

## Algorithms compared

- **FedAvg** — the baseline. Each site trains locally, and the server averages the resulting model weights, weighted by how much data each site has. Simple, but can struggle when data is very non-IID.
- **FedProx** — adds a *proximal term* to each site's local training loss, penalizing local models that drift too far from the current global model. The idea is to keep local updates "closer to home" so they aggregate more cleanly. Controlled by a strength parameter, μ.
- **SCAFFOLD** — instead of penalizing drift after the fact, it corrects each site's local gradient during training using *control variates* (one global, one per-site), which estimate and cancel out the direction of client drift. More mechanism than FedProx, and in principle more robust to heterogeneity.

## Experimental setup

- **Dataset:** FashionMNIST, partitioned across **20 simulated sites**
- **Heterogeneity levels:** α ∈ {100, 1, 0.01}
- **Rounds:** 15
- **Model:** small CNN classifier (see `pytorchexample/model.py`)
- **Framework:** [Flower](https://flower.ai/) 1.35, using the modern Message API (`ClientApp` / `ServerApp` / `Grid`)
- **FedProx:** μ = 0.1 (also tested at μ = 0.5, see Discussion)
- **Data note:** at α = 0.01, random partitioning can by chance leave a site with close to zero samples. `data.py` includes a safety-net step guaranteeing every site has a minimum number of samples to train on — itself a realistic FL consideration: in practice, some sites simply won't have enough local data to train alone.

Each site's local data is further split 80/20 into a local train/validation set. Reported accuracy/loss below is the **federated evaluation** metric: each round, the current global model is evaluated on every site's local validation data and aggregated.

## Results

Final-round (round 15) federated evaluation accuracy:

| α (heterogeneity) | FedAvg | FedProx (μ=0.1) | SCAFFOLD |
|---|---|---|---|
| 100 (near-IID) | 0.868 | 0.792 | 0.865 |
| 1 (moderate) | 0.856 | 0.772 | 0.858 |
| 0.01 (severe) | 0.642 | 0.532 | 0.649 |

Full per-round curves:

**α = 100 (near-IID)**

![alpha=100 accuracy](results/figures/alpha_100_fed_eval_acc.png)
![alpha=100 loss](results/figures/alpha_100_fed_eval_loss.png)

**α = 1 (moderate heterogeneity)**

![alpha=1 accuracy](results/figures/alpha_1_fed_eval_acc.png)
![alpha=1 loss](results/figures/alpha_1_fed_eval_loss.png)

**α = 0.01 (severe heterogeneity)**

![alpha=0.01 accuracy](results/figures/alpha_001_fed_eval_acc.png)
![alpha=0.01 loss](results/figures/alpha_001_fed_eval_loss.png)

**What the results show:**

- As expected, accuracy drops for all three algorithms as heterogeneity increases (α: 100 → 1 → 0.01), and the drop is sharp between moderate and severe non-IID — this is client drift in action.
- **FedAvg and SCAFFOLD perform almost identically** across all heterogeneity levels, with SCAFFOLD very slightly ahead at the most severe setting (α = 0.01: 0.649 vs 0.642).
- **FedProx consistently underperforms both**, at every heterogeneity level, not just at severe non-IID.

## Discussion: why did FedProx underperform?

This was not the expected textbook result — FedProx is usually presented as an improvement over FedAvg under heterogeneity. Before accepting it, this was checked at two different proximal-term strengths (μ = 0.5 and μ = 0.1); the gap shrank a bit at the lower μ but did not close, and the ranking (FedAvg ≈ SCAFFOLD > FedProx) stayed the same at every α. A few likely reasons:

- **The proximal term is a pure penalty, with no correction mechanism.** It discourages local drift but does nothing to actively cancel it, unlike SCAFFOLD's control variates. In a moderate-round, moderate-heterogeneity setting like this one, that penalty may cost more in convergence speed than it saves in drift reduction.
- **μ tuning is genuinely delicate.** Too high (0.5) and the penalty dominates the actual classification loss, slowing learning; too low and it barely does anything. 0.1 was a deliberate middle ground, chosen after 0.5 clearly over-penalized, but it's plausible the optimal value for this exact setup (15 rounds, 20 sites, this CNN) sits somewhere neither value tested.
- **This is a known, reported pattern in FL literature** — FedProx's benefit over FedAvg is not universal and depends heavily on the task, model size, and number of local steps; several published comparisons also show FedAvg as a strong baseline that's hard to beat in similar low-round, single-local-epoch regimes.

Rather than continuing to search for a μ that produces a "cleaner" result, this finding is reported as-is: **on this setup, SCAFFOLD's active drift-correction paid off, while FedProx's passive penalty did not clearly help over plain FedAvg.** That is arguably a more useful, defensible finding than a result that was tuned until it matched the textbook expectation.

## Repository structure

```
pytorchexample/
  data.py          # Dirichlet non-IID partitioning across sites + per-site dataloaders
  model.py          # CNN model, train/eval loops, FedProx + SCAFFOLD training hooks
  client_app.py     # Flower ClientApp: local train/evaluate handlers
  server_app.py      # Flower ServerApp: round orchestration, aggregation, SCAFFOLD global control variate
generate_data.py     # generates the per-site datasets from pyproject.toml config
run_experiments.py    # sweep runner: all 3 algorithms x 3 alpha levels
analysis.py         # loads results/, prints summary table, generates comparison plots
results/            # per-run JSON logs + generated figures
pyproject.toml        # Flower app config (num-clients, alpha, algorithm, learning rate, etc.)
```

## How to run

```bash
# 1. generate the non-IID site data (reads config from pyproject.toml)
python generate_data.py

# 2. run one experiment, e.g. FedAvg at moderate heterogeneity
flwr run . --stream --federation-config="num-supernodes=20" \
  --run-config 'algorithm="fedavg" num-server-rounds=15'

# 3. or run the full sweep (3 algorithms x 3 alpha levels)
python run_experiments.py

# 4. summarize + plot results
python analysis.py
```

## Limitations and future work

This project intentionally keeps a narrow, fully-understood scope rather than a longer list of half-implemented extensions. Natural next steps, not implemented here:

- **FedPer** — personalizing the last layer(s) per site instead of sharing the full model, which could help sites with very different local distributions.
- **Resource-aware submodels** — letting sites with less compute train a smaller sub-model, relevant for real edge/IoT deployments where sites have unequal hardware.
- Testing on a dataset closer to the smart-building scenario (e.g. real sensor/energy time series) instead of FashionMNIST as a heterogeneity testbed.

## Tech stack

Python, PyTorch, [Flower](https://flower.ai/) (federated learning framework), NumPy, Matplotlib.

## Author

**Yan Kostsov** — [LinkedIn](https://www.linkedin.com/in/yankostsov) · AI4CI Master's student, Avignon Université

## License

MIT — see [LICENSE](LICENSE).
