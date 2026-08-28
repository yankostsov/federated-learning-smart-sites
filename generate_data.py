"""Driver script: generate the per-site (per-client) non-IID datasets.

Run once, or whenever num-clients / alpha-dirichlet change:

    python generate_data.py
    python generate_data.py --alpha 0.01   # override just alpha, e.g. for sweeps
"""

import argparse
from pathlib import Path

import tomli

from pytorchexample.data import generate_distributed_datasets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=None, help="Override alpha-dirichlet from pyproject.toml")
    parser.add_argument("--num-clients", type=int, default=None, help="Override num-clients from pyproject.toml")
    args = parser.parse_args()

    cfg = tomli.loads(Path("pyproject.toml").read_text())["tool"]["flwr"]["app"]["config"]

    num_clients = args.num_clients if args.num_clients is not None else int(cfg["num-clients"])
    alpha = args.alpha if args.alpha is not None else float(cfg["alpha-dirichlet"])
    data_dir = str(cfg["data-dir"])
    seed = int(cfg.get("seed", 42))

    generate_distributed_datasets(k=num_clients, alpha=alpha, save_dir=data_dir, seed=seed)


if __name__ == "__main__":
    main()