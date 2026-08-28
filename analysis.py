"""Compare federated learning runs: summary table + comparison plots.

Usage:
    python analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from prettytable import PrettyTable


class ResultsVisualizer:
    """Multi-run analyzer.
    - Each run has a name/label (e.g., "alpha=0.01 / fedavg")
    - Each run points to one JSON file produced by the server
    """

    def __init__(self) -> None:
        self.runs: Dict[str, List[dict]] = {}

    def add_run(self, name: str, file_name: str) -> None:
        """Load a JSON results file and register it under `name`."""
        with open(file_name) as f:
            self.runs[name] = json.load(f)

    def print_run_summary_table(self) -> None:
        """Print a table where each row is one run: final train/eval loss and accuracy."""
        table = PrettyTable()
        table.field_names = ["run", "train_loss", "train_acc", "fed_eval_loss", "fed_eval_acc"]
        for name, history in self.runs.items():
            last = history[-1]
            table.add_row([
                name,
                f"{last['train_loss']:.4f}",
                f"{last['train_acc']:.4f}",
                f"{last['fed_eval_loss']:.4f}",
                f"{last['fed_eval_acc']:.4f}",
            ])
        print(table)

    def plot_metric(self, metric: str, run_names: List[str], title: str, out_path: Path) -> None:
        """Plot `metric` vs round for the given runs on one figure."""
        plt.figure(figsize=(6, 4))
        for name in run_names:
            history = self.runs[name]
            rounds = [r["round"] for r in history]
            values = [r[metric] for r in history]
            plt.plot(rounds, values, marker="o", markersize=3, label=name)
        plt.xlabel("round")
        plt.ylabel(metric)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path)
        plt.close()
        print(f"Saved {out_path}")

    def plot_all(self, fig_dir: str, groups: Dict[str, List[str]]) -> None:
        """For each named group of runs, plot fed_eval_loss and fed_eval_acc
        on one comparison figure each."""
        fig_directory = Path(fig_dir)
        for group_name, run_names in groups.items():
            self.plot_metric("fed_eval_acc", run_names, f"{group_name} -- federated eval accuracy",
                              fig_directory / f"{group_name}_fed_eval_acc.png")
            self.plot_metric("fed_eval_loss", run_names, f"{group_name} -- federated eval loss",
                              fig_directory / f"{group_name}_fed_eval_loss.png")


def main() -> None:
    viz = ResultsVisualizer()

    results_dir = Path("results/vary_alpha")
    alphas = [("100", "alpha=100 (near-IID)"), ("1", "alpha=1 (moderate)"), ("001", "alpha=0.01 (severe)")]
    algorithms = ["fedavg", "fedprox", "scaffold"]

    groups: Dict[str, List[str]] = {}
    for alpha_label, alpha_desc in alphas:
        run_names = []
        for algo in algorithms:
            name = f"{alpha_desc} / {algo}"
            file_path = results_dir / f"alpha_{alpha_label}_{algo}.json"
            viz.add_run(name, str(file_path))
            run_names.append(name)
        groups[f"alpha_{alpha_label}"] = run_names

    viz.print_run_summary_table()
    viz.plot_all("results/figures", groups)


if __name__ == "__main__":
    main()