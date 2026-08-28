"""ServerApp: orchestrates federated learning rounds across all sites.

This is a *manual* implementation of FedAvg -- no built-in Flower
strategy. We drive the round loop ourselves so it's easy to see exactly
what happens each round, and so we can extend it to FedProx/SCAFFOLD
later without hidden framework logic getting in the way.

One round = one full cycle:
  1. pick a subset of sites
  2. send them the current global model + training config
  3. collect their updated weights + metrics
  4. average the weights (FedAvg) -> new global model
  5. ask sites to evaluate the new global model, collect + average those metrics
  6. log everything
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.serverapp import Grid, ServerApp

from pytorchexample.model import CustomFashionModel

app = ServerApp()


def sample_clients(node_ids: List[int], fraction: float, rng: random.Random) -> List[int]:
    """Pick a random fraction of the currently available sites for this round."""
    num_sampled = max(1, int(len(node_ids) * fraction))
    return rng.sample(list(node_ids), num_sampled)


def fedavg(client_params: List[List[np.ndarray]], num_examples: List[int]) -> List[np.ndarray]:
    """Weighted average of the sites' model weights, weighted by how many
    local training examples each site has (bigger sites count more)."""
    total_examples = sum(num_examples)
    averaged = [np.zeros_like(p) for p in client_params[0]]
    for params, n in zip(client_params, num_examples):
        weight = n / total_examples
        for i, p in enumerate(params):
            averaged[i] = averaged[i] + weight * p
    return averaged


def aggregate_metrics(metrics_list: List[Dict[str, float]], num_examples: List[int]) -> Dict[str, float]:
    """Weighted average of a list of per-site metric dicts (e.g. loss/accuracy),
    same weighting idea as fedavg()."""
    total_examples = sum(num_examples)
    keys = [k for k in metrics_list[0].keys() if k != "num-examples"]
    return {
        key: sum(m[key] * n for m, n in zip(metrics_list, num_examples)) / total_examples
        for key in keys
    }


@app.main()
def main(grid: Grid, context: Context) -> None:
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config["fraction-train"])
    lr = float(context.run_config["learning-rate"])
    local_epochs = int(context.run_config["local-epochs"])
    seed = int(context.run_config.get("seed", 42))
    algorithm = context.run_config.get("algorithm", "fedavg")

    rng = random.Random(seed)

    # 1. Initialize the global model with random weights.
    model = CustomFashionModel()
    global_params = model.get_model_parameters()

    # SCAFFOLD's global control variate `c` -- the group's "average
    # direction". Starts at zero (no correction at all, same as FedAvg).
    global_control = [np.zeros_like(p) for p in global_params] if algorithm == "scaffold" else None

    history = []

    for server_round in range(1, num_rounds + 1):
        # 2. Which sites are online right now, and which do we pick this round?
        node_ids = list(grid.get_node_ids())
        sampled = sample_clients(node_ids, fraction_train, rng)

        # 3. Send each sampled site the current global weights + training config
        #    (+ the global control variate, if we're running SCAFFOLD).
        train_config = ConfigRecord({"lr": lr, "local-epochs": local_epochs})
        arrays = ArrayRecord.from_numpy_ndarrays(global_params)
        train_content = {"arrays": arrays, "config": train_config}
        if algorithm == "scaffold":
            train_content["control"] = ArrayRecord.from_numpy_ndarrays(global_control)

        train_messages = [
            Message(
                content=RecordDict(train_content),
                dst_node_id=node_id,
                message_type="train",
                group_id=str(server_round),
            )
            for node_id in sampled
        ]
        train_replies = list(grid.send_and_receive(train_messages))

        # 4. Collect the updated weights + metrics that came back
        #    (+ each site's control-variate update, for SCAFFOLD).
        client_params, client_examples, client_metrics = [], [], []
        client_control_deltas = []
        for reply in train_replies:
            if reply.has_content():
                client_params.append(reply.content["arrays"].to_numpy_ndarrays())
                metrics = reply.content["metrics"]
                client_examples.append(int(metrics["num-examples"]))
                client_metrics.append(dict(metrics.items()))
                if algorithm == "scaffold":
                    client_control_deltas.append(reply.content["control_delta"].to_numpy_ndarrays())

        # 5. FedAvg: average the weights, weighted by each site's data size.
        #    (This step is shared by FedAvg, FedProx and SCAFFOLD -- they
        #    only differ in how each site trains locally.)
        global_params = fedavg(client_params, client_examples)
        train_metrics = aggregate_metrics(client_metrics, client_examples)

        # 5b. SCAFFOLD only: update the group's control variate using the
        #     sites' own updates.
        if algorithm == "scaffold" and client_control_deltas:
            num_total_clients = len(node_ids)
            for delta in client_control_deltas:
                for i in range(len(global_control)):
                    global_control[i] = global_control[i] + delta[i] / num_total_clients

        # 6. Global evaluation round: ask the same sites to score the new
        #    global model on their own local validation data.
        eval_arrays = ArrayRecord.from_numpy_ndarrays(global_params)
        eval_messages = [
            Message(
                content=RecordDict({"arrays": eval_arrays}),
                dst_node_id=node_id,
                message_type="evaluate",
                group_id=str(server_round),
            )
            for node_id in sampled
        ]
        eval_replies = list(grid.send_and_receive(eval_messages))

        eval_examples, eval_metrics_list = [], []
        for reply in eval_replies:
            if reply.has_content():
                metrics = reply.content["metrics"]
                eval_examples.append(int(metrics["num-examples"]))
                eval_metrics_list.append(dict(metrics.items()))
        eval_metrics = aggregate_metrics(eval_metrics_list, eval_examples) if eval_metrics_list else {}

        # 7. Log this round.
        round_log = {
            "round": server_round,
            "num_clients": len(sampled),
            "train_loss": train_metrics.get("train_loss"),
            "train_acc": train_metrics.get("train_acc"),
            "fed_eval_loss": eval_metrics.get("eval_loss"),
            "fed_eval_acc": eval_metrics.get("eval_acc"),
        }
        history.append(round_log)
        print(
            f"[Round {server_round}/{num_rounds}] "
            f"train_loss={round_log['train_loss']:.4f} train_acc={round_log['train_acc']:.4f} "
            f"fed_eval_loss={round_log['fed_eval_loss']:.4f} fed_eval_acc={round_log['fed_eval_acc']:.4f}"
        )

    # 8. Save the full round-by-round history to a JSON file for analysis.py later.
    Path("results").mkdir(exist_ok=True)
    out_path = Path("results") / f"{context.run_id}.json"
    out_path.write_text(json.dumps(history, indent=2))
    print(f"Saved results to {out_path}")