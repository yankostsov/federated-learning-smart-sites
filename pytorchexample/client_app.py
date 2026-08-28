"""ClientApp: each Flower client represents one site in the portfolio.

Handles two message types from the server:
- "train": load the current global weights, train locally for
  ``local-epochs`` epochs, return the updated weights + training metrics.
- "evaluate": load the current global weights, evaluate on the site's
  local validation split, return evaluation metrics (no weights back).
"""

from __future__ import annotations

import torch
import numpy as np

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.data import load_client_data
from pytorchexample.model import CustomFashionModel

app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # This site's local, non-IID partition.
    partition_id = context.node_config["partition-id"]
    data_dir = context.run_config["data-dir"]
    batch_size = int(context.run_config["batch-size"])
    train_loader, _ = load_client_data(partition_id, data_dir, batch_size)

    # Load the current global model weights sent by the server.
    model = CustomFashionModel()
    model.set_model_parameters(msg.content["arrays"].to_numpy_ndarrays())
    model.to(device)

    algorithm = context.run_config.get("algorithm", "fedavg")

    prox_mu = 0.0
    global_params_t = None
    scaffold_c_local = None
    scaffold_c_global = None
    c_local_np = None

    if algorithm == "fedprox":
        # FedProx: remember the weights we just received so train_epoch
        # can penalize drifting too far away from them.
        prox_mu = float(context.run_config.get("fedprox-mu", 0.0))
        global_params_t = [p.clone().detach() for p in model.parameters()]

    elif algorithm == "scaffold":
        # This site's own "memory" of its typical gradient direction.
        # Starts at zero the first time this site ever trains.
        saved_control = context.state.get("control_variate")
        if saved_control is not None:
            c_local_np = saved_control.to_numpy_ndarrays()
        else:
            c_local_np = [np.zeros_like(p) for p in model.get_model_parameters()]
        scaffold_c_local = [torch.tensor(c) for c in c_local_np]
        # The group's current "average direction", sent by the server.
        scaffold_c_global = [torch.tensor(c) for c in msg.content["control"].to_numpy_ndarrays()]

    # Snapshot of the weights we started this round with (needed below
    # to update SCAFFOLD's memory after training).
    params_before = model.get_model_parameters()

    lr = float(msg.content["config"]["lr"])
    local_epochs = int(msg.content["config"]["local-epochs"])
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    train_loss, train_acc = 0.0, 0.0
    for _ in range(local_epochs):
        train_loss, train_acc = model.train_epoch(
            train_loader, criterion, optimizer, device,
            prox_mu=prox_mu, global_params=global_params_t,
            scaffold_c_local=scaffold_c_local, scaffold_c_global=scaffold_c_global,
        )

    reply_arrays = ArrayRecord.from_numpy_ndarrays(model.get_model_parameters())
    reply_metrics = MetricRecord({
        "train_loss": train_loss,
        "train_acc": train_acc,
        "num-examples": len(train_loader.dataset),
    })
    content = {"arrays": reply_arrays, "metrics": reply_metrics}

    if algorithm == "scaffold":
        # SCAFFOLD's memory update (Option II from the paper): after K
        # local steps with learning rate eta, update this site's memory
        # using how far the final weights (y) drifted from the starting
        # weights (x), corrected for the group's overall direction (c).
        num_steps = local_epochs * len(train_loader)
        params_after = model.get_model_parameters()
        new_c_local, delta_c_local = [], []
        for c_i, c, x_p, y_p in zip(c_local_np, scaffold_c_global, params_before, params_after):
            new_c = c_i - c.numpy() + (x_p - y_p) / (num_steps * lr)
            new_c_local.append(new_c)
            delta_c_local.append(new_c - c_i)
        context.state["control_variate"] = ArrayRecord.from_numpy_ndarrays(new_c_local)
        content["control_delta"] = ArrayRecord.from_numpy_ndarrays(delta_c_local)

    return Message(RecordDict(content), reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    partition_id = context.node_config["partition-id"]
    data_dir = context.run_config["data-dir"]
    batch_size = int(context.run_config["batch-size"])
    _, val_loader = load_client_data(partition_id, data_dir, batch_size)

    model = CustomFashionModel()
    model.set_model_parameters(msg.content["arrays"].to_numpy_ndarrays())
    model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    eval_loss, eval_acc = model.test_epoch(val_loader, criterion, device)

    reply_metrics = MetricRecord({
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(val_loader.dataset),
    })
    content = RecordDict({"metrics": reply_metrics})
    return Message(content, reply_to=msg)