"""Non-IID dataset partitioning and per-site data loading.
 
Framing note: FashionMNIST here is a stand-in for a portfolio of *sites*
(buildings, branches, plants) that each hold their own local data and
never centralize it. The Dirichlet parameter alpha controls how similar
the sites' local data distributions are to one another:
 
- small alpha (e.g. 0.01): each site mostly sees 1-2 garment classes —
  the digital equivalent of a site whose sensors mostly report one
  failure mode, or a branch whose clientele skews heavily one way.
- large alpha (e.g. 100): every site sees a roughly balanced mix of all
  classes — close to the (unrealistic) assumption that all sites are
  statistically identical.
 
In real FL, data is naturally located on devices/sites and not
artificially partitioned. Here we partition a public dataset on purpose
so we can *control and study* heterogeneity systematically.
"""
 
from __future__ import annotations
 
import os
from typing import Tuple
 
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets
 
 
def generate_distributed_datasets(k: int, alpha: float, save_dir: str, seed: int = 42) -> None:
    """Load FashionMNIST, partition it into ``k`` non-IID site subsets
    using a Dirichlet(alpha) split of each class, and save one file per
    site into ``save_dir``.

    Output: save_dir/client_0.pt, save_dir/client_1.pt, ..., save_dir/client_{k-1}.pt
    Each file contains a dict with tensors "x" (raw uint8 images) and "y"
    (labels) for that site's samples.
    """
    os.makedirs(save_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    raw_root = os.path.join(save_dir, "_raw")
    dataset = datasets.FashionMNIST(root=raw_root, train=True, download=True)

    images_all = dataset.data  # uint8 tensor, shape [N, 28, 28]
    labels_all = dataset.targets  # int64 tensor, shape [N]
    labels_np = labels_all.numpy()
    num_classes = int(labels_np.max()) + 1

    site_indices: list[list[int]] = [[] for _ in range(k)]

    for c in range(num_classes):
        class_idx = np.where(labels_np == c)[0]
        rng.shuffle(class_idx)

        # Dirichlet(alpha) proportions of this class across the k sites.
        proportions = rng.dirichlet(alpha=[alpha] * k)
        split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
        class_splits = np.split(class_idx, split_points)

        for site_id, idx in enumerate(class_splits):
            site_indices[site_id].extend(idx.tolist())

    # Safety net: with very small alpha and many sites/classes, a site
    # can end up with almost no samples at all (even zero) purely by
    # chance -- which would make it impossible to train on locally at
    # all. This itself is a realistic FL problem (a site with too little
    # data to be useful alone), but for this simulation we top such
    # sites up with a few samples borrowed from the full pool so every
    # site can still participate. This barely affects the overall
    # heterogeneity -- it only kicks in for the rare, near-empty sites.
    min_samples_per_site = 40
    pool = np.arange(len(labels_np))
    for site_id in range(k):
        if len(site_indices[site_id]) < min_samples_per_site:
            needed = min_samples_per_site - len(site_indices[site_id])
            extra = rng.choice(pool, size=needed, replace=False)
            site_indices[site_id].extend(extra.tolist())

    for site_id in range(k):
        idx = np.array(site_indices[site_id], dtype=np.int64)
        rng.shuffle(idx)
        idx_t = torch.as_tensor(idx, dtype=torch.long)

        site_x = images_all[idx_t]
        site_y = labels_all[idx_t]

        torch.save(
            {"x": site_x, "y": site_y},
            os.path.join(save_dir, f"client_{site_id}.pt"),
        )

    counts = [len(site_indices[i]) for i in range(k)]
    print(
        f"Generated {k} non-IID site partitions (alpha={alpha}) in '{save_dir}'. "
        f"Samples per site: min={min(counts)}, max={max(counts)}, total={sum(counts)}."
    )
 
def load_client_data(cid: int, data_dir: str, batch_size: int) -> Tuple[DataLoader, DataLoader]:
    """Load site ``cid``'s dataset from ``data_dir`` and return
    (train_dataloader, val_dataloader), splitting the site's own samples
    80/20 into local train/validation sets."""
    path = os.path.join(data_dir, f"client_{cid}.pt")
    payload = torch.load(path)
    x, y = payload["x"], payload["y"]
 
    # Normalize to [0, 1] floats with a channel dimension: [N, 1, 28, 28].
    x = x.float().unsqueeze(1) / 255.0
 
    dataset = TensorDataset(x, y)
 
    n_val = max(1, int(0.2 * len(dataset)))
    n_train = len(dataset) - n_val
    # Seeded on cid so the split is reproducible but not identical across sites.
    generator = torch.Generator().manual_seed(cid)
    train_subset, val_subset = random_split(dataset, [n_train, n_val], generator=generator)
 
    train_dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    return train_dataloader, val_dataloader
 
 
if __name__ == "__main__":
    # Quick sanity check — run with `python data.py` from pytorchexample/'s
    # parent directory. Needs torch + torchvision (downloads FashionMNIST
    # on first run, ~30MB).
    test_dir = "./_data_sanity_check"
    generate_distributed_datasets(k=5, alpha=0.5, save_dir=test_dir, seed=42)
    train_dl, val_dl = load_client_data(cid=0, data_dir=test_dir, batch_size=32)
    xb, yb = next(iter(train_dl))
    print(f"OK — site 0: {len(train_dl.dataset)} train / {len(val_dl.dataset)} val samples, "
          f"batch shape {tuple(xb.shape)}, labels e.g. {yb[:8].tolist()}")