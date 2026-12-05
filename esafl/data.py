"""
Dataset loading and Non-IID partitioning across CVs (Section VI-A-1).

Paper text being implemented:
  "we distribute the training data among the 50 CVs in a Non-IID manner ...
   Each CV is randomly assigned a small number of majority classes (e.g., 2 to 3
   classes out of 10). The majority of each CV's local data samples are drawn
   from these assigned majority classes, while the remaining samples are drawn
   sparsely from other classes. ... assigning each CV 800-1200 samples, which
   results in an average of 1000 samples"

  "To determine the optimal lambda, we conducted a series of parameter tuning
   experiments on a validation set"  -> we hold out a validation split.

Everything is kept as in-memory tensors (the datasets are small), which makes
local training much faster than going through a DataLoader on every round.
"""

import numpy as np
import torch
from torchvision import datasets, transforms


# Standard per-channel normalisation constants for the two datasets.
_NORM = {
    "mnist": ((0.1307,), (0.3081,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


def _load_as_tensors(name: str, root: str, train: bool):
    """Download (if needed) a torchvision dataset and return (X, Y) tensors."""
    mean, std = _NORM[name]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    cls = datasets.MNIST if name == "mnist" else datasets.CIFAR10
    ds = cls(root=root, train=train, download=True, transform=tf)
    # Stack every sample once into a single tensor (fast later indexing).
    X = torch.stack([ds[i][0] for i in range(len(ds))])
    Y = torch.tensor([int(ds[i][1]) for i in range(len(ds))], dtype=torch.long)
    return X, Y


def _partition_non_iid(labels: np.ndarray, cfg, rng: np.random.Generator):
    """Return a list of K index arrays (one per CV) following the paper's
    label-skew + quantity-skew recipe.

    For each CV:
      1. draw n_k ~ Uniform[SAMPLES_PER_CV_MIN, SAMPLES_PER_CV_MAX]  (quantity skew)
      2. draw c_k ~ Uniform{MAJORITY_CLASSES_MIN..MAJORITY_CLASSES_MAX}
         and pick c_k random "majority" classes                      (label skew)
      3. MAJORITY_FRACTION of n_k samples come (evenly) from the majority
         classes, the rest are spread sparsely over the other classes.
    Samples are taken without replacement from per-class pools; when a pool
    runs out it is reshuffled and reused (50 CVs x ~1000 samples is close to
    the whole training set, so some reuse is unavoidable for skewed demand).
    """
    num_classes = 10
    # Per-class shuffled pools + read pointers.
    pools = {c: rng.permutation(np.where(labels == c)[0]) for c in range(num_classes)}
    ptr = {c: 0 for c in range(num_classes)}

    def take(c: int, n: int) -> list:
        out = []
        while n > 0:
            if ptr[c] >= len(pools[c]):               # pool exhausted -> reuse
                pools[c] = rng.permutation(pools[c])
                ptr[c] = 0
            m = min(n, len(pools[c]) - ptr[c])
            out.extend(pools[c][ptr[c]:ptr[c] + m].tolist())
            ptr[c] += m
            n -= m
        return out

    parts = []
    for _ in range(cfg.NUM_CVS):
        n_k = int(rng.integers(cfg.SAMPLES_PER_CV_MIN, cfg.SAMPLES_PER_CV_MAX + 1))
        c_k = int(rng.integers(cfg.MAJORITY_CLASSES_MIN, cfg.MAJORITY_CLASSES_MAX + 1))
        majority = rng.choice(num_classes, size=c_k, replace=False)
        minority = np.setdiff1d(np.arange(num_classes), majority)

        n_major = int(round(cfg.MAJORITY_FRACTION * n_k))
        n_minor = n_k - n_major

        idx = []
        # Majority samples: split as evenly as possible among majority classes.
        for i, c in enumerate(majority):
            share = n_major // c_k + (1 if i < n_major % c_k else 0)
            idx += take(int(c), share)
        # Minority ("sparse") samples: each one from a random non-majority class.
        for c in rng.choice(minority, size=n_minor, replace=True):
            idx += take(int(c), 1)

        parts.append(np.array(rng.permutation(idx)))
    return parts


def load_federated_data(cfg):
    """Build everything the simulation needs.

    Returns a dict with:
      clients : list of (X_k, Y_k) tensors, one per CV  (D_k in the paper)
      val     : (X_val, Y_val) held-out validation split (for lambda tuning)
      test    : (X_test, Y_test) official test split
    """
    rng = np.random.default_rng(cfg.SEED)
    X_train, Y_train = _load_as_tensors(cfg.DATASET, cfg.DATA_DIR, train=True)
    X_test, Y_test = _load_as_tensors(cfg.DATASET, cfg.DATA_DIR, train=False)

    # 1) Hold out a validation split that no CV ever sees.
    perm = rng.permutation(len(Y_train))
    val_idx, pool_idx = perm[:cfg.VAL_SIZE], perm[cfg.VAL_SIZE:]

    # 2) Partition the remaining pool among the CVs.
    parts = _partition_non_iid(Y_train[pool_idx].numpy(), cfg, rng)
    clients = []
    for p in parts:
        real = pool_idx[p]                    # map back to original indices
        clients.append((X_train[real], Y_train[real]))

    return {
        "clients": clients,
        "val": (X_train[val_idx], Y_train[val_idx]),
        "test": (X_test, Y_test),
    }
