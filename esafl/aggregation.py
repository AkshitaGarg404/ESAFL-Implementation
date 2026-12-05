"""
Model aggregation rules at the RSU.

  * FedAvg / FedCS  -> Eq. (5) with the data-proportion weights of FedAvg:
        w^{t+1} = sum_k  |D_k| * alpha_k / (sum_k |D_k| * alpha_k)  *  w_k
  * ESAFL, lambda=1 -> Eq. (16): identical form, with u_k^t instead of alpha_k
  * ESAFL (AoI)     -> Eq. (21):
        w^{t+1} = sum_k  lambda^{a_k(t)} |D_k| u_k  /  (sum_k lambda^{a_k(t)} |D_k| u_k)  *  w_k

(The paper writes u_j^t inside Eqs. (16)/(21); from the surrounding text it is
 the per-CV indicator u_k^t of Eq. (15), which is what we use.)

All three are a normalised weighted average, so a single helper does the work;
the callers only differ in the weights they pass.
"""

import torch


def weighted_average(states: list, weights: list) -> dict:
    """Return sum_i (weights[i] / sum(weights)) * states[i], key by key."""
    total = float(sum(weights))
    assert total > 0, "weighted_average called with zero total weight"
    out = {}
    for key in states[0]:
        acc = torch.zeros_like(states[0][key], dtype=torch.float32)
        for s, w in zip(states, weights):
            acc += (w / total) * s[key].float()
        out[key] = acc.to(states[0][key].dtype)
    return out


def fedavg_weights(data_sizes: list) -> list:
    """Eq. (5)/(16): weight of each uploaded model = |D_k|."""
    return [float(d) for d in data_sizes]


def aoi_weights(data_sizes: list, ages: list, lam: float) -> list:
    """Eq. (21): weight of each uploaded model = lambda^{a_k(t)} * |D_k|.

    lambda > 1 favours stale (high-latency) CVs, lambda < 1 favours fresh ones,
    lambda = 1 reduces to Eq. (16).
    """
    return [float(lam ** a) * float(d) for d, a in zip(data_sizes, ages)]
