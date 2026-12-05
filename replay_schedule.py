"""
Timing-only replay of ESAFL's schedule: no model training, runs in about a minute.

Which CVs upload in each round depends only on delays and the deadline sigma
(Eqs. 11-15), never on the models. So the schedule can be replayed cheaply to see,
for a setting, how many CVs upload per round, where sigma settles, and how many
layers form, before spending hours on a full training run. It reproduces the
training runs' schedules exactly (e.g. iteration 03: 3,722 s simulated time).

Usage:
  python replay_schedule.py --set USE_EXTRA_PATHLOSS=false --set CPU_CYCLES_CALIBRATION=2e-4 \
                            --sweep N_EXPECTED=25,30,35,40
"""

import argparse
import sys

import numpy as np

from run import build_config
from esafl.algorithms import assign_layers, layer_is_active, update_deadline
from esafl.data import load_federated_data
from esafl.vehicles import VehicularNetwork


def replay(cfg, sizes):
    """Run the ESAFL round loop of run_esafl (default reading) without training."""
    net = VehicularNetwork(cfg, sizes, np.random.default_rng(cfg.SEED + 1))
    K, sigma, T = cfg.NUM_CVS, cfg.SIGMA_INIT, 0.0
    train_start, need = np.zeros(K), net.total_delay(0.0)
    uploads, max_layer, sigmas = [], [], []
    for t in range(1, cfg.ROUNDS + 1):
        end = T + sigma
        layers = assign_layers(net.total_delay(T), sigma)                     # Eq. (13)
        finish = train_start + need
        lost = net.crossed_boundary(train_start, np.minimum(finish, end))
        up = np.where(layer_is_active(t, layers) & (finish <= end) & ~lost)[0]  # Eqs. (14)-(15)
        uploads.append(len(up)); max_layer.append(layers.max()); sigmas.append(sigma)
        restart = np.zeros(K, bool); restart[up] = True; restart |= lost
        train_start[restart] = end; need[restart] = net.total_delay(end)[restart]
        T = end
        sigma = update_deadline(sigma, len(up), cfg.N_EXPECTED, cfg.SIGMA_BETA,
                                cfg.SIGMA_MIN, cfg.SIGMA_MAX)                  # Eq. (12)
    return {"uploads_per_round": float(np.mean(uploads)),
            "sigma_median_s": float(np.median(sigmas[100:])),
            "layers_median": float(np.median(max_layer[100:])),
            "sim_time_s": float(T), "mean_round_time_s": float(T / cfg.ROUNDS)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--sweep", default=None, metavar="KEY=v1,v2,...", help="replay once per value")
    p.add_argument("--dataset", default="mnist")
    a = p.parse_args()
    cfg0 = build_config("esafl", a.dataset, overrides=a.set)
    sizes = [len(y) for _, y in load_federated_data(cfg0)["clients"]]
    key, vals = (a.sweep.split("=")[0], a.sweep.split("=")[1].split(",")) if a.sweep else (None, [None])
    for v in vals:
        cfg = build_config("esafl", a.dataset, overrides=a.set + ([f"{key}={v}"] if key else []))
        r = replay(cfg, sizes)
        label = f"{key}={v}" if key else "config"
        print(f"{label:18s} uploads/round {r['uploads_per_round']:5.1f} | sigma median {r['sigma_median_s']:.2f}s | "
              f"layers {r['layers_median']:.0f} | mean round time {r['mean_round_time_s']:.2f}s | "
              f"sim time {r['sim_time_s']:.0f}s")
    sys.exit(0)
