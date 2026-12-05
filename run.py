"""
Run ONE federated-learning experiment and save its history to results/.

Examples
--------
  python run.py --algo esafl                            # MNIST, paper defaults
  python run.py --algo fedavg --dataset cifar10
  python run.py --algo esafl --set LAMBDA=0.75 --tag lam0.75
  python run.py --algo fedcs --set ROUNDS=50             # quick smoke test

Output: results/<dataset>_<algo>[_<tag>].json, containing the history and the
full config used (so every result is reproducible from its own file).
"""

import argparse
import json
import os

import torch

from esafl.algorithms import run
from esafl.config import load_config


def build_config(algo, dataset=None, config_path="config.env", overrides=None):
    """Load config.env, apply --dataset / --set overrides, add ALGO."""
    overrides = list(overrides or [])
    if dataset:
        overrides.append(f"DATASET={dataset}")
    cfg = load_config(config_path, overrides)
    # CIFAR-10 runs for 2500 rounds in the paper (Fig. 6) unless ROUNDS was overridden.
    if cfg.DATASET == "cifar10" and not any(o.startswith("ROUNDS=") for o in overrides):
        cfg = cfg.copy_with(ROUNDS=cfg.ROUNDS_CIFAR10)
    return cfg.copy_with(ALGO=algo)


def run_and_save(cfg, tag=""):
    """Run the experiment described by cfg and write the JSON result file."""
    torch.set_num_threads(cfg.NUM_THREADS)
    history = run(cfg)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    name = f"{cfg.DATASET}_{cfg.ALGO}" + (f"_{tag}" if tag else "")
    path = os.path.join(cfg.RESULTS_DIR, name + ".json")
    with open(path, "w") as f:
        json.dump({"config": cfg.as_dict(), "history": history}, f, indent=1)
    print(f"saved -> {path}")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=["esafl", "fedavg", "fedcs"])
    p.add_argument("--dataset", choices=["mnist", "cifar10"], default=None,
                   help="overrides DATASET in config.env")
    p.add_argument("--config", default="config.env", help="path to the env-style config file")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config.env key (repeatable)")
    p.add_argument("--tag", default="", help="suffix for the result filename")
    a = p.parse_args()

    cfg = build_config(a.algo, a.dataset, a.config, a.set)
    run_and_save(cfg, a.tag)


if __name__ == "__main__":
    main()
