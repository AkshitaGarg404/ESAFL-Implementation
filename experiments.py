"""
Reproduce the paper's experiments (Section VI) end to end.

  python experiments.py delays                      # Fig. 4: PDF of CV delays (seconds to run)
  python experiments.py compare --dataset mnist     # Figs. 5 & 7: FedAvg / FedCS / ESAFL
  python experiments.py compare --dataset cifar10   # Figs. 6 & 8
  python experiments.py lambda                      # Fig. 9: lambda sweep on MNIST

Add  --set KEY=VALUE  (repeatable) to override config.env, e.g. --set ROUNDS=200
for a quick run. Finished runs are skipped unless --rerun is given.
"""

import argparse
import os

import numpy as np

import plot
from run import build_config, run_and_save


def fig4_delays(overrides, out="figures/fig4_delay_pdf.png"):
    """Fig. 4: probability density of the CV delays t_k (Eq. 11). Returns the delay stats.

    Delays change as CVs move, so we sample every CV's t_k every second over
    a window long enough for every CV to cross the whole area several times.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    from esafl.vehicles import VehicularNetwork

    cfg = build_config("esafl", overrides=overrides)
    rng = np.random.default_rng(cfg.SEED)
    sizes = rng.integers(cfg.SAMPLES_PER_CV_MIN, cfg.SAMPLES_PER_CV_MAX + 1, cfg.NUM_CVS)
    net = VehicularNetwork(cfg, sizes, np.random.default_rng(cfg.SEED + 1))
    horizon = 4 * cfg.AREA_SIZE / cfg.CV_SPEED
    delays = np.concatenate([net.total_delay(T) for T in np.arange(0, horizon, 1.0)])

    q = np.percentile(delays, [1, 25, 50, 75, 99])
    print("t_k percentiles (1/25/50/75/99):", np.round(q, 2), "s")
    print("t_comp range:", np.round(net.t_comp.min(), 2), "-", np.round(net.t_comp.max(), 2), "s")

    clip = delays[delays <= q[-1]]               # drop the extreme 1 % tail for readability
    xs = np.linspace(0, clip.max(), 400)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.fill_between(xs, gaussian_kde(clip)(xs), alpha=.3, color="blue")
    ax.plot(xs, gaussian_kde(clip)(xs), color="blue")
    ax.set(xlabel="Delay (s)", ylabel="Probability Density", title="CV delays (paper Fig. 4)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"saved -> {out}")
    peak = xs[gaussian_kde(clip)(xs).argmax()]
    return {"peak_s": float(peak), "median_s": float(q[2]), "p95_s": float(np.percentile(delays, 95)),
            "max_s": float(delays.max()), "t_comp_min_s": float(net.t_comp.min()),
            "t_comp_max_s": float(net.t_comp.max())}


def _run_if_needed(cfg, tag, rerun):
    name = f"{cfg.DATASET}_{cfg.ALGO}" + (f"_{tag}" if tag else "")
    path = os.path.join(cfg.RESULTS_DIR, name + ".json")
    if os.path.exists(path) and not rerun:
        print(f"skip (exists): {path}")
        return
    run_and_save(cfg, tag)


def compare(dataset, overrides, rerun):
    """Figs. 5-8: the three schemes on one dataset."""
    for algo in ("fedavg", "fedcs", "esafl"):
        _run_if_needed(build_config(algo, dataset, overrides=overrides), "", rerun)
    plot.plot_compare(dataset)


def lambda_sweep(dataset, overrides, rerun):
    """Fig. 9: ESAFL with each lambda in LAMBDA_SWEEP."""
    base = build_config("esafl", dataset, overrides=overrides)
    for lam in str(base.LAMBDA_SWEEP).split(","):
        cfg = build_config("esafl", dataset, overrides=overrides + [f"LAMBDA={lam}"])
        _run_if_needed(cfg, f"lam{float(lam)}", rerun)
    plot.plot_lambda(dataset)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["delays", "compare", "lambda"])
    p.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--rerun", action="store_true", help="re-run even if results exist")
    a = p.parse_args()
    if a.what == "delays":
        fig4_delays(a.set)
    elif a.what == "compare":
        compare(a.dataset, a.set, a.rerun)
    else:
        lambda_sweep(a.dataset, a.set, a.rerun)
