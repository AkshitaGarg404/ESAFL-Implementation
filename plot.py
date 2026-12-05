"""
Plot saved results (results/*.json) in the same layout as the paper's figures.

  Fig. 5 / 6 : test accuracy and training loss vs. training periods (rounds)
  Fig. 7 / 8 : test accuracy and training loss vs. simulated time (s)
  Fig. 9     : ESAFL test accuracy vs. rounds for several lambda values

Usage:
  python plot.py compare --dataset mnist
  python plot.py lambda  --dataset mnist
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")                       # write files, no GUI window
import matplotlib.pyplot as plt

# Same colour/marker convention as the paper's figures.
STYLE = {"fedavg": ("FedAvg", "tab:blue", "^"),
         "fedcs": ("FedCS", "tab:green", "^"),
         "esafl": ("ESAFL", "tab:red", "o")}


def load(path):
    with open(path) as f:
        return json.load(f)


def final_acc(hist, last=5):
    """Mean test accuracy over the last `last` evaluations (smooths the noise)."""
    a = hist["test_acc"][-last:]
    return sum(a) / len(a)


def plot_compare(dataset, results_dir="results", out_dir="figures"):
    """Figs. 5-8: FedAvg vs FedCS vs ESAFL."""
    os.makedirs(out_dir, exist_ok=True)
    runs = {}
    for algo in ("fedavg", "fedcs", "esafl"):
        p = os.path.join(results_dir, f"{dataset}_{algo}.json")
        if os.path.exists(p):
            runs[algo] = load(p)["history"]
    if not runs:
        print(f"no results for {dataset} in {results_dir}/")
        return

    fig_ids = {"mnist": ("5", "7"), "cifar10": ("6", "8")}[dataset]
    for xkey, xlabel, fig_id in (("round", "Training Periods (t)", fig_ids[0]),
                                 ("time", "Time (s)", fig_ids[1])):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
        for algo, h in runs.items():
            name, color, marker = STYLE[algo]
            kw = dict(label=name, color=color, marker=marker, markevery=max(1, len(h[xkey]) // 25), ms=4)
            ax1.plot(h[xkey], h["test_acc"], **kw)
            ax2.plot(h[xkey], h["train_loss"], **kw)
        if xkey == "time":       # compare over the time window ESAFL covers (as in Figs. 7/8)
            tmax = max(runs.get("esafl", next(iter(runs.values())))["time"])
            ax1.set_xlim(0, tmax); ax2.set_xlim(0, tmax)
        ax1.set(xlabel=xlabel, ylabel="Test accuracy"); ax2.set(xlabel=xlabel, ylabel="Training loss")
        for ax in (ax1, ax2):
            ax.grid(True, alpha=.4); ax.legend()
        fig.suptitle(f"{dataset.upper()}: performance vs. {'rounds' if xkey == 'round' else 'time'} (paper Fig. {fig_id})")
        fig.tight_layout()
        out = os.path.join(out_dir, f"fig{fig_id}_{dataset}_{xkey}.png")
        fig.savefig(out, dpi=150); plt.close(fig)
        print(f"saved -> {out}")

    # Headline numbers (the paper reports ESAFL's relative improvement over FedCS).
    print(f"\nFinal test accuracy ({dataset}, mean of last 5 evaluations):")
    for algo, h in runs.items():
        print(f"  {STYLE[algo][0]:7s} {final_acc(h):.4f}   (simulated time {h['time'][-1]:.0f}s)")
    if "esafl" in runs and "fedcs" in runs:
        imp = (final_acc(runs["esafl"]) / final_acc(runs["fedcs"]) - 1) * 100
        print(f"  ESAFL vs FedCS: {imp:+.2f}%  (paper: +3.54% MNIST, +33.23% CIFAR-10)")


def plot_lambda(dataset, results_dir="results", out_dir="figures"):
    """Fig. 9: ESAFL with different AoI weighting factors lambda."""
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(results_dir)
                   if f.startswith(f"{dataset}_esafl_lam") and f.endswith(".json"))
    if not files:
        print("no lambda-sweep results found")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    print(f"\nLambda sweep ({dataset}): final accuracy (mean of last 5 evaluations)")
    for f in files:
        r = load(os.path.join(results_dir, f))
        lam, h = r["config"]["LAMBDA"], r["history"]
        ax.plot(h["round"], h["test_acc"], label=f"ESAFL, λ = {lam}", marker="o",
                markevery=max(1, len(h["round"]) // 25), ms=4)
        val = sum(h["val_acc"][-5:]) / len(h["val_acc"][-5:])
        print(f"  lambda={lam:<5}  test {final_acc(h):.4f}   val {val:.4f}")
    ax.set(xlabel="Training Periods (t)", ylabel="Test accuracy",
           title=f"Effect of λ on {dataset.upper()} (paper Fig. 9)")
    ax.grid(True, alpha=.4); ax.legend()
    fig.tight_layout()
    out = os.path.join(out_dir, f"fig9_{dataset}_lambda.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"saved -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["compare", "lambda"])
    p.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    p.add_argument("--results", default="results")
    a = p.parse_args()
    (plot_compare if a.what == "compare" else plot_lambda)(a.dataset, a.results)
