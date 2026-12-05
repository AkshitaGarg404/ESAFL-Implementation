"""
Iterative replication driver (MNIST).

One *iteration* = the code at one git commit + one set of config overrides.
For each iteration this script

  1. runs FedAvg, FedCS and ESAFL with lambda in {0.75, 1.0, 1.35}  (one process each, in parallel),
  2. draws the paper's MNIST figures: Fig. 4 (delay PDF), Fig. 5 (accuracy/loss vs rounds),
     Fig. 7 (accuracy vs time), Fig. 9 (lambda sweep), plus a staleness diagnostic,
  3. computes the metrics and checks the paper's trends T1-T5 (defined in TRENDS below),
  4. writes everything to results/iterations/<iter>/.

Usage
-----
  python replicate.py run     --iter 03_age_cap --set AGE_CAP=4           # run + analyse
  python replicate.py run     --iter 03_age_cap --seeds 42 43 44          # several seeds
  python replicate.py analyze --iter 03_age_cap                           # re-analyse only

Output layout
-------------
  results/iterations/<iter>/
      overrides.txt            the --set values used (also re-used for Fig. 4)
      seed<S>/mnist_*.json     raw histories (each with its full config)
      logs/                    console output of every run
      figures/                 fig4_delay_pdf.png, fig5_mnist_round.png, fig7_mnist_time.png,
                               fig9_mnist_lambda.png, diag_staleness.png
      metrics.json             all numbers below
      trends.md                metrics table + PASS/FAIL per trend (pasted into PROGRESS.md)
"""

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join("results", "iterations")
LAMBDAS = ("0.75", "1.0", "1.35")
HEADLINE_LAMBDA = "1.35"          # the paper's recommended value: "ESAFL" in Figs. 5 and 7
TARGET_ACC = 0.90                 # accuracy level used for "rounds / time to reach"

# Runs of one iteration: (file name, algo, extra overrides)
RUNS = [("mnist_fedavg", "fedavg", []), ("mnist_fedcs", "fedcs", [])] + \
       [(f"mnist_esafl_lam{lam}", "esafl", [f"LAMBDA={lam}"]) for lam in LAMBDAS]

# The paper's MNIST claims (Sec. VI-B), written down BEFORE any iteration was judged.
TRENDS = {
    "T1": "Fig. 5: ESAFL (lambda=1.35) final accuracy >= FedAvg - 1 point",
    "T2": "Fig. 5: ESAFL beats FedCS, and FedCS is the worst of the three",
    "T3": "Fig. 7: at ESAFL's final time, ESAFL accuracy > FedAvg accuracy, and ESAFL reaches 90% sooner",
    "T4": "Fig. 9: lambda=1.35 beats both lambda=1.0 and lambda=0.75",
    "T5": "Fig. 4: delay PDF peaks at 1-3 s and 95% of delays are <= 10 s",
}
STYLE = {"fedavg": ("FedAvg", "tab:blue", "^"), "fedcs": ("FedCS", "tab:green", "^"),
         "esafl": ("ESAFL", "tab:red", "o")}


# =============================================================================
#  Baseline reuse
# =============================================================================
# FedAvg and FedCS are deterministic (fixed seeds) and never read ESAFL's settings.
# If an earlier iteration already ran a baseline with the same relevant config and
# the same code, we copy its result instead of re-running it (verified: iterations
# 02 and 03 produced digit-identical FedAvg/FedCS logs).
ESAFL_ONLY_KEYS = {"SIGMA_INIT", "SIGMA_BETA", "N_EXPECTED", "SIGMA_MIN", "SIGMA_MAX",
                   "RELAYER_EVERY_ROUND", "LAMBDA", "LAMBDA_SWEEP", "INITIAL_SYNC_ROUND",
                   "XI", "REG_TYPE", "MCP_MU", "MCP_GAMMA", "REG_GRAD_AT", "AGE_CAP", "BROADCAST_TO_ALL"}
IGNORED_KEYS = {"RESULTS_DIR"}                    # where results go doesn't change them
SHARED_CODE = ["esafl/config.py", "esafl/data.py", "esafl/models.py", "esafl/vehicles.py",
               "esafl/client.py", "esafl/aggregation.py"]


def baseline_fingerprint(algo, sets):
    """Hash of everything a baseline run depends on: its config values and its code.
    Returns None for ESAFL (never reused: it is what each iteration changes)."""
    if algo == "esafl":
        return None
    import hashlib
    import inspect
    import esafl.algorithms as A
    from run import build_config
    skip = ESAFL_ONLY_KEYS | IGNORED_KEYS | ({"FEDCS_DEADLINE"} if algo == "fedavg" else set())
    cfg = {k: v for k, v in build_config(algo, "mnist", overrides=sets).as_dict().items() if k not in skip}
    code = "".join(open(p).read() for p in SHARED_CODE)
    code += inspect.getsource(A._Setup) + inspect.getsource(getattr(A, f"run_{algo}"))
    code += "".join(inspect.getsource(f) for f in (A.update_deadline, A.assign_layers)) if algo == "fedcs" else ""
    return hashlib.sha256((json.dumps(cfg, sort_keys=True, default=str) + code).encode()).hexdigest()[:16]


def find_reusable(name, fp):
    """Path of an earlier result for `name` with fingerprint `fp`, or None."""
    for p in glob.glob(os.path.join(ROOT, "*", "seed*", name + ".fp")):
        if open(p).read().strip() == fp and os.path.exists(p[:-3] + ".json"):
            return p[:-3] + ".json"
    return None


# =============================================================================
#  Step 1: run
# =============================================================================
def run_iteration(it, seeds, overrides):
    """Launch every run of the iteration (all seeds) in parallel and wait for them.
    Baselines whose fingerprint matches an earlier iteration are copied, not re-run."""
    import shutil
    d = os.path.join(ROOT, it)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    with open(os.path.join(d, "overrides.txt"), "w") as f:
        f.write("\n".join(overrides) + "\n")

    procs, fps = [], []
    for seed in seeds:
        out = os.path.join(d, f"seed{seed}")
        os.makedirs(out, exist_ok=True)
        for name, algo, extra in RUNS:
            if os.path.exists(os.path.join(out, name + ".json")):
                print(f"skip (exists): {out}/{name}.json")
                continue
            sets = overrides + extra + [f"SEED={seed}", f"RESULTS_DIR={out}"]
            fp = baseline_fingerprint(algo, sets)
            src = find_reusable(name, fp) if fp else None
            if src:
                shutil.copy(src, os.path.join(out, name + ".json"))
                open(os.path.join(out, name + ".fp"), "w").write(fp)
                print(f"reused (same config + code): {src}")
                continue
            if fp:
                fps.append((os.path.join(out, name + ".fp"), fp))
            cmd = [sys.executable, "run.py", "--algo", algo, "--dataset", "mnist"]
            for s in sets:
                cmd += ["--set", s]
            tag = name.replace(f"mnist_{algo}", "").lstrip("_")
            if tag:
                cmd += ["--tag", tag]
            log = open(os.path.join(d, "logs", f"seed{seed}_{name}.log"), "w")
            procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    print(f"[{it}] launched {len(procs)} runs")
    codes = [p.wait() for p in procs]
    if any(codes):
        print(f"[{it}] WARNING: {sum(c != 0 for c in codes)} run(s) failed, see {d}/logs")
    for path, fp in fps:                      # mark finished baselines as reusable
        if os.path.exists(path[:-3] + ".json"):
            open(path, "w").write(fp)


# =============================================================================
#  Step 2: metrics
# =============================================================================
def _load_runs(d):
    """{name: [history per seed]} for every run present in the iteration folder."""
    runs = {}
    for sd in sorted(glob.glob(os.path.join(d, "seed*"))):
        for name, _, _ in RUNS:
            p = os.path.join(sd, name + ".json")
            if os.path.exists(p):
                with open(p) as f:
                    runs.setdefault(name, []).append(json.load(f)["history"])
    return runs


def _final(h, key="test_acc", last=5):
    """Mean of the last `last` evaluations (smooths evaluation noise)."""
    return float(np.mean(h[key][-last:]))


def _first_reach(h, xkey):
    """Round (or time) of the first evaluation with accuracy >= TARGET_ACC; None if never."""
    for x, a in zip(h[xkey], h["test_acc"]):
        if a >= TARGET_ACC:
            return float(x)
    return None


def _acc_at_time(h, T):
    """Accuracy of the last evaluation at or before simulated time T."""
    idx = [i for i, t in enumerate(h["time"]) if t <= T]
    return float(h["test_acc"][idx[-1]]) if idx else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def compute_metrics(runs, delay_stats):
    head = f"mnist_esafl_lam{HEADLINE_LAMBDA}"
    T_end = _mean([h["time"][-1] for h in runs[head]])        # ESAFL's final simulated time
    m = {"delays": delay_stats, "esafl_end_time_s": T_end, "methods": {}}
    for name, hs in runs.items():
        r = {"seeds": len(hs),
             "final_acc": _mean([_final(h) for h in hs]),
             "final_acc_per_seed": [_final(h) for h in hs],
             "final_val_acc": _mean([_final(h, "val_acc") for h in hs]),
             "final_train_loss": _mean([_final(h, "train_loss") for h in hs]),
             "rounds_to_90": _mean([_first_reach(h, "round") for h in hs]),
             "time_to_90_s": _mean([_first_reach(h, "time") for h in hs]),
             "total_time_s": _mean([h["time"][-1] for h in hs]),
             "acc_at_esafl_end_time": _mean([_acc_at_time(h, T_end) for h in hs]),
             # per-round count if logged (ESAFL); eval-round samples otherwise (unbiased for baselines)
             "mean_uploads": _mean([np.mean(h["n_act"]) if "n_act" in h else np.mean(h["uploads"][1:]) for h in hs])}
        if "age_max" in hs[0]:                                     # ESAFL staleness diagnostics
            r["max_age"] = int(max(max(h["age_max"]) for h in hs))
            r["rounds_one_model_over_50pct"] = _mean([np.mean(np.array(h["top_weight"]) > .5) for h in hs])
            r["final_sigma_s"] = _mean([h["sigma"][-1] for h in hs])
        m["methods"][name] = r
    return m


def check_trends(m):
    M = m["methods"]
    g = lambda n, k: M.get(n, {}).get(k)
    E, A, C = f"mnist_esafl_lam{HEADLINE_LAMBDA}", "mnist_fedavg", "mnist_fedcs"
    res = {}
    res["T1"] = g(E, "final_acc") >= g(A, "final_acc") - 0.01
    res["T2"] = g(E, "final_acc") > g(C, "final_acc") and g(C, "final_acc") < g(A, "final_acc")
    tE, tA = g(E, "time_to_90_s"), g(A, "time_to_90_s")
    res["T3"] = (g(E, "acc_at_esafl_end_time") or 0) > (g(A, "acc_at_esafl_end_time") or 0) and \
        tE is not None and (tA is None or tE < tA)
    l = {lam: g(f"mnist_esafl_lam{lam}", "final_acc") for lam in LAMBDAS}
    res["T4"] = l["1.35"] > l["1.0"] and l["1.35"] > l["0.75"]
    d = m["delays"]
    res["T5"] = 1.0 <= d["peak_s"] <= 3.0 and d["p95_s"] <= 10.0
    return res


# =============================================================================
#  Step 3: figures (mean over seeds)
# =============================================================================
def _mean_curve(hs, key):
    n = min(len(h[key]) for h in hs)
    return np.mean([h[key][:n] for h in hs], axis=0)


def _algo(name):
    return name.split("_")[1]


def draw_figures(runs, fig_dir, it):
    os.makedirs(fig_dir, exist_ok=True)
    head = f"mnist_esafl_lam{HEADLINE_LAMBDA}"
    main = {n: runs[n] for n in ("mnist_fedavg", "mnist_fedcs", head) if n in runs}
    ns = len(next(iter(runs.values())))
    sub = f"  [{it}, mean of {ns} seed(s)]"

    # Fig. 5: accuracy and training loss vs. rounds
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for n, hs in main.items():
        label, c, mk = STYLE[_algo(n)]
        x = _mean_curve(hs, "round")
        kw = dict(label=label, color=c, marker=mk, markevery=max(1, len(x) // 25), ms=4)
        a1.plot(x, _mean_curve(hs, "test_acc"), **kw)
        a2.plot(x, _mean_curve(hs, "train_loss"), **kw)
    a1.set(xlabel="Training Periods (t)", ylabel="Test accuracy")
    a2.set(xlabel="Training Periods (t)", ylabel="Training loss")
    for a in (a1, a2):
        a.grid(alpha=.4); a.legend()
    fig.suptitle("Performance comparison on MNIST (paper Fig. 5)" + sub)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig5_mnist_round.png"), dpi=150); plt.close(fig)

    # Fig. 7: accuracy vs. simulated time, over the window ESAFL covers
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, hs in main.items():
        label, c, mk = STYLE[_algo(n)]
        x = _mean_curve(hs, "time")
        ax.plot(x, _mean_curve(hs, "test_acc"), label=label, color=c, marker=mk,
                markevery=max(1, len(x) // 25), ms=4)
    ax.set_xlim(0, _mean_curve(main[head], "time")[-1])
    ax.set(xlabel="Time (s)", ylabel="Test accuracy", title="Test accuracy over time on MNIST (paper Fig. 7)" + sub)
    ax.grid(alpha=.4); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig7_mnist_time.png"), dpi=150); plt.close(fig)

    # Fig. 9: lambda sweep
    fig, ax = plt.subplots(figsize=(7, 5))
    for lam in LAMBDAS:
        n = f"mnist_esafl_lam{lam}"
        if n in runs:
            x = _mean_curve(runs[n], "round")
            ax.plot(x, _mean_curve(runs[n], "test_acc"), label=f"ESAFL, λ = {lam}", marker="o",
                    markevery=max(1, len(x) // 25), ms=4)
    ax.set(xlabel="Training Periods (t)", ylabel="Test accuracy", title="Effect of λ on MNIST (paper Fig. 9)" + sub)
    ax.grid(alpha=.4); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig9_mnist_lambda.png"), dpi=150); plt.close(fig)

    # Diagnostic (not in the paper): staleness of aggregated models, first seed
    if "age_max" in runs[head][0]:
        h = runs[head][0]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
        a1.plot(h["age_max"], lw=.6); a1.set(xlabel="Round", ylabel="Oldest aggregated model (rounds)")
        a2.plot(h["top_weight"], lw=.6); a2.axhline(.5, color="k", ls="--", lw=.8)
        a2.set(xlabel="Round", ylabel="Largest single-model weight share")
        for a in (a1, a2):
            a.grid(alpha=.4)
        fig.suptitle(f"ESAFL λ={HEADLINE_LAMBDA} staleness diagnostic" + sub)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "diag_staleness.png"), dpi=150); plt.close(fig)


# =============================================================================
#  Step 4: report
# =============================================================================
def _fmt(x, nd=3):
    if x is None:
        return "never"
    return f"{x:.{nd}f}" if isinstance(x, float) and abs(x) < 10 else f"{x:,.0f}"


def write_report(it, m, trends, path):
    M = m["methods"]
    lines = [f"#### Metrics ({it})", "",
             "| Run | Final test acc. | Final val. acc. | Final train loss | Rounds to 90% | Time to 90% (s) "
             "| Total sim. time (s) | Acc. at ESAFL's end time | Uploads/round |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, r in M.items():
        lines.append(f"| {n.replace('mnist_', '')} | {_fmt(r['final_acc'], 4)} | {_fmt(r['final_val_acc'], 4)} "
                     f"| {_fmt(r['final_train_loss'], 4)} | {_fmt(r['rounds_to_90'])} | {_fmt(r['time_to_90_s'])} "
                     f"| {_fmt(r['total_time_s'])} | {_fmt(r['acc_at_esafl_end_time'], 4)} | {_fmt(r['mean_uploads'], 1)} |")
    E = M[f"mnist_esafl_lam{HEADLINE_LAMBDA}"]
    if "max_age" in E:
        lines += ["", f"ESAFL λ={HEADLINE_LAMBDA} staleness: max age {E['max_age']} rounds; one model held "
                      f">50% of the weight in {E['rounds_one_model_over_50pct']*100:.1f}% of rounds; "
                      f"final σ = {E['final_sigma_s']:.2f} s."]
    d = m["delays"]
    lines += ["", f"Delays (Fig. 4): peak {d['peak_s']:.1f} s, median {d['median_s']:.1f} s, "
                  f"95th pct {d['p95_s']:.1f} s, max {d['max_s']:.1f} s.", "",
              "#### Trends", "", "| Trend | Paper claim | Result |", "|---|---|---|"]
    for k, desc in TRENDS.items():
        lines.append(f"| {k} | {desc} | {'✅ PASS' if trends[k] else '❌ FAIL'} |")
    lines.append(f"\n**{sum(trends.values())}/5 trends replicated.**")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def analyze(it):
    from experiments import fig4_delays
    d = os.path.join(ROOT, it)
    with open(os.path.join(d, "overrides.txt")) as f:
        overrides = [l.strip() for l in f if l.strip()]
    runs = _load_runs(d)
    missing = [n for n, _, _ in RUNS if n not in runs]
    if missing:
        sys.exit(f"[{it}] missing runs: {missing}")
    delay_stats = fig4_delays(overrides, out=os.path.join(d, "figures", "fig4_delay_pdf.png"))
    draw_figures(runs, os.path.join(d, "figures"), it)
    m = compute_metrics(runs, delay_stats)
    trends = check_trends(m)
    m["trends"] = trends
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(write_report(it, m, trends, os.path.join(d, "trends.md")))


# =============================================================================
#  Live check of running iterations (catch problems before a run finishes)
# =============================================================================
import re
import time

_LINE = re.compile(r"round\s+(\d+) \| sim-time\s+([\d.]+)s \| uploads\s+(\d+).*?train-loss (\S+) \| test-acc (\S+)")


def _parse_log(path):
    """[(round, sim_time, uploads, train_loss, test_acc), ...] from a run's console log."""
    rows = []
    with open(path) as f:
        for line in f:
            m = _LINE.search(line)
            if m:
                r, t, u, l, a = m.groups()
                rows.append((int(r), float(t), int(u), float(l), float(a)))
    return rows


def status(ref_iter, stale_min=10, gap=0.02):
    """Print every unfinished run's progress, compared with the same run in `ref_iter`
    at the same round. Returns a list of problems:
      CRASH  - the log has a traceback;
      NAN    - the training loss is nan/inf;
      STALL  - the log has not changed for `stale_min` minutes;
      BEHIND - accuracy is more than `gap` below the reference at the same round
               (only after round 100, when curves have separated from the start)."""
    problems = []
    rows_out = []
    for log in sorted(glob.glob(os.path.join(ROOT, "*", "logs", "*.log"))):
        it = log.split(os.sep)[-3]
        if os.path.exists(os.path.join(ROOT, it, "STOPPED")):      # stopped on purpose (see that file)
            continue
        name = os.path.basename(log)[:-4]                          # seed42_mnist_esafl_lam1.35
        seed, run = name.split("_", 1)
        if os.path.exists(os.path.join(ROOT, it, seed, run + ".json")):
            continue                                               # finished
        text = open(log).read()
        rows = _parse_log(log)
        age_min = (time.time() - os.path.getmtime(log)) / 60
        flag = []
        if "Traceback" in text:
            flag.append("CRASH")
        elif rows and not np.isfinite(rows[-1][3]):
            flag.append("NAN")
        elif age_min > stale_min:
            flag.append(f"STALL({age_min:.0f}min)")
        rnd, acc = (rows[-1][0], rows[-1][4]) if rows else (0, float("nan"))
        ref_acc = None
        ref_log = os.path.join(ROOT, ref_iter, "logs", f"{name}.log")
        if os.path.exists(ref_log) and rows:
            ref = {r[0]: r[4] for r in _parse_log(ref_log)}
            ref_acc = ref.get(rnd)
            if ref_acc is not None and rnd >= 100 and acc < ref_acc - gap:
                flag.append("BEHIND")
        rows_out.append((it, name, rnd, acc, ref_acc, " ".join(flag) or "ok"))
        problems += [f"{it}/{name}: {f}" for f in flag]
    print(f"{'iteration':24s} {'run':30s} {'round':>6s} {'acc':>7s} {'ref':>7s}  status")
    for it, name, rnd, acc, ref_acc, fl in rows_out:
        r = f"{ref_acc:.4f}" if ref_acc is not None else "   -  "
        print(f"{it:24s} {name:30s} {rnd:6d} {acc:7.4f} {r:>7s}  {fl}")
    if not rows_out:
        print("(no runs in progress)")
    return problems


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "status":
    sp = argparse.ArgumentParser()
    sp.add_argument("what")
    sp.add_argument("--ref", default="03_age_cap", help="iteration to compare against")
    a = sp.parse_args()
    probs = status(a.ref)
    print("\nPROBLEMS:\n  " + "\n  ".join(probs) if probs else "\nno problems")
    sys.exit(1 if probs else 0)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "analyze"])
    p.add_argument("--iter", required=True, help="iteration name, e.g. 03_age_cap")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = p.parse_args()
    if a.what == "run":
        run_iteration(a.iter, a.seeds, a.set)
    analyze(a.iter)
