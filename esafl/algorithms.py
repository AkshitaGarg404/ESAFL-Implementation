"""
The three FL schemes compared in the paper (Section VI-A-3):

  * run_fedavg : synchronous; every CV trains every round, and the RSU waits
                 for the slowest CV (round time = max_k t_k).
  * run_fedcs  : synchronous with client selection; only CVs with t_k <= tau
                 take part; round time = tau.
  * run_esafl  : the proposed method (Algorithm 1, Eqs. 12-21); round time
                 = dynamic deadline sigma_t.

All three share the same data split, initial model, vehicles and mobility
(same seed), so the comparison is fair.

Mobility failures (all schemes): a CV's upload is lost if the CV leaves the
RSU's coverage between starting local training and finishing its upload
(VehicularNetwork.crossed_boundary).

Every run returns a `history` dict of lists, recorded every EVAL_EVERY rounds:
  round, time (simulated wall-clock s), test_acc, val_acc, test_loss, train_loss,
  uploads (successful uploads in that round), sigma (ESAFL only; else None)
"""

import math
import time as wallclock

import numpy as np
import torch

from .aggregation import aoi_weights, fedavg_weights, weighted_average
from .client import evaluate, local_train
from .data import load_federated_data
from .models import build_model
from .vehicles import VehicularNetwork


# =============================================================================
#  ESAFL building blocks (kept as small pure functions so they are unit-testable)
# =============================================================================
def update_deadline(sigma_prev: float, n_act: int, n_exp: int, beta: float,
                    sigma_min: float, sigma_max: float) -> float:
    """Eq. (12): sigma_t = sigma_{t-1} + beta * (N_exp - N_act)/N_exp * sigma_{t-1}.

    Fewer uploads than expected -> deadline grows; more -> it shrinks.
    The clamp [sigma_min, sigma_max] is our safety net (the paper mentions
    "imposing a cap on the maximum permissible decrease").
    """
    sigma = sigma_prev + beta * (n_exp - n_act) / n_exp * sigma_prev
    return float(min(max(sigma, sigma_min), sigma_max))


def assign_layers(delays: np.ndarray, sigma: float) -> np.ndarray:
    """Eq. (13): CV k is in layer j iff sigma*(j-1) < t_k <= sigma*j,
    i.e. j = ceil(t_k / sigma)  (and at least 1)."""
    return np.maximum(1, np.ceil(delays / sigma)).astype(int)


def layer_is_active(t: int, layers: np.ndarray) -> np.ndarray:
    """Eqs. (14)-(15): u_k^t = n_j^t for CV k's layer j, where n_j^t = 1 iff t % j == 0."""
    return (t % layers) == 0


# =============================================================================
#  Shared setup / logging
# =============================================================================
class _Setup:
    """Everything a run needs: data, model, vehicles, RNGs, history."""

    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg.SEED)
        np.random.seed(cfg.SEED)
        self.device = torch.device(cfg.DEVICE)

        self.data = load_federated_data(cfg)
        self.clients = self.data["clients"]
        self.sizes = [len(y) for _, y in self.clients]               # |D_k|

        # Same initial global model w^0 for every algorithm (seeded).
        torch.manual_seed(cfg.SEED)
        self.model = build_model(cfg).to(self.device)
        self.global_state = {k: v.clone() for k, v in self.model.state_dict().items()}

        # Vehicles use their own RNG stream so they are identical across algorithms.
        self.net = VehicularNetwork(cfg, self.sizes, np.random.default_rng(cfg.SEED + 1))
        self.gen = torch.Generator().manual_seed(cfg.SEED + 2)        # mini-batch shuffling

        # Concatenated training data -> global training loss F(w), Eq. (2).
        self.X_all = torch.cat([x for x, _ in self.clients])
        self.Y_all = torch.cat([y for _, y in self.clients])

        self.history = {k: [] for k in
                        ("round", "time", "test_acc", "val_acc", "test_loss", "train_loss",
                         "uploads", "sigma")}
        self._t0 = wallclock.time()

    def train(self, k: int, start_state: dict, use_regulariser: bool) -> dict:
        X, Y = self.clients[k]
        return local_train(self.model, start_state, X, Y, self.cfg.LEARNING_RATE,
                           self.cfg, use_regulariser, self.gen)

    def log(self, rnd: int, sim_time: float, uploads: int, sigma=None, force=False):
        """Evaluate the global model and append to history every EVAL_EVERY rounds."""
        if not force and rnd % self.cfg.EVAL_EVERY != 0:
            return
        test_loss, test_acc = evaluate(self.model, self.global_state, *self.data["test"])
        _, val_acc = evaluate(self.model, self.global_state, *self.data["val"])  # for lambda tuning
        # F(w) = sum_k rho_k F_k(w) = mean loss over the union of all local data.
        train_loss, _ = evaluate(self.model, self.global_state, self.X_all, self.Y_all)
        h = self.history
        h["round"].append(rnd)
        h["time"].append(sim_time)
        h["test_acc"].append(test_acc)
        h["val_acc"].append(val_acc)
        h["test_loss"].append(test_loss)
        h["train_loss"].append(train_loss)
        h["uploads"].append(uploads)
        h["sigma"].append(sigma)
        sig = f" sigma={sigma:6.2f}s" if sigma is not None else ""
        print(f"[{self.cfg.ALGO:6s}] round {rnd:5d} | sim-time {sim_time:9.1f}s | "
              f"uploads {uploads:2d}{sig} | train-loss {train_loss:.4f} | "
              f"test-acc {test_acc:.4f} | {wallclock.time() - self._t0:6.0f}s elapsed",
              flush=True)


# =============================================================================
#  FedAvg
# =============================================================================
def run_fedavg(cfg) -> dict:
    """Synchronous FedAvg: all CVs every round; the RSU waits for the slowest CV."""
    s = _Setup(cfg)
    sim_time = 0.0
    s.log(0, sim_time, 0, force=True)

    for t in range(1, cfg.ROUNDS + 1):
        delays = s.net.total_delay(sim_time)                     # Eq. (11), all CVs
        finish = sim_time + delays
        ok = ~s.net.crossed_boundary(sim_time, finish)           # left coverage -> lost

        states, weights = [], []
        for k in np.where(ok)[0]:
            states.append(s.train(k, s.global_state, use_regulariser=False))   # Eq. (4)
        if states:
            weights = fedavg_weights([s.sizes[k] for k in np.where(ok)[0]])     # Eq. (5)
            s.global_state = weighted_average(states, weights)

        sim_time += float(delays.max())                          # wait for everyone
        s.log(t, sim_time, len(states))
    return s.history


# =============================================================================
#  FedCS
# =============================================================================
def run_fedcs(cfg) -> dict:
    """FedCS: only CVs that can finish within the deadline tau are selected."""
    s = _Setup(cfg)
    tau = cfg.FEDCS_DEADLINE
    sim_time = 0.0
    s.log(0, sim_time, 0, force=True)

    for t in range(1, cfg.ROUNDS + 1):
        delays = s.net.total_delay(sim_time)
        selected = delays <= tau                                 # deadline-based selection
        ok = selected & ~s.net.crossed_boundary(sim_time, sim_time + delays)

        idx = np.where(ok)[0]
        states = [s.train(k, s.global_state, use_regulariser=False) for k in idx]
        if states:
            s.global_state = weighted_average(states, fedavg_weights([s.sizes[k] for k in idx]))

        sim_time += tau                                          # round lasts tau seconds
        s.log(t, sim_time, len(states))
    return s.history


# =============================================================================
#  ESAFL (Algorithm 1)
# =============================================================================
def run_esafl(cfg) -> dict:
    """ESAFL: dynamic layering + semi-asynchronous, AoI-weighted aggregation.

    Per-CV state
    ------------
      base[k]        : the global model CV k last received (w^{s_k(t)})
      last_sync[k]   : s_k(t), round in which CV k last received the global model (Eq. 19)
      train_start[k] : simulated time CV k started its current local training
      need[k]        : its delay t_k estimated at that start (Eq. 11)
    A CV is "ready" when train_start + need <= end of the current round.

    BROADCAST_TO_ALL=true switches to the Algorithm 1 reading (see run_esafl_alg1).
    """
    if cfg.BROADCAST_TO_ALL:
        return run_esafl_alg1(cfg)
    s = _Setup(cfg)
    s.history["age_max"], s.history["top_weight"] = [], []    # per-round staleness diagnostics
    s.history["n_act"] = []      # uploads in EVERY round (the eval-round "uploads" are biased:
                                 # multiples of 10 are also multiples of layers 2, 5, 10)
    K = cfg.NUM_CVS
    sigma = cfg.SIGMA_INIT                                      # sigma_1 = sigma_init
    sim_time = 0.0

    base = [s.global_state] * K                                  # every CV gets w^0
    last_sync = np.full(K, cfg.INITIAL_SYNC_ROUND, dtype=int)    # Eq. (19), "1 if t' = 0"
    train_start = np.zeros(K)
    need = s.net.total_delay(0.0)

    # Algorithm 1, steps 3-4: estimate latency (Eq. 11) and cluster (Eq. 13).
    layers = assign_layers(need, sigma)
    s.log(0, sim_time, 0, sigma=sigma, force=True)

    for t in range(1, cfg.ROUNDS + 1):
        round_end = sim_time + sigma

        # ---- Eq. (13): (re-)assign layers using the current delay estimates
        if cfg.RELAYER_EVERY_ROUND:
            layers = assign_layers(s.net.total_delay(sim_time), sigma)

        # ---- Eqs. (14)-(15): who is scheduled to upload this round?
        scheduled = layer_is_active(t, layers)

        # ---- which CVs actually manage to deliver?
        finish = train_start + need
        lost = s.net.crossed_boundary(train_start, np.minimum(finish, round_end))
        ready = (finish <= round_end) & ~lost
        uploaders = np.where(scheduled & ready)[0]               # Pi(t)

        # ---- local training (Eq. 18) from each uploader's (possibly stale) base model
        states, sizes, ages = [], [], []
        for k in uploaders:
            states.append(s.train(k, base[k], use_regulariser=True))
            sizes.append(s.sizes[k])
            ages.append(t - last_sync[k])                        # Eq. (20): a_k(t) = t - s_k(t)

        # ---- Eq. (21): AoI-weighted aggregation at the deadline
        if states:
            # AGE_CAP > 0 bounds the weight exponent: W(a) = lambda^min(a, cap)
            # (Sec. V, Assumption 8: the AoI weight is bounded, W_min <= W <= W_max).
            w_ages = [min(a, cfg.AGE_CAP) for a in ages] if cfg.AGE_CAP > 0 else ages
            w = aoi_weights(sizes, w_ages, cfg.LAMBDA)
            s.global_state = weighted_average(states, w)
            # diagnostics (per round): oldest model, and the largest share one model got
            s.history["age_max"].append(int(max(ages)))
            s.history["top_weight"].append(float(max(w) / sum(w)))

        # ---- broadcast the new global model ONLY to this round's uploaders
        for k in uploaders:
            base[k] = s.global_state
            last_sync[k] = t
        restart = np.zeros(K, dtype=bool)
        restart[uploaders] = True
        # CVs that left coverage lose their work and start over (with their old base model)
        restart |= lost
        if restart.any():
            train_start[restart] = round_end
            need[restart] = s.net.total_delay(round_end)[restart]

        # ---- Eq. (12): next round's deadline from this round's participation
        n_act = len(uploaders)
        s.history["n_act"].append(n_act)
        sim_time = round_end
        s.log(t, sim_time, n_act, sigma=sigma)
        sigma = update_deadline(sigma, n_act, cfg.N_EXPECTED, cfg.SIGMA_BETA,
                                cfg.SIGMA_MIN, cfg.SIGMA_MAX)
    return s.history


def run_esafl_alg1(cfg) -> dict:
    """ESAFL, Algorithm 1 reading: the global model reaches EVERY CV each round.

    Paper basis:
      * Algorithm 1, lines 6-7: "for CV k in K in parallel do: Receive the broadcast
        global model w^t", inside the loop over rounds;
      * Sec. IV-D: "During each global iteration t, once the CVs receive the global
        model w^t, they train and update their respective local models";
      * Eq. (18) uses the current global model w^t; Eq. (21) aggregates w_k^t.
    (Sec. IV-C instead says the model is broadcast only to the uploaders; that is
     the reading of run_esafl. IMPLEMENTATION_PLAN.md lists the contradiction.)

    Timing: a CV scheduled in round t (Eq. 15) starts training "just in time",
    t_k seconds before the deadline, from the newest global model broadcast by
    then. So its base is at most about j rounds old (j = its layer), and it never
    sits idle on a finished, stale model.
    Age for the AoI weight is unchanged: Eqs. (19)-(20) define s_k(t) by
    membership of Pi(t'), i.e. the last round the CV uploaded.
    """
    from collections import deque

    s = _Setup(cfg)
    s.history["age_max"], s.history["top_weight"], s.history["base_lag_max"] = [], [], []
    s.history["n_act"] = []
    K = cfg.NUM_CVS
    sigma = cfg.SIGMA_INIT
    sim_time = 0.0
    last_sync = np.full(K, cfg.INITIAL_SYNC_ROUND, dtype=int)     # Eq. (19)
    # Broadcast history: (time broadcast, round index, model). w^1 = w^0 at time 0.
    broadcasts = deque([(0.0, 1, s.global_state)], maxlen=200)
    s.log(0, sim_time, 0, sigma=sigma, force=True)

    for t in range(1, cfg.ROUNDS + 1):
        round_end = sim_time + sigma
        need = s.net.total_delay(sim_time)                          # Eq. (11), current estimate
        layers = assign_layers(need, sigma)                          # Eq. (13)
        scheduled = layer_is_active(t, layers)                       # Eqs. (14)-(15)

        start = np.maximum(0.0, round_end - need)                    # just-in-time start
        lost = s.net.crossed_boundary(start, round_end)
        uploaders = np.where(scheduled & ~lost)[0]                   # Pi(t)

        states, sizes, ages, lags = [], [], [], []
        for k in uploaders:
            # newest global model the CV had received when it started training
            _, r_base, base = max((b for b in broadcasts if b[0] <= start[k]), key=lambda b: b[0])
            states.append(s.train(k, base, use_regulariser=True))
            sizes.append(s.sizes[k])
            ages.append(t - last_sync[k])                             # Eq. (20)
            lags.append(t - r_base)

        if states:
            w_ages = [min(a, cfg.AGE_CAP) for a in ages] if cfg.AGE_CAP > 0 else ages
            w = aoi_weights(sizes, w_ages, cfg.LAMBDA)               # Eq. (21)
            s.global_state = weighted_average(states, w)
            s.history["age_max"].append(int(max(ages)))
            s.history["top_weight"].append(float(max(w) / sum(w)))
            s.history["base_lag_max"].append(int(max(lags)))
        last_sync[uploaders] = t
        broadcasts.append((round_end, t + 1, s.global_state))        # w^{t+1} to every CV

        n_act = len(uploaders)
        s.history["n_act"].append(n_act)
        sim_time = round_end
        s.log(t, sim_time, n_act, sigma=sigma)
        sigma = update_deadline(sigma, n_act, cfg.N_EXPECTED, cfg.SIGMA_BETA,
                                cfg.SIGMA_MIN, cfg.SIGMA_MAX)       # Eq. (12)
    return s.history


ALGORITHMS = {"esafl": run_esafl, "fedavg": run_fedavg, "fedcs": run_fedcs}


def run(cfg) -> dict:
    """Dispatch on cfg.ALGO."""
    return ALGORITHMS[cfg.ALGO](cfg)
