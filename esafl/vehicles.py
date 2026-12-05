"""
Vehicular network: CV positions, mobility and the delay model
(Section III-A "Scenario" and Section III-C "The Communication Delay Model").

Coordinate system (Section III-A): RSU base at the origin, x east, y south,
z up; the RSU antenna is at P_R = (0, 0, H).  CVs live in a square of side
AREA_SIZE (500 m) centred on the RSU (Section VI-A-2).

Equations implemented here
--------------------------
  (6)  t_comp_k  = theta * log2(1/eps) * C_k * |D_k| / f_k
  (7)  d^x_k(t)  = d^x_k(0) + v * t          (d^y_k constant)
  (8)  d_k(t)    = || P_k(t) - P_R ||
  (9)  R_k(t)    = B * log2( 1 + p_m * h_k * d_k(t)^(-alpha) / sigma^2 )
  (10) t_up_k    = U / R_k(t)
  (11) t_k       = t_comp_k + t_up_k

Table I gives h_k = 10^(-(128.1 + 37.6*log10(d_k))/10), the standard 3GPP
urban macro path loss with d in km (see config.env, GAIN_DISTANCE_IN_KM).

Mobility outside coverage
-------------------------
The paper keeps K fixed ("dynamic CV arrivals and departures" is future work)
but stresses that CVs "frequently exit the coverage area of the RSU before
successfully uploading". We model both with a wrap-around road: when a CV
passes the east edge it re-enters from the west edge (its d^x_k(0) is reset,
as Eq. (7) defines d^x_k(0) as the entry point). Any upload in progress at the
moment of crossing is lost. See `crossed_boundary`.
"""

import numpy as np


def dbm_to_watt(dbm: float) -> float:
    """Convert a power value in dBm to Watt: P[W] = 10^(dBm/10) / 1000."""
    return 10.0 ** (dbm / 10.0) / 1000.0


class VehicularNetwork:
    """Static CV attributes plus deterministic, time-dependent positions.

    All time arguments `T` are simulation wall-clock seconds since the start.
    """

    def __init__(self, cfg, data_sizes, rng: np.random.Generator):
        self.cfg = cfg
        K = cfg.NUM_CVS
        L = cfg.AREA_SIZE
        self.L = L
        self.data_sizes = np.asarray(data_sizes, dtype=float)      # |D_k|

        # --- static heterogeneity (Table I) ---------------------------------
        # f_k ~ U(F_MIN, F_MAX) GHz
        self.f = rng.uniform(cfg.CPU_FREQ_MIN_GHZ, cfg.CPU_FREQ_MAX_GHZ, K) * 1e9
        # C_k ~ U(C_MIN, C_MAX) cycles/sample, times the calibration knob
        self.C = (rng.uniform(cfg.CPU_CYCLES_PER_SAMPLE_MIN, cfg.CPU_CYCLES_PER_SAMPLE_MAX, K)
                  * cfg.CPU_CYCLES_CALIBRATION)

        # --- initial positions: Poisson point process with K points in the
        # square == K i.i.d. uniform points (Section VI-A-2) ---------------
        self.x0 = rng.uniform(-L / 2, L / 2, K)      # d^x_k(0)
        self.y = rng.uniform(-L / 2, L / 2, K)       # d^y_k (constant)
        self.v = cfg.CV_SPEED                        # same v for all CVs (Table I)

        # --- radio constants -------------------------------------------------
        self.p_m = dbm_to_watt(cfg.TX_POWER_DBM)     # transmit power (P_max)
        self.noise = dbm_to_watt(cfg.NOISE_POWER_DBM)  # sigma^2
        self.B = cfg.BANDWIDTH_MHZ * 1e6

        # Eq. (6) is time-independent, so compute it once.
        n_local_iters = cfg.THETA * np.log2(1.0 / cfg.EPSILON)       # theta*log2(1/eps)
        self.t_comp = n_local_iters * self.C * self.data_sizes / self.f

    # ------------------------------------------------------------------ mobility
    def _unwrapped_x(self, T):
        """Eq. (7) without wrap-around: d^x_k(0) + v*T (can exceed the area)."""
        return self.x0 + self.v * T

    def _segment(self, T):
        """How many times each CV has wrapped around (crossed the east edge)."""
        return np.floor((self._unwrapped_x(T) + self.L / 2) / self.L)

    def position_x(self, T):
        """Current d^x_k(T), wrapped back into [-L/2, L/2)."""
        return np.mod(self._unwrapped_x(T) + self.L / 2, self.L) - self.L / 2

    def crossed_boundary(self, T_start, T_end):
        """Boolean array: did CV k leave coverage at some time in (T_start, T_end]?

        T_start / T_end may be scalars or per-CV arrays.
        With MOBILITY_UPLOAD_LOSS=false (the paper models no upload loss) this is always False.
        """
        crossed = self._segment(T_end) != self._segment(T_start)
        if not self.cfg.MOBILITY_UPLOAD_LOSS:
            return np.zeros_like(crossed, dtype=bool)
        return crossed

    # ------------------------------------------------------------------ channel
    def distance(self, T):
        """Eq. (8): Euclidean distance (m) from CV k at (x, y, 0) to antenna (0, 0, H)."""
        x = self.position_x(T)
        return np.sqrt(x ** 2 + self.y ** 2 + self.cfg.RSU_HEIGHT ** 2)

    def channel_gain(self, d_m):
        """Table I: h_k = 10^(-(128.1 + 37.6 log10 d)/10)  (d in km by default)."""
        d = d_m / 1000.0 if self.cfg.GAIN_DISTANCE_IN_KM else d_m
        return 10.0 ** (-(self.cfg.PL_CONST + self.cfg.PL_SLOPE * np.log10(d)) / 10.0)

    def rate(self, T):
        """Eq. (9): achievable uplink rate (bit/s) of every CV at time T."""
        d = self.distance(T)
        snr = self.p_m * self.channel_gain(d) / self.noise
        if self.cfg.USE_EXTRA_PATHLOSS:            # the d^(-alpha) factor of Eq. (9)
            snr = snr * d ** (-self.cfg.PATHLOSS_EXPONENT)
        return self.B * np.log2(1.0 + snr)

    # ------------------------------------------------------------------ delays
    def upload_delay(self, T):
        """Eq. (10): U / R_k(T)."""
        return self.cfg.MODEL_SIZE_BITS / self.rate(T)

    def total_delay(self, T):
        """Eq. (11): t_k = t_comp + t_upload for a CV that starts training at T.

        The upload starts after local computation, so the rate is evaluated at
        the (predictable, constant-velocity) position at time T + t_comp.
        """
        return self.t_comp + self.upload_delay(T + self.t_comp)
