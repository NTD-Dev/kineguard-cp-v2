"""
KineGuard-CP (v2 — Iteration 2 + Delayed-Feedback Sensitivity):
Two-Harmonic Fourier Physics-Constrained Adaptive Extended Kalman Filter (PC-AEKF v2)
+ Online Causal Bias Adaptation (EWMA) + Adaptive Conformal Inference (ACI)
for Real-Time Neuromuscular Fatigue and Sports Injury-Risk Monitoring.

Reproducible Phase 1 Experimental Suite (Controlled Physics-Grounded Multi-Athlete
Biomechanical Simulation Benchmark). Strictly zero athlete-level data leakage
(train/cal/test split by athlete ID) and strictly causal online updates.
"""

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)


@dataclass
class AthleteProfile:
    athlete_id: int
    mass_kg: float
    base_cadence_hz: float
    base_valgus_deg: float
    base_tibial_g: float
    base_flexion_deg: float
    fatigue_rate: float
    shift_sensitivity: float


def generate_athlete_cohort(n_athletes: int, seed: int) -> List[AthleteProfile]:
    rng = np.random.default_rng(seed)
    cohort = []
    for i in range(n_athletes):
        cohort.append(
            AthleteProfile(
                athlete_id=i,
                mass_kg=float(rng.uniform(55.0, 88.0)),
                base_cadence_hz=float(rng.uniform(2.70, 3.15)),
                base_valgus_deg=float(rng.uniform(4.0, 8.5)),
                base_tibial_g=float(rng.uniform(6.5, 9.5)),
                base_flexion_deg=float(rng.uniform(42.0, 52.0)),
                fatigue_rate=float(rng.uniform(0.75, 1.35)),
                shift_sensitivity=float(rng.uniform(0.80, 1.30)),
            )
        )
    return cohort


def simulate_athlete_session(
    athlete: AthleteProfile,
    n_strides: int = 180,
    fs: int = 60,
    occlusion_rate: float = 0.15,
    noise_scale: float = 1.0,
    terrain_shift: bool = True,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    samples_per_stride = int(round(fs / athlete.base_cadence_hz))
    n_samples = n_strides * samples_per_stride
    t = np.arange(n_samples) / fs

    stride_idx = np.arange(n_strides)
    fatigue = 1.0 / (1.0 + np.exp(-0.045 * athlete.fatigue_rate * (stride_idx - 105)))
    fatigue = np.clip(fatigue + rng.normal(0, 0.015, size=n_strides), 0.0, 1.0)

    shift_vec = np.zeros(n_strides)
    if terrain_shift:
        shift_vec[110:] = 1.0 * athlete.shift_sensitivity

    true_flex = np.zeros(n_samples)
    true_valgus = np.zeros(n_samples)
    true_tibia = np.zeros(n_samples)

    gt_peak_valgus = np.zeros(n_strides)
    gt_peak_tibia = np.zeros(n_strides)
    gt_asymmetry = np.zeros(n_strides)
    gt_flex_rom = np.zeros(n_strides)
    gt_risk_score = np.zeros(n_strides)

    for s in range(n_strides):
        i0 = s * samples_per_stride
        i1 = i0 + samples_per_stride
        phase = np.linspace(0, 2 * np.pi, samples_per_stride, endpoint=False)

        f_s = fatigue[s]
        sh_s = shift_vec[s]

        asym_sign = 1.0 if (s % 2 == 0) else -1.0
        asym_mag = 0.03 + 0.14 * f_s + 0.05 * sh_s

        flex_amp = (athlete.base_flexion_deg - 7.5 * f_s - 2.5 * sh_s) * (1.0 + 0.35 * asym_sign * asym_mag)
        valgus_amp = (athlete.base_valgus_deg + 7.2 * f_s + 2.8 * sh_s) * (1.0 + 0.70 * asym_sign * asym_mag)
        tibia_amp = (athlete.base_tibial_g * (1.0 + 0.45 * f_s + 0.22 * sh_s)) * (1.0 + 0.45 * asym_sign * asym_mag)

        w_flex = 12.0 + flex_amp * (0.55 * np.sin(phase - 0.3) + 0.45 * np.sin(phase) ** 2)
        w_valgus = 1.5 + valgus_amp * np.exp(-((phase - 1.1) ** 2) / 0.35) + 0.8 * np.sin(phase)
        w_tibia = 1.0 + tibia_amp * np.exp(-((phase - 0.75) ** 2) / 0.12) + 0.6 * np.cos(2 * phase)

        true_flex[i0:i1] = w_flex
        true_valgus[i0:i1] = w_valgus
        true_tibia[i0:i1] = w_tibia

        gt_peak_valgus[s] = np.max(w_valgus)
        gt_peak_tibia[s] = np.max(w_tibia)
        gt_flex_rom[s] = np.max(w_flex) - np.min(w_flex)
        gt_asymmetry[s] = abs(asym_mag) * 100.0

        raw_risk = (
            2.40 * (gt_peak_valgus[s] - 4.0)
            + 2.20 * (gt_peak_tibia[s] - 6.0)
            + 1.10 * gt_asymmetry[s]
            + 0.40 * max(0.0, 48.0 - gt_flex_rom[s])
            + 0.08 * max(0.0, gt_peak_valgus[s] - 11.0) * max(0.0, gt_peak_tibia[s] - 10.0)
        )
        bio_noise = rng.normal(0.0, 1.8 + 2.2 * f_s + 3.0 * sh_s) + 5.0 * sh_s
        gt_risk_score[s] = float(np.clip(raw_risk + bio_noise, 0.0, 100.0))

    true_kin = np.vstack([true_flex, true_valgus, true_tibia]).T

    obs_kin = true_kin.copy()
    sample_shift = np.repeat(shift_vec, samples_per_stride)
    sigma_vec = np.array([2.2, 1.5, 1.0]) * noise_scale
    for c in range(3):
        obs_kin[:, c] += rng.normal(0.0, sigma_vec[c] * (1.0 + 0.40 * sample_shift), size=n_samples)

    drift = 0.008 * noise_scale * np.cumsum(rng.normal(0.0, 0.15, size=(n_samples, 3)), axis=0)
    drift = drift - signal.savgol_filter(drift, min(151, n_samples // 2 * 2 + 1), 1, axis=0) * 0.5
    obs_kin += drift

    occlusion_mask = np.zeros(n_samples, dtype=bool)
    if occlusion_rate > 0:
        avg_burst = 3
        n_bursts = int(round((n_samples * occlusion_rate) / avg_burst))
        starts = rng.integers(0, max(1, n_samples - avg_burst), size=n_bursts)
        for st in starts:
            blen = int(rng.integers(1, 5))
            end = min(n_samples, st + blen)
            occlusion_mask[st:end] = True
            spike = rng.choice([-1.0, 1.0], size=3) * np.array([28.0, 18.0, 12.0]) * rng.uniform(0.8, 1.5, size=3)
            obs_kin[st:end] += spike

    return {
        "t": t,
        "true_kin": true_kin,
        "obs_kin": obs_kin,
        "occlusion_mask": occlusion_mask,
        "samples_per_stride": samples_per_stride,
        "n_strides": n_strides,
        "fatigue": fatigue,
        "shift_vec": shift_vec,
        "gt_risk": gt_risk_score,
        "gt_peak_valgus": gt_peak_valgus,
        "gt_peak_tibia": gt_peak_tibia,
    }


def filter_moving_average(obs: np.ndarray, window: int = 5) -> np.ndarray:
    kernel = np.ones(window) / window
    out = np.zeros_like(obs)
    for c in range(obs.shape[1]):
        out[:, c] = np.convolve(obs[:, c], kernel, mode="same")
    return out


def filter_savgol(obs: np.ndarray, window: int = 7, polyorder: int = 2) -> np.ndarray:
    out = np.zeros_like(obs)
    for c in range(obs.shape[1]):
        out[:, c] = signal.savgol_filter(obs[:, c], window, polyorder)
    return out


def _cwna_q(sigma_a: float, dt: float) -> np.ndarray:
    return (sigma_a ** 2) * np.array([
        [0.25 * dt ** 4, 0.5 * dt ** 3],
        [0.5 * dt ** 3, dt ** 2],
    ])


def filter_standard_kf(obs: np.ndarray, dt: float = 1.0 / 60.0) -> Tuple[np.ndarray, np.ndarray]:
    n, d = obs.shape
    out = np.zeros_like(obs)
    innov_energy = np.zeros(n)

    F = np.array([[1.0, dt], [0.0, 0.94]])
    H = np.array([[1.0, 0.0]])
    sigma_a = [4500.0, 1600.0, 1800.0]
    r_vals = [5.0, 2.5, 1.2]

    for c in range(d):
        x = np.array([obs[0, c], 0.0])
        P = np.diag([10.0, 500.0])
        Q = _cwna_q(sigma_a[c], dt)
        R = r_vals[c]
        for k in range(n):
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q
            y = obs[k, c] - x_pred[0]
            S = P_pred[0, 0] + R
            K = P_pred[:, 0] / S
            x = x_pred + K * y
            P = (np.eye(2) - np.outer(K, H)) @ P_pred
            out[k, c] = x[0]
            innov_energy[k] += (y ** 2) / max(S, 1e-6) / d
    return out, innov_energy


def _estimate_causal_cadence(obs: np.ndarray, dt: float) -> float:
    n = len(obs)
    init_len = min(120, n)
    med_flex = np.clip(obs[:init_len, 0], -10.0, 82.0)
    clean = np.array([np.median(med_flex[max(0, i - 1):min(init_len, i + 2)]) for i in range(init_len)])
    freqs = np.fft.rfftfreq(init_len, d=dt)
    psd = np.abs(np.fft.rfft(clean - np.median(clean)))
    fmask = (freqs >= 2.2) & (freqs <= 3.6)
    return float(freqs[fmask][np.argmax(psd[fmask])]) if np.any(fmask) else 2.9


def filter_pc_aekf_v1(obs: np.ndarray, dt: float = 1.0 / 60.0) -> Tuple[np.ndarray, np.ndarray]:
    n, d = obs.shape
    out = np.zeros_like(obs)
    innov_energy = np.zeros(n)
    bounds = [(-10.0, 82.0), (-4.0, 26.0), (0.0, 22.0)]
    f0 = _estimate_causal_cadence(obs, dt)
    w0 = 2.0 * np.pi * f0
    zeta = [0.16, 0.26, 0.30]
    sigma_a = [4200.0, 4200.0, 4800.0]
    r_base = [5.0, 2.5, 1.2]
    H = np.array([[1.0, 0.0]])
    init_len = min(120, n)

    for c in range(d):
        mu = float(np.median(np.clip(obs[:init_len, c], bounds[c][0], bounds[c][1])))
        F = np.array([[1.0, dt], [-(w0 ** 2) * dt, 1.0 - 2.0 * zeta[c] * w0 * dt]])
        Q = _cwna_q(sigma_a[c], dt)
        R0 = r_base[c]
        x = np.array([float(np.median(obs[:5, c])) - mu, 0.0])
        P = np.diag([15.0, 2000.0])
        for k in range(n):
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q
            y = (obs[k, c] - mu) - x_pred[0]
            S0 = P_pred[0, 0] + R0
            mahal = abs(y) / np.sqrt(max(S0, 1e-6))
            R_eff = R0 * min(5000.0, (mahal / 2.4) ** 4.0 * 25.0) if mahal > 2.4 else R0
            S = P_pred[0, 0] + R_eff
            K = P_pred[:, 0] / S
            x = x_pred + K * y
            P = (np.eye(2) - np.outer(K, H)) @ P_pred
            val = float(np.clip(x[0] + mu, bounds[c][0], bounds[c][1]))
            x[0] = val - mu
            out[k, c] = val
            innov_energy[k] += min(mahal ** 2, 50.0) / d
    return out, innov_energy


def filter_pc_aekf_v2(
    obs: np.ndarray,
    dt: float = 1.0 / 60.0,
    use_gating: bool = True,
    use_physics_clamp: bool = True,
    huber_delta: float = 2.4,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = obs.shape
    out = np.zeros_like(obs)
    innov_energy = np.zeros(n)

    bounds = [(-10.0, 82.0), (-4.0, 26.0), (0.0, 22.0)]
    f0 = _estimate_causal_cadence(obs, dt)
    w0 = 2.0 * np.pi * f0

    def rot(w: float, damp: float) -> np.ndarray:
        c_v, s_v = np.cos(w * dt), np.sin(w * dt)
        return damp * np.array([[c_v, -s_v], [s_v, c_v]])

    H = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    q_diag_per_ch = [
        [0.40, 2.50, 2.50, 1.50, 1.50],
        [0.15, 0.90, 0.90, 0.60, 0.60],
        [0.12, 0.80, 0.80, 0.80, 0.80],
    ]
    r_base = [4.8, 2.3, 1.0]
    init_len = min(120, n)

    for c in range(d):
        F = np.zeros((5, 5))
        F[0, 0] = 0.999
        F[1:3, 1:3] = rot(w0, 0.995)
        F[3:5, 3:5] = rot(2.0 * w0, 0.992)
        Q = np.diag(q_diag_per_ch[c])
        R0 = r_base[c]
        mu0 = float(np.median(np.clip(obs[:init_len, c], bounds[c][0], bounds[c][1])))
        x = np.array([mu0, 0.0, 0.0, 0.0, 0.0])
        P = np.diag([25.0, 100.0, 100.0, 50.0, 50.0])

        for k in range(n):
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q
            y_pred = float(H @ x_pred)
            y = obs[k, c] - y_pred
            S0 = float(H @ P_pred @ H) + R0
            mahal = abs(y) / np.sqrt(max(S0, 1e-6))

            if use_gating and mahal > huber_delta:
                R_eff = R0 * min(5000.0, (mahal / huber_delta) ** 4.0 * 30.0)
            else:
                R_eff = R0

            S = float(H @ P_pred @ H) + R_eff
            K = (P_pred @ H) / S
            x = x_pred + K * y
            P = (np.eye(5) - np.outer(K, H)) @ P_pred

            val = float(H @ x)
            if use_physics_clamp:
                val = float(np.clip(val, bounds[c][0], bounds[c][1]))
            out[k, c] = val
            innov_energy[k] += min(mahal ** 2, 50.0) / d

    return out, innov_energy


def extract_stride_features(
    kin: np.ndarray,
    innov_energy: np.ndarray,
    samples_per_stride: int,
    n_strides: int,
    include_innov_feature: bool = True,
) -> np.ndarray:
    feats = []
    prev_valgus = None
    prev_tibia = None
    for s in range(n_strides):
        i0 = s * samples_per_stride
        i1 = i0 + samples_per_stride
        seg = kin[i0:i1]
        flex, valg, tib = seg[:, 0], seg[:, 1], seg[:, 2]

        peak_valg = float(np.max(valg))
        peak_tib = float(np.max(tib))
        flex_rom = float(np.max(flex) - np.min(flex))
        tib_impulse = float(np.mean(np.maximum(tib - 1.0, 0.0)))
        jerk_rms = float(np.sqrt(np.mean(np.diff(valg, n=2) ** 2))) if len(valg) > 3 else 0.0

        if prev_valgus is None:
            asym_v = 0.0
            asym_t = 0.0
        else:
            asym_v = abs(peak_valg - prev_valgus) / max(0.5 * (peak_valg + prev_valgus), 1.0) * 100.0
            asym_t = abs(peak_tib - prev_tibia) / max(0.5 * (peak_tib + prev_tibia), 1.0) * 100.0
        prev_valgus = peak_valg
        prev_tibia = peak_tib

        valgus_shock_int = max(0.0, peak_valg - 8.0) * max(0.0, peak_tib - 8.0)
        innov_feat = float(np.mean(innov_energy[i0:i1])) if include_innov_feature else 0.0

        feats.append([
            peak_valg,
            peak_tib,
            flex_rom,
            tib_impulse,
            jerk_rms,
            asym_v,
            asym_t,
            valgus_shock_int,
            innov_feat,
        ])
    return np.array(feats, dtype=np.float64)


class RidgeRiskPredictor:
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha
        self.mean_ = None
        self.std_ = None
        self.w_ = None
        self.b_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
        Xs = (X - self.mean_) / self.std_
        n, d = Xs.shape
        A = Xs.T @ Xs + self.alpha * np.eye(d)
        self.b_ = float(y.mean())
        self.w_ = np.linalg.solve(A, Xs.T @ (y - self.b_))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.std_
        return np.clip(Xs @ self.w_ + self.b_, 0.0, 100.0)


def winkler_interval_score(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> float:
    width = hi - lo
    below = np.maximum(lo - y_true, 0.0)
    above = np.maximum(y_true - hi, 0.0)
    scores = width + (2.0 / alpha) * (below + above)
    return float(np.mean(scores))


def run_online_uq_pipeline(
    cal_residuals: np.ndarray,
    base_preds: np.ndarray,
    test_true: np.ndarray,
    uq_mode: str,
    use_bias_adapt: bool = False,
    ewma_eta: float = 0.22,
    alpha: float = 0.10,
    gamma: float = 0.04,
    window_size: int = 35,
    feedback_delay: int = 1,
) -> Dict[str, np.ndarray]:
    """
    Strictly causal online prediction + uncertainty quantification with configurable
    feedback delay `feedback_delay` (L >= 1 strides):
    - When predicting stride `t`, only ground-truth labels from strides `<= t - L`
      have arrived!
    - Specifically, at the end of stride `t`, the label for stride `u = t - (L - 1)`
      (when `u >= 0`) arrives and updates EWMA bias `bias_t`, residual buffer `buf`,
      and ACI miscoverage parameter `alpha_t` using the historical interval `[lo[u], hi[u]]`.
    - Setting `feedback_delay=1` reproduces standard 1-step-ahead online feedback
      (label of stride t-1 available before predicting stride t).
    """
    n_test = len(test_true)
    preds = np.zeros(n_test)
    lo = np.zeros(n_test)
    hi = np.zeros(n_test)
    alpha_traj = np.full(n_test, alpha)

    sigma_cal = float(np.std(cal_residuals, ddof=1))
    z_val = stats.norm.ppf(1.0 - alpha / 2.0)
    n_cal = len(cal_residuals)
    q_static = float(np.quantile(cal_residuals, min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)))

    buf = list(cal_residuals[-window_size:])
    alpha_t = alpha
    bias_t = 0.0

    for t in range(n_test):
        p_t = float(np.clip(base_preds[t] + (bias_t if use_bias_adapt else 0.0), 0.0, 100.0))
        preds[t] = p_t
        alpha_traj[t] = alpha_t

        if uq_mode == "Gaussian":
            q_t = z_val * sigma_cal
        elif uq_mode == "Static_SCP":
            q_t = q_static
        elif uq_mode == "Rolling_CP":
            q_t = float(np.quantile(buf, min(1.0, 1.0 - alpha)))
        else:  # ACI
            if alpha_t <= 0.0:
                q_t = float(np.max(buf) * 1.15)
            elif alpha_t >= 1.0:
                q_t = 0.0
            else:
                q_t = float(np.quantile(buf, min(1.0, max(0.0, 1.0 - alpha_t))))

        lo[t] = float(np.clip(p_t - q_t, 0.0, 100.0))
        hi[t] = float(np.clip(p_t + q_t, 0.0, 100.0))

        # Delayed causal feedback: label for stride u = t - (feedback_delay - 1) arrives now
        u = t - (feedback_delay - 1)
        if u >= 0:
            res_signed_u = float(test_true[u] - base_preds[u])
            abs_err_u = abs(float(test_true[u]) - preds[u])
            if use_bias_adapt:
                bias_t = (1.0 - ewma_eta) * bias_t + ewma_eta * res_signed_u
            if uq_mode in ("Rolling_CP", "ACI"):
                buf.append(abs_err_u)
                if len(buf) > window_size:
                    buf.pop(0)
            if uq_mode == "ACI":
                err_u = 1.0 if (test_true[u] < lo[u] or test_true[u] > hi[u]) else 0.0
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_u), 0.0, 0.5))

    return {"preds": preds, "lo": lo, "hi": hi, "alpha_t": alpha_traj}


def evaluate_intervals(y_true: np.ndarray, y_pred: np.ndarray, lo: np.ndarray, hi: np.ndarray, high_risk_thr: float = 65.0) -> Dict[str, float]:
    covered = (y_true >= lo) & (y_true <= hi)
    high_mask = y_true >= high_risk_thr
    missed_high_risk = float(np.mean(hi[high_mask] < high_risk_thr)) if np.any(high_mask) else 0.0
    shift_cov = float(np.mean(covered[110:]))
    shift_rmse = float(np.sqrt(np.mean((y_true[110:] - y_pred[110:]) ** 2)))
    return {
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "shift_rmse": shift_rmse,
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "coverage": float(np.mean(covered)),
        "shift_coverage": shift_cov,
        "mean_width": float(np.mean(hi - lo)),
        "winkler": winkler_interval_score(y_true, lo, hi, alpha=0.10),
        "missed_high_risk": missed_high_risk,
    }


def run_experiment_4_delayed_feedback():
    """
    Experiment 4: Delayed-Feedback Sensitivity Analysis (d = 1, 3, 5, 10 strides).
    Evaluates KineGuard-CP v2 and Rolling CP under delayed label arrival vs Static SCP
    (infinite delay / no online feedback) across the same 20 unseen athlete test sessions.
    """
    seeds = [201, 202, 203, 204, 205]
    delays = [1, 3, 5, 10]
    rows = []

    for sd in seeds:
        cohort = generate_athlete_cohort(24, seed=sd)
        train_aths, cal_aths, test_aths = cohort[:14], cohort[14:20], cohort[20:]

        train_sims = [simulate_athlete_session(a, n_strides=180, occlusion_rate=0.10, terrain_shift=False, seed=sd * 100 + a.athlete_id) for a in train_aths]
        cal_sims = [simulate_athlete_session(a, n_strides=180, occlusion_rate=0.10, terrain_shift=False, seed=sd * 100 + a.athlete_id) for a in cal_aths]
        test_sims = [simulate_athlete_session(a, n_strides=180, occlusion_rate=0.20, terrain_shift=True, seed=sd * 100 + a.athlete_id) for a in test_aths]

        def featurize(sim):
            kin, innov = filter_pc_aekf_v2(sim["obs_kin"], use_gating=True, use_physics_clamp=True)
            return extract_stride_features(kin, innov, sim["samples_per_stride"], sim["n_strides"], include_innov_feature=True), sim["gt_risk"]

        X_tr, y_tr = [], []
        for sim in train_sims:
            X, y = featurize(sim)
            X_tr.append(X)
            y_tr.append(y)
        model = RidgeRiskPredictor(alpha=15.0).fit(np.vstack(X_tr), np.concatenate(y_tr))

        cal_res = []
        for sim in cal_sims:
            X, y = featurize(sim)
            cal_res.append(np.abs(y - model.predict(X)))
        cal_residuals = np.concatenate(cal_res)

        for idx_t, sim in enumerate(test_sims):
            X, y = featurize(sim)
            base_preds = model.predict(X)

            # Static SCP reference (no online feedback, delay = inf)
            res_scp = run_online_uq_pipeline(cal_residuals, base_preds, y, uq_mode="Static_SCP", use_bias_adapt=False)
            m_scp = evaluate_intervals(y, res_scp["preds"], res_scp["lo"], res_scp["hi"])
            m_scp.update({"method": "Static SCP (No Feedback)", "delay": -1, "seed": sd, "test_athlete": test_aths[idx_t].athlete_id})
            rows.append(m_scp)

            for d in delays:
                # 1. KineGuard-CP v2 (2-Harmonic + EWMA Bias + ACI) at delay d
                res_v2 = run_online_uq_pipeline(
                    cal_residuals, base_preds, y, uq_mode="ACI", use_bias_adapt=True,
                    ewma_eta=0.22, alpha=0.10, gamma=0.04, window_size=35, feedback_delay=d
                )
                m_v2 = evaluate_intervals(y, res_v2["preds"], res_v2["lo"], res_v2["hi"])
                m_v2.update({"method": "KineGuard-CP v2 (Full)", "delay": d, "seed": sd, "test_athlete": test_aths[idx_t].athlete_id})
                rows.append(m_v2)

                # 2. Rolling CP (Fixed alpha + EWMA Bias) at delay d
                res_roll = run_online_uq_pipeline(
                    cal_residuals, base_preds, y, uq_mode="Rolling_CP", use_bias_adapt=True,
                    ewma_eta=0.22, alpha=0.10, gamma=0.04, window_size=35, feedback_delay=d
                )
                m_roll = evaluate_intervals(y, res_roll["preds"], res_roll["lo"], res_roll["hi"])
                m_roll.update({"method": "PC-AEKF v2 + Rolling CP", "delay": d, "seed": sd, "test_athlete": test_aths[idx_t].athlete_id})
                rows.append(m_roll)

    df4 = pd.DataFrame(rows)
    df4.to_csv(os.path.join(OUT_DIR, "exp4_delayed_feedback.csv"), index=False)
    return df4


def make_figure_4_delayed_feedback(df4: pd.DataFrame):
    delays = [1, 3, 5, 10]
    scp = df4[df4["method"] == "Static SCP (No Feedback)"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    styles = {
        "KineGuard-CP v2 (Full)": {"color": "#C0392B", "marker": "o", "lw": 2.4},
        "PC-AEKF v2 + Rolling CP": {"color": "#F39C12", "marker": "s", "lw": 1.8},
    }

    panels = [
        (axes[0], "shift_coverage", 100.0, "Post-Shift Coverage (%)", "A. Coverage vs. Feedback Delay", 90.0),
        (axes[1], "winkler", 1.0, "Winkler Interval Score (Lower = Better)", "B. Proper Interval Score vs. Delay", None),
        (axes[2], "missed_high_risk", 100.0, "Missed High-Risk Rate (%) (Lower = Safer)", "C. Safety False Negatives vs. Delay", None),
    ]

    for ax, col, scale, ylabel, title, target in panels:
        scp_mean = scp[col].mean() * scale
        ax.axhline(scp_mean, color="#2980B9", linestyle="--", linewidth=1.6, label=f"Static SCP (No Feedback: {scp_mean:.1f})")
        if target is not None:
            ax.axhline(target, color="black", linestyle=":", linewidth=1.3, label="Target Coverage (90%)")

        for m, st in styles.items():
            sub = df4[df4["method"] == m].groupby("delay")[col]
            means = sub.mean().reindex(delays).values * scale
            ci95 = (1.96 * sub.std() / np.sqrt(sub.count())).reindex(delays).values * scale
            ax.plot(delays, means, color=st["color"], marker=st["marker"], linewidth=st["lw"], label=m)
            ax.fill_between(delays, means - ci95, means + ci95, color=st["color"], alpha=0.14)

        ax.set_xticks(delays)
        ax.set_xticklabels([f"d={d}\n(~{d*0.34:.1f}s)" for d in delays], fontsize=8.5)
        ax.set_xlabel("Feedback Delay (Strides / Approx. Seconds at 2.9 Hz)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=7.8, loc="best")

    fig.suptitle("Experiment 4: Sensitivity to Delayed Ground-Truth Feedback (n=20 Unseen Athlete Sessions under Shift)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_delayed_feedback_sensitivity.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    print("Running Experiment 4 (Delayed-Feedback Sensitivity: d = 1, 3, 5, 10 strides)...")
    df4 = run_experiment_4_delayed_feedback()
    make_figure_4_delayed_feedback(df4)

    print("\n=== EXP 4 SUMMARY: DELAYED-FEEDBACK SENSITIVITY (n=20 Unseen Athlete Sessions) ===")
    s4 = df4.groupby(["method", "delay"])[["rmse", "shift_rmse", "coverage", "shift_coverage", "mean_width", "winkler", "missed_high_risk"]].mean()
    print(s4.round(4).to_string())

    # Paired Wilcoxon tests: KineGuard-CP v2 at d=10 vs Static SCP
    v2_d10 = df4[(df4["method"] == "KineGuard-CP v2 (Full)") & (df4["delay"] == 10)].sort_values(["seed", "test_athlete"])
    scp = df4[df4["method"] == "Static SCP (No Feedback)"].sort_values(["seed", "test_athlete"])
    stat_d10 = {}
    print("\n=== STAT TEST: KineGuard-CP v2 (d=10 strides ~3.4s lag) vs Static SCP (No Feedback) ===")
    for m in ["rmse", "winkler", "shift_coverage", "missed_high_risk"]:
        x, y = v2_d10[m].values, scp[m].values
        diff = x - y
        _, pval = stats.wilcoxon(x, y)
        d_eff = float(np.mean(diff) / np.std(diff, ddof=1))
        stat_d10[m] = {"d10_mean": float(np.mean(x)), "scp_mean": float(np.mean(y)), "delta": float(np.mean(diff)), "wilcoxon_p": float(pval), "cohen_d": d_eff}
        print(f"  {m:18s}: d=10={np.mean(x):.4f} vs SCP={np.mean(y):.4f} | delta={np.mean(diff):+.4f} (p={pval:.2e}, d={d_eff:+.2f})")

    # Merge into experiment_summary.json
    summary_path = os.path.join(OUT_DIR, "experiment_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    summary["exp4_delayed_feedback"] = {
        f"{m}_d{d}": row.to_dict() for (m, d), row in s4.iterrows()
    }
    summary["exp4_d10_vs_scp_stat"] = stat_d10
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Experiment 4 CSV, JSON, and fig4_delayed_feedback_sensitivity.png.")


if __name__ == "__main__":
    main()