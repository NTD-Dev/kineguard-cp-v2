"""
KineGuard-CP v2 — Phase 2 Real-World Human Biomechanics Validation Pipeline.

Supports two open-access, zero-IRB real human datasets:
  1. PAMAP2 Physical Activity Monitoring (UCI ML Repository, CC BY 4.0, 100 Hz IMUs)
     Reiss & Stricker (2012), ISWC, doi:10.1109/ISWC.2012.13
     Download: https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
  2. OpenCap Smartphone Biomechanics (.mot OpenSim kinematics tables, 60 Hz)
     Uhlrich et al. (2023), PLOS Computational Biology, doi:10.1371/journal.pcbi.1011462
     Download: https://simtk.org/projects/opencap

Usage:
  # 1. Verify pipeline end-to-end (no external download needed):
  python3 phase2_real_data_validation.py --mode demo

  # 2. Run Leave-One-Subject-Out (LOSO) validation on real PAMAP2 .dat files:
  python3 phase2_real_data_validation.py --mode pamap2 --data-dir ./PAMAP2_Dataset/Protocol --occlusion-rate 0.15 --delay 1

  # 3. Run LOSO / trial validation on real OpenCap .mot files:
  python3 phase2_real_data_validation.py --mode opencap --data-dir ./opencap_mot_files --occlusion-rate 0.15 --delay 1
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats

# Reuse verified KineGuard-CP v2 core components directly (zero code duplication!)
import kineguard_experiment as kg

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# PAMAP2 54-column indices (0-based):
#   0: timestamp (s)
#   1: activity_id (4=walking, 5=running, 12=ascending stairs, 13=descending stairs)
#   2: heart_rate (bpm, ~9 Hz, mostly NaN)
#   3..19:  hand IMU (17 cols)
#   20..36: chest IMU (17 cols) -> 21..23: acc ±16g (m/s^2), 27..29: gyro (rad/s)
#   37..53: ankle IMU (17 cols) -> 38..40: acc ±16g (m/s^2), 44..46: gyro (rad/s)
PAMAP2_ACTIVITIES_TARGET = {4: "walking", 5: "running", 12: "stairs_up", 13: "stairs_down"}
G_ACC = 9.80665


def load_pamap2_subject(filepath: str, target_fs: int = 60, raw_fs: int = 100) -> Dict[str, np.ndarray]:
    """
    Loads one PAMAP2 subject file (.dat), extracts ankle accelerometer (±16g),
    ankle gyroscope, and chest accelerometer, converts units to g and deg/s,
    interpolates NaN gaps, and resamples cleanly from 100 Hz to 60 Hz.
    """
    cols = [0, 1, 2, 38, 39, 40, 44, 45, 46, 21, 22, 23]
    df = pd.read_csv(filepath, sep=r"\s+", header=None, usecols=cols, na_values=["NaN", "nan"])
    df.columns = [
        "t", "act", "hr",
        "ankle_ax", "ankle_ay", "ankle_az",
        "ankle_gx", "ankle_gy", "ankle_gz",
        "chest_ax", "chest_ay", "chest_az",
    ]
    # Keep locomotion activities representing real intensity & terrain transitions
    df = df[df["act"].isin(PAMAP2_ACTIVITIES_TARGET.keys())].copy()
    if len(df) < 600:
        return {}

    # Interpolate missing sensor rows causally (forward-fill fallback)
    sensor_cols = ["ankle_ax", "ankle_ay", "ankle_az", "ankle_gx", "ankle_gy", "ankle_gz", "chest_ax", "chest_ay", "chest_az"]
    df[sensor_cols] = df[sensor_cols].interpolate(method="linear", limit_direction="both").ffill().bfill()
    df["hr"] = df["hr"].interpolate(method="linear", limit_direction="both").ffill().bfill()

    # Resultant ankle tibial shock magnitude (in g) & ankle gyro magnitude (deg/s)
    ankle_acc_g = np.sqrt(df["ankle_ax"] ** 2 + df["ankle_ay"] ** 2 + df["ankle_az"] ** 2).values / G_ACC
    ankle_gyro_z = np.degrees(df["ankle_gz"].values)  # sagittal plane swing proxy (deg/s)
    chest_acc_g = np.sqrt(df["chest_ax"] ** 2 + df["chest_ay"] ** 2 + df["chest_az"] ** 2).values / G_ACC
    act_arr = df["act"].values.astype(int)
    hr_arr = df["hr"].fillna(110.0).values

    # Resample 100 Hz -> 60 Hz (ratio 3/5)
    n_new = int(round(len(ankle_acc_g) * target_fs / raw_fs))
    idx_old = np.linspace(0, len(ankle_acc_g) - 1, len(ankle_acc_g))
    idx_new = np.linspace(0, len(ankle_acc_g) - 1, n_new)

    kin_60 = np.vstack([
        np.interp(idx_new, idx_old, np.clip(ankle_gyro_z * 0.12 + 30.0, -10.0, 82.0)),  # scaled flexion-proxy deg
        np.interp(idx_new, idx_old, np.clip(chest_acc_g * 3.0, -4.0, 26.0)),            # dynamic trunk sway proxy
        np.interp(idx_new, idx_old, np.clip(ankle_acc_g, 0.0, 22.0)),                   # true tibial shock (g)
    ]).T
    act_60 = act_arr[np.round(idx_new).astype(int)]
    hr_60 = np.interp(idx_new, idx_old, hr_arr)

    return {
        "subject_id": os.path.basename(filepath).replace(".dat", ""),
        "true_kin": kin_60,
        "activity_id": act_60,
        "heart_rate": hr_60,
        "fs": target_fs,
    }


def load_opencap_mot(filepath: str, target_fs: int = 60) -> Dict[str, np.ndarray]:
    """
    Loads an OpenCap / OpenSim .mot kinematics file (header ends at 'endheader').
    Extracts knee flexion angle, hip/knee frontal proxy, and vertical pelvis proxy.
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    start_idx = 0
    for i, line in enumerate(lines):
        if line.strip().lower() == "endheader":
            start_idx = i + 1
            break
    df = pd.read_csv(filepath, sep=r"\s+", skiprows=start_idx)
    if "time" not in df.columns or len(df) < 120:
        return {}

    def pick_col(candidates: List[str], default_val: float = 0.0) -> np.ndarray:
        for c in candidates:
            if c in df.columns:
                return df[c].interpolate(limit_direction="both").fillna(default_val).values
        return np.full(len(df), default_val)

    knee_flex = pick_col(["knee_angle_r", "knee_angle_l", "knee_flexion_r"])
    frontal_proxy = pick_col(["hip_adduction_r", "hip_adduction_l", "pelvis_list"])
    pelvis_ty = pick_col(["pelvis_ty", "pelvis_tz"], default_val=1.0)
    t_arr = df["time"].values
    dt = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else (1.0 / target_fs)
    # Approximate vertical acceleration shock (g) from pelvis vertical position
    pelvis_acc_g = np.abs(np.gradient(np.gradient(pelvis_ty, dt), dt)) / G_ACC + 1.0

    kin = np.vstack([
        np.clip(knee_flex, -10.0, 82.0),
        np.clip(frontal_proxy, -4.0, 26.0),
        np.clip(pelvis_acc_g, 0.0, 22.0),
    ]).T
    return {
        "subject_id": os.path.splitext(os.path.basename(filepath))[0],
        "true_kin": kin,
        "activity_id": np.full(len(kin), 5, dtype=int),
        "heart_rate": np.full(len(kin), 140.0),
        "fs": int(round(1.0 / max(dt, 1e-4))),
    }


def segment_into_strides(rec: Dict[str, np.ndarray], stride_len: int = 21) -> Tuple[np.ndarray, np.ndarray]:
    """Segments a 60 Hz real recording into non-overlapping stride windows (~0.35s) and builds a biomechanical overload index."""
    kin = rec["true_kin"]
    hr = rec["heart_rate"]
    n_strides = len(kin) // stride_len
    gt_risk = np.zeros(n_strides)
    for s in range(n_strides):
        i0, i1 = s * stride_len, (s + 1) * stride_len
        seg = kin[i0:i1]
        peak_tibia = float(np.max(seg[:, 2]))
        peak_valgus = float(np.max(seg[:, 1]))
        hr_norm = float(np.clip((np.mean(hr[i0:i1]) - 70.0) / 110.0, 0.0, 1.0))
        # Real-data biomechanical load proxy (combines tibial impact shock + frontal sway + physiological HR load)
        raw = 6.5 * max(0.0, peak_tibia - 1.5) + 1.8 * max(0.0, peak_valgus - 2.0) + 28.0 * hr_norm
        gt_risk[s] = float(np.clip(raw, 0.0, 100.0))
    return n_strides, gt_risk


def inject_bursty_occlusion(true_kin: np.ndarray, occlusion_rate: float = 0.15, seed: int = 42) -> np.ndarray:
    """Injects reproducible keypoint occlusion / IMU saturation spikes onto clean real signals."""
    rng = np.random.default_rng(seed)
    obs = true_kin.copy()
    n = len(obs)
    obs += rng.normal(0.0, np.array([1.8, 1.1, 0.8]), size=obs.shape)
    if occlusion_rate > 0:
        avg_burst = 3
        n_bursts = int(round((n * occlusion_rate) / avg_burst))
        starts = rng.integers(0, max(1, n - avg_burst), size=n_bursts)
        for st in starts:
            blen = int(rng.integers(1, 5))
            end = min(n, st + blen)
            spike = rng.choice([-1.0, 1.0], size=3) * np.array([25.0, 15.0, 10.0]) * rng.uniform(0.8, 1.4, size=3)
            obs[st:end] += spike
    return obs


def evaluate_loso_real(
    records: List[Dict[str, np.ndarray]],
    out_dir: str,
    occlusion_rate: float = 0.15,
    feedback_delay: int = 1,
    tag: str = "real",
) -> pd.DataFrame:
    """Runs strict Leave-One-Subject-Out (LOSO) validation of KineGuard-CP v2 vs baselines."""
    os.makedirs(out_dir, exist_ok=True)
    stride_len = 21  # ~0.35s @ 60 Hz
    rows = []
    filter_rows = []

    prepared = []
    for idx, rec in enumerate(records):
        n_strides, gt_risk = segment_into_strides(rec, stride_len=stride_len)
        if n_strides < 40:
            continue
        true_k = rec["true_kin"][: n_strides * stride_len]
        obs_k = inject_bursty_occlusion(true_k, occlusion_rate=occlusion_rate, seed=700 + idx)

        est_ma = kg.filter_moving_average(obs_k, window=5)
        est_kf, innov_kf = kg.filter_standard_kf(obs_k)
        est_v2, innov_v2 = kg.filter_pc_aekf_v2(obs_k, use_gating=True, use_physics_clamp=True)

        for fname, est in [("Raw_Sensor", obs_k), ("Moving_Avg", est_ma), ("Standard_KF", est_kf), ("PC_AEKF_v2", est_v2)]:
            filter_rows.append({
                "subject": rec["subject_id"],
                "method": fname,
                "tibia_rmse": float(np.sqrt(np.mean((est[:, 2] - true_k[:, 2]) ** 2))),
                "overall_rmse": float(np.sqrt(np.mean((est - true_k) ** 2))),
            })

        prepared.append({
            "subject_id": rec["subject_id"],
            "n_strides": n_strides,
            "gt_risk": gt_risk,
            "X_raw": kg.extract_stride_features(obs_k, np.zeros(len(obs_k)), stride_len, n_strides, include_innov_feature=False),
            "X_v2": kg.extract_stride_features(est_v2, innov_v2, stride_len, n_strides, include_innov_feature=True),
        })

    if len(prepared) < 3:
        raise ValueError(f"Need at least 3 valid subjects for LOSO evaluation, got {len(prepared)}.")

    for test_idx in range(len(prepared)):
        others = [p for i, p in enumerate(prepared) if i != test_idx]
        # Split remaining subjects into Train and Calibration (zero leakage!)
        n_cal = max(1, len(others) // 4)
        train_set = others[:-n_cal]
        cal_set = others[-n_cal:]
        test_sub = prepared[test_idx]

        configs = [
            ("Raw + Static SCP", "X_raw", "Static_SCP", False),
            ("PC-AEKF v2 + Static SCP", "X_v2", "Static_SCP", False),
            ("PC-AEKF v2 + Rolling CP", "X_v2", "Rolling_CP", True),
            ("KineGuard-CP v2 (Full)", "X_v2", "ACI", True),
        ]
        for cfg_name, x_key, uq_mode, use_bias in configs:
            X_tr = np.vstack([p[x_key] for p in train_set])
            y_tr = np.concatenate([p["gt_risk"] for p in train_set])
            model = kg.RidgeRiskPredictor(alpha=15.0).fit(X_tr, y_tr)

            cal_res = np.concatenate([np.abs(p["gt_risk"] - model.predict(p[x_key])) for p in cal_set])
            base_preds = model.predict(test_sub[x_key])
            res_uq = kg.run_online_uq_pipeline(
                cal_res, base_preds, test_sub["gt_risk"], uq_mode=uq_mode,
                use_bias_adapt=use_bias, ewma_eta=0.22, alpha=0.10, gamma=0.04,
                window_size=35, feedback_delay=feedback_delay,
            )
            y_t = test_sub["gt_risk"]
            lo, hi = res_uq["lo"], res_uq["hi"]
            cov = float(np.mean((y_t >= lo) & (y_t <= hi)))
            winkler = kg.winkler_interval_score(y_t, lo, hi, alpha=0.10)
            rmse = float(np.sqrt(np.mean((y_t - res_uq["preds"]) ** 2)))
            rows.append({
                "subject": test_sub["subject_id"],
                "method": cfg_name,
                "rmse": rmse,
                "coverage": cov,
                "mean_width": float(np.mean(hi - lo)),
                "winkler": winkler,
            })

    df_res = pd.DataFrame(rows)
    df_filt = pd.DataFrame(filter_rows)
    df_res.to_csv(os.path.join(out_dir, f"phase2_{tag}_loso_results.csv"), index=False)
    df_filt.to_csv(os.path.join(out_dir, f"phase2_{tag}_filter_rmse.csv"), index=False)

    print(f"\n=== PHASE 2 ({tag.upper()}) FILTER RMSE (Occlusion={occlusion_rate*100:.0f}%) ===")
    print(df_filt.groupby("method")[["tibia_rmse", "overall_rmse"]].mean().round(3))
    print(f"\n=== PHASE 2 ({tag.upper()}) LOSO RISK & UQ SUMMARY (delay={feedback_delay}, n={len(prepared)} subjects) ===")
    print(df_res.groupby("method")[["rmse", "coverage", "mean_width", "winkler"]].mean().round(3))

    return df_res


def main():
    parser = argparse.ArgumentParser(description="KineGuard-CP v2 Phase 2 Real-World Validation Pipeline")
    parser.add_argument("--mode", choices=["demo", "pamap2", "opencap"], default="demo")
    parser.add_argument("--data-dir", type=str, default=".", help="Directory containing PAMAP2 .dat or OpenCap .mot files")
    parser.add_argument("--out-dir", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_phase2"))
    parser.add_argument("--occlusion-rate", type=float, default=0.15)
    parser.add_argument("--delay", type=int, default=1)
    args = parser.parse_args()

    if args.mode == "pamap2":
        files = sorted(glob.glob(os.path.join(args.data_dir, "subject*.dat")))
        if not files:
            raise FileNotFoundError(f"No PAMAP2 subject*.dat files found in {args.data_dir}")
        records = [r for r in (load_pamap2_subject(f) for f in files) if r]
        evaluate_loso_real(records, args.out_dir, args.occlusion_rate, args.delay, tag="pamap2")
    elif args.mode == "opencap":
        files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.mot"), recursive=True))
        if not files:
            raise FileNotFoundError(f"No OpenCap .mot files found in {args.data_dir}")
        records = [r for r in (load_opencap_mot(f) for f in files) if r]
        evaluate_loso_real(records, args.out_dir, args.occlusion_rate, args.delay, tag="opencap")
    else:
        print("Running --mode demo self-test (6 synthetic subjects formatted identically to PAMAP2 records)...")
        cohort = kg.generate_athlete_cohort(6, seed=999)
        records = []
        for ath in cohort:
            sim = kg.simulate_athlete_session(ath, n_strides=140, occlusion_rate=0.0, terrain_shift=True, seed=999 + ath.athlete_id)
            records.append({
                "subject_id": f"demo_sub{ath.athlete_id + 1}",
                "true_kin": sim["true_kin"],
                "activity_id": np.where(np.arange(len(sim["true_kin"])) < 1600, 4, 5),
                "heart_rate": np.linspace(105.0, 172.0, len(sim["true_kin"])),
                "fs": 60,
            })
        evaluate_loso_real(records, args.out_dir, args.occlusion_rate, args.delay, tag="demo")


if __name__ == "__main__":
    main()