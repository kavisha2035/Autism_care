"""
data_pipeline/synthetic_data_gen.py

Generates realistic synthetic training data for all three modalities:
  1. Gaze / gesture / pose features  (video pipeline output)
  2. EEG features                     (EEG pipeline output)
  3. Caregiver questionnaire scores   (M-CHAT-R style)

ASD class (label=1) has statistically distinct distributions from
non-ASD (label=0) based on published behavioral research, making
the synthetic data clinically plausible for model development.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from typing import Tuple

from src.utils.helpers import load_config, set_seed


# ─────────────────────────────────────────────────────────────
# GAZE / VIDEO FEATURES
# ─────────────────────────────────────────────────────────────

def generate_gaze_features(
    n_samples: int,
    label: int,
    noise_std: float = 0.05,
    rng: np.random.Generator = None
) -> np.ndarray:
    """
    Generate synthetic gaze + gesture + pose features (30-dim vector).

    ASD signatures used (literature-backed):
      - Reduced joint attention (lower mutual gaze duration)
      - Atypical gaze patterns (higher variance in scan paths)
      - Reduced pointing / gesture rate
      - Atypical postural sway
    """
    if rng is None:
        rng = np.random.default_rng(42)

    features = []
    for _ in range(n_samples):
        if label == 1:  # ASD
            gaze = [
                rng.normal(0.35, 0.12),   # mutual gaze duration (lower)
                rng.normal(0.65, 0.20),   # gaze variance (higher)
                rng.normal(0.25, 0.10),   # joint attention score (lower)
                rng.normal(0.55, 0.15),   # scan path length (higher)
                rng.normal(0.20, 0.08),   # social referencing rate (lower)
                rng.normal(0.70, 0.18),   # peripheral gaze ratio (higher)
                rng.normal(0.30, 0.12),   # face fixation duration (lower)
                rng.normal(0.60, 0.20),   # object fixation duration (higher)
                rng.normal(0.25, 0.10),   # gaze switching rate (lower)
                rng.normal(0.45, 0.15),   # anticipatory gaze (lower)
                rng.normal(0.30, 0.12),   # eye contact initiation (lower)
                rng.normal(0.55, 0.18),   # gaze aversion rate (higher)
            ]
            gesture = [
                rng.normal(0.20, 0.10),   # pointing frequency (lower)
                rng.normal(0.25, 0.12),   # gesture variety (lower)
                rng.normal(0.35, 0.15),   # hand-to-face contact
                rng.normal(0.60, 0.20),   # repetitive hand movements (higher)
                rng.normal(0.30, 0.12),   # wave / greeting (lower)
                rng.normal(0.50, 0.18),   # self-stimulatory gestures (higher)
                rng.normal(0.20, 0.08),   # communicative gestures (lower)
                rng.normal(0.55, 0.20),   # motor stereotypies (higher)
                rng.normal(0.40, 0.15),   # fine motor fluency
                rng.normal(0.35, 0.12),   # imitation score (lower)
            ]
            pose = [
                rng.normal(0.55, 0.18),   # postural sway (higher)
                rng.normal(0.30, 0.12),   # body orientation (lower social)
                rng.normal(0.60, 0.20),   # proximity maintenance variability
                rng.normal(0.25, 0.10),   # approach behavior (lower)
                rng.normal(0.50, 0.18),   # motor coordination score
                rng.normal(0.35, 0.15),   # adaptive posture (lower)
                rng.normal(0.45, 0.18),   # trunk movement fluency
                rng.normal(0.55, 0.20),   # gait irregularity (higher)
            ]
        else:  # Non-ASD
            gaze = [
                rng.normal(0.72, 0.10),
                rng.normal(0.30, 0.12),
                rng.normal(0.75, 0.10),
                rng.normal(0.35, 0.12),
                rng.normal(0.70, 0.10),
                rng.normal(0.25, 0.10),
                rng.normal(0.65, 0.12),
                rng.normal(0.30, 0.12),
                rng.normal(0.68, 0.10),
                rng.normal(0.72, 0.10),
                rng.normal(0.70, 0.10),
                rng.normal(0.20, 0.10),
            ]
            gesture = [
                rng.normal(0.65, 0.10),
                rng.normal(0.70, 0.10),
                rng.normal(0.30, 0.12),
                rng.normal(0.20, 0.08),
                rng.normal(0.72, 0.10),
                rng.normal(0.15, 0.08),
                rng.normal(0.68, 0.10),
                rng.normal(0.15, 0.08),
                rng.normal(0.75, 0.10),
                rng.normal(0.72, 0.10),
            ]
            pose = [
                rng.normal(0.25, 0.10),
                rng.normal(0.72, 0.10),
                rng.normal(0.30, 0.12),
                rng.normal(0.70, 0.10),
                rng.normal(0.72, 0.10),
                rng.normal(0.68, 0.10),
                rng.normal(0.70, 0.10),
                rng.normal(0.25, 0.10),
            ]

        f = np.array(gaze + gesture + pose, dtype=np.float32)
        f += rng.normal(0, noise_std, size=f.shape).astype(np.float32)
        f = np.clip(f, 0.0, 1.0)
        features.append(f)

    return np.array(features)


# ─────────────────────────────────────────────────────────────
# EEG FEATURES
# ─────────────────────────────────────────────────────────────

def generate_eeg_features(
    n_samples: int,
    label: int,
    n_channels: int = 19,
    noise_std: float = 0.05,
    rng: np.random.Generator = None
) -> np.ndarray:
    """
    Generate synthetic EEG spectral + connectivity features (114-dim).

    ASD EEG signatures (literature-backed):
      - Elevated theta/alpha ratio
      - Reduced gamma coherence (especially frontal)
      - Atypical hemispheric asymmetry
      - Reduced mu rhythm suppression (mirror neuron marker)
      - Increased long-range functional connectivity variability
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # 5 bands × 19 channels = 95 spectral features
    # 19 inter-channel coherence pairs (summary) = 19 connectivity features
    # Total = 114
    features = []
    bands = ["delta", "theta", "alpha", "beta", "gamma"]

    for _ in range(n_samples):
        spectral = []
        for band in bands:
            for ch in range(n_channels):
                if label == 1:  # ASD patterns
                    if band == "theta":
                        val = rng.normal(0.70, 0.15)   # elevated theta
                    elif band == "alpha":
                        val = rng.normal(0.55, 0.15)   # atypical alpha
                    elif band == "gamma":
                        val = rng.normal(0.30, 0.12)   # reduced gamma
                    elif band == "beta":
                        val = rng.normal(0.45, 0.12)
                    else:  # delta
                        val = rng.normal(0.50, 0.12)
                else:  # Non-ASD
                    if band == "theta":
                        val = rng.normal(0.40, 0.10)
                    elif band == "alpha":
                        val = rng.normal(0.65, 0.10)
                    elif band == "gamma":
                        val = rng.normal(0.55, 0.12)
                    elif band == "beta":
                        val = rng.normal(0.50, 0.10)
                    else:
                        val = rng.normal(0.45, 0.10)
                spectral.append(val)

        # Connectivity / coherence summary features (19 dims)
        connectivity = []
        for ch in range(n_channels):
            if label == 1:
                conn = rng.normal(0.35, 0.15)  # reduced frontal coherence
            else:
                conn = rng.normal(0.62, 0.12)
            connectivity.append(conn)

        f = np.array(spectral + connectivity, dtype=np.float32)
        f += rng.normal(0, noise_std, size=f.shape).astype(np.float32)
        f = np.clip(f, 0.0, 1.0)
        features.append(f)

    return np.array(features)


# ─────────────────────────────────────────────────────────────
# CAREGIVER QUESTIONNAIRE
# ─────────────────────────────────────────────────────────────

def generate_caregiver_features(
    n_samples: int,
    label: int,
    noise_std: float = 0.05,
    rng: np.random.Generator = None
) -> np.ndarray:
    """
    Generate synthetic caregiver questionnaire scores (50-dim).

    Based on:
      - M-CHAT-R/F (20 items) — social communication concerns
      - Sensory Processing Measure (14 items)
      - Repetitive Behavior Scale (16 items)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    features = []
    for _ in range(n_samples):
        if label == 1:  # ASD
            mchat   = rng.normal(0.72, 0.15, 20)  # high concern
            sensory = rng.normal(0.68, 0.18, 14)  # sensory issues
            rbq     = rng.normal(0.75, 0.15, 16)  # repetitive behaviors
        else:
            mchat   = rng.normal(0.20, 0.12, 20)
            sensory = rng.normal(0.25, 0.12, 14)
            rbq     = rng.normal(0.18, 0.10, 16)

        f = np.concatenate([mchat, sensory, rbq]).astype(np.float32)
        f += rng.normal(0, noise_std, size=f.shape).astype(np.float32)
        f = np.clip(f, 0.0, 1.0)
        features.append(f)

    return np.array(features)


# ─────────────────────────────────────────────────────────────
# MAIN GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_all_synthetic_data(cfg: dict) -> dict:
    """
    Generate and save synthetic datasets for all three modalities.
    Returns a dict of numpy arrays with keys:
      gaze_X, gaze_y, eeg_X, eeg_y, caregiver_X, caregiver_y
    """
    set_seed(cfg["project"]["seed"])
    rng = np.random.default_rng(cfg["project"]["seed"])

    n_per_class = cfg["synthetic"]["n_samples_per_class"]
    noise       = cfg["synthetic"]["noise_std"]
    out_dir     = Path(cfg["paths"]["data_synthetic"])
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = {}

    for modality, gen_fn, x_key in [
        ("gaze",       generate_gaze_features,      "gaze_X"),
        ("eeg",        generate_eeg_features,        "eeg_X"),
        ("caregiver",  generate_caregiver_features,  "caregiver_X"),
    ]:
        logger.info(f"Generating synthetic {modality} data ({n_per_class} per class)...")

        X_asd    = gen_fn(n_per_class, label=1, noise_std=noise, rng=rng)
        X_nonasd = gen_fn(n_per_class, label=0, noise_std=noise, rng=rng)

        X = np.vstack([X_nonasd, X_asd])
        y = np.array([0] * n_per_class + [1] * n_per_class, dtype=np.int64)

        # Shuffle
        idx = rng.permutation(len(y))
        X, y = X[idx], y[idx]

        # Save
        np.save(out_dir / f"{modality}_X.npy", X)
        np.save(out_dir / f"{modality}_y.npy", y)

        datasets[x_key] = X
        datasets[x_key.replace("_X", "_y")] = y

        logger.info(f"  {modality}: X shape={X.shape}, class balance={y.mean():.2f}")

    # Also save a combined features CSV for EDA
    combined_df = pd.DataFrame({
        "label": datasets["gaze_y"],
        "gaze_mean": datasets["gaze_X"].mean(axis=1),
        "eeg_mean":  datasets["eeg_X"].mean(axis=1),
        "caregiver_mean": datasets["caregiver_X"].mean(axis=1),
    })
    combined_df.to_csv(out_dir / "combined_summary.csv", index=False)
    logger.info(f"Synthetic data saved to {out_dir}")

    return datasets


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config("config.yaml")
    datasets = generate_all_synthetic_data(cfg)
    print("\nGenerated datasets:")
    for k, v in datasets.items():
        if isinstance(v, np.ndarray):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")