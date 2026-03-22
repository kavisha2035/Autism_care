"""
data_pipeline/eeg_processor.py

EEG signal processing pipeline:
  1. Load .edf / .csv EEG files
  2. Artifact removal (amplitude threshold)
  3. Bandpass filtering per frequency band
  4. Epoch extraction with overlap
  5. Feature extraction:
     - Bandpower (5 bands × N channels)
     - Spectral entropy
     - Inter-channel coherence (summary)
  6. Save feature arrays to data/features/
"""

import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
from loguru import logger
from scipy import signal as scipy_signal
from scipy.stats import entropy as scipy_entropy

try:
    import mne
    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False
    logger.warning("MNE not installed. Using scipy-only EEG processing.")

from src.utils.helpers import load_config


# ─────────────────────────────────────────────────────────────
# SIGNAL UTILITIES
# ─────────────────────────────────────────────────────────────

def bandpass_filter(
    data: np.ndarray,
    low_freq: float,
    high_freq: float,
    sfreq: float,
    order: int = 4
) -> np.ndarray:
    """
    Apply a Butterworth bandpass filter to EEG data.
    data: (n_channels, n_samples)
    Returns: filtered array of same shape
    """
    nyquist = sfreq / 2.0
    low  = low_freq  / nyquist
    high = high_freq / nyquist
    low  = max(low,  0.001)
    high = min(high, 0.999)

    b, a = scipy_signal.butter(order, [low, high], btype="band")
    return scipy_signal.filtfilt(b, a, data, axis=-1)


def compute_bandpower(
    epoch: np.ndarray,
    sfreq: float,
    band_low: float,
    band_high: float
) -> np.ndarray:
    """
    Compute average bandpower per channel using Welch's method.
    epoch: (n_channels, n_samples)
    Returns: (n_channels,) bandpower array
    """
    freqs, psd = scipy_signal.welch(epoch, fs=sfreq, nperseg=min(256, epoch.shape[-1]))
    band_mask = (freqs >= band_low) & (freqs <= band_high)
    if band_mask.sum() == 0:
        return np.zeros(epoch.shape[0])
    return psd[:, band_mask].mean(axis=1)


def compute_spectral_entropy(epoch: np.ndarray, sfreq: float) -> np.ndarray:
    """
    Compute normalized spectral entropy per channel.
    Returns: (n_channels,)
    """
    _, psd = scipy_signal.welch(epoch, fs=sfreq, nperseg=min(256, epoch.shape[-1]))
    psd_norm = psd / (psd.sum(axis=1, keepdims=True) + 1e-8)
    entropies = np.array([scipy_entropy(row) for row in psd_norm])
    # Normalize to [0, 1]
    max_ent = np.log(psd.shape[-1]) + 1e-8
    return entropies / max_ent


def compute_coherence_summary(epoch: np.ndarray, sfreq: float) -> np.ndarray:
    """
    Compute mean coherence between all channel pairs.
    Returns a (n_channels,) summary — mean coherence per channel.
    """
    n_ch = epoch.shape[0]
    coherence_per_ch = np.zeros(n_ch)

    for i in range(n_ch):
        pair_coherences = []
        for j in range(n_ch):
            if i != j:
                f, Cxy = scipy_signal.coherence(
                    epoch[i], epoch[j],
                    fs=sfreq,
                    nperseg=min(128, epoch.shape[-1])
                )
                pair_coherences.append(Cxy.mean())
        coherence_per_ch[i] = np.mean(pair_coherences) if pair_coherences else 0.0

    return coherence_per_ch


def remove_artifacts(
    data: np.ndarray,
    threshold_uv: float = 100.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove epochs where any channel exceeds the amplitude threshold.
    data: (n_epochs, n_channels, n_samples)
    Returns: (clean_data, artifact_mask) where artifact_mask[i]=True means kept
    """
    max_amp = np.abs(data).max(axis=(1, 2))
    mask    = max_amp < threshold_uv
    clean   = data[mask]
    n_removed = (~mask).sum()
    if n_removed > 0:
        logger.info(f"Artifact rejection: removed {n_removed}/{len(data)} epochs")
    return clean, mask


# ─────────────────────────────────────────────────────────────
# EPOCH EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_epochs(
    data: np.ndarray,
    sfreq: float,
    epoch_duration: float,
    overlap: float
) -> np.ndarray:
    """
    Slice continuous EEG data into overlapping epochs.
    data: (n_channels, n_samples)
    Returns: (n_epochs, n_channels, epoch_samples)
    """
    epoch_samples = int(epoch_duration * sfreq)
    step_samples  = int(epoch_samples * (1 - overlap))
    n_channels, n_samples = data.shape

    epochs = []
    start  = 0
    while start + epoch_samples <= n_samples:
        epoch = data[:, start : start + epoch_samples]
        epochs.append(epoch)
        start += step_samples

    if len(epochs) == 0:
        logger.warning("No epochs could be extracted — signal too short.")
        return np.empty((0, n_channels, epoch_samples))

    return np.array(epochs)  # (n_epochs, n_channels, epoch_samples)


# ─────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_eeg_features(
    epoch: np.ndarray,
    sfreq: float,
    freq_bands: dict
) -> np.ndarray:
    """
    Extract all EEG features from a single epoch.
    epoch: (n_channels, n_samples)
    Returns: (114,) feature vector
      - 5 bands × 19 channels = 95 bandpower features
      - 19 coherence summary features
    """
    n_channels = epoch.shape[0]
    all_features = []

    # Bandpower per band per channel
    for band_name, (low, high) in freq_bands.items():
        bp = compute_bandpower(epoch, sfreq, low, high)
        # Log-normalize bandpower
        bp_log = np.log1p(bp)
        all_features.append(bp_log)

    # Coherence summary
    coh = compute_coherence_summary(epoch, sfreq)
    all_features.append(coh)

    feature_vec = np.concatenate(all_features).astype(np.float32)
    return feature_vec  # (5*19 + 19) = 114


def extract_features_from_epochs(
    epochs: np.ndarray,
    sfreq: float,
    freq_bands: dict
) -> np.ndarray:
    """
    Extract features from all epochs.
    epochs: (n_epochs, n_channels, epoch_samples)
    Returns: (n_epochs, 114)
    """
    features = []
    for ep in epochs:
        f = extract_eeg_features(ep, sfreq, freq_bands)
        features.append(f)
    return np.array(features)


# ─────────────────────────────────────────────────────────────
# EEG PROCESSOR CLASS
# ─────────────────────────────────────────────────────────────

class EEGProcessor:
    """
    Full EEG processing pipeline from raw signal to feature vectors.
    """

    def __init__(self, cfg: dict):
        self.cfg    = cfg
        self.ecfg   = cfg["eeg"]
        self.sfreq  = self.ecfg["sampling_rate"]
        self.n_ch   = self.ecfg["n_channels"]
        self.epoch_duration = self.ecfg["epoch_duration"]
        self.overlap        = self.ecfg["overlap"]
        self.threshold      = self.ecfg["artifact_threshold"]
        self.freq_bands     = {
            k: v for k, v in self.ecfg["freq_bands"].items()
        }

    def process_raw_array(
        self,
        data: np.ndarray,
        return_mean: bool = True
    ) -> np.ndarray:
        """
        Full pipeline on a raw EEG array.
        data: (n_channels, n_samples)  in µV
        return_mean: if True, return mean across epochs → (114,)
                     if False, return all epochs → (n_epochs, 114)
        """
        # 1. Bandpass filter (0.5–45 Hz)
        data_filtered = bandpass_filter(
            data,
            low_freq=self.freq_bands["delta"][0],
            high_freq=self.freq_bands["gamma"][1],
            sfreq=self.sfreq
        )

        # 2. Extract epochs
        epochs = extract_epochs(
            data_filtered,
            self.sfreq,
            self.epoch_duration,
            self.overlap
        )

        if len(epochs) == 0:
            logger.warning("No valid epochs — returning zeros.")
            return np.zeros(114, dtype=np.float32)

        # 3. Artifact removal
        clean_epochs, _ = remove_artifacts(epochs, self.threshold)

        if len(clean_epochs) == 0:
            logger.warning("All epochs removed as artifacts — returning zeros.")
            return np.zeros(114, dtype=np.float32)

        # 4. Feature extraction
        features = extract_features_from_epochs(
            clean_epochs,
            self.sfreq,
            self.freq_bands
        )

        # 5. Normalize per feature across epochs
        mean_f = features.mean(axis=0)
        std_f  = features.std(axis=0) + 1e-8
        features_norm = (features - mean_f) / std_f

        if return_mean:
            return features_norm.mean(axis=0)  # (114,)
        return features_norm                   # (n_epochs, 114)

    def process_edf_file(self, edf_path: str) -> Optional[np.ndarray]:
        """
        Load and process an EDF file.
        Requires MNE. Returns (114,) feature vector or None on failure.
        """
        if not MNE_AVAILABLE:
            logger.error("MNE not available. Cannot read EDF files.")
            return None

        try:
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            data, _ = raw.get_data(return_times=True)
            data_uv  = data * 1e6  # convert V to µV
            logger.info(f"Loaded EDF: {edf_path}, shape={data_uv.shape}")
            return self.process_raw_array(data_uv[:self.n_ch])
        except Exception as e:
            logger.error(f"Failed to process EDF {edf_path}: {e}")
            return None

    def process_csv_file(self, csv_path: str) -> Optional[np.ndarray]:
        """
        Load EEG from a CSV (rows=samples, cols=channels).
        Returns (114,) feature vector or None on failure.
        """
        import pandas as pd
        try:
            df = pd.read_csv(csv_path)
            data = df.values.T.astype(np.float32)  # (n_channels, n_samples)
            logger.info(f"Loaded CSV EEG: {csv_path}, shape={data.shape}")
            return self.process_raw_array(data[:self.n_ch])
        except Exception as e:
            logger.error(f"Failed to process CSV {csv_path}: {e}")
            return None

    def generate_synthetic_raw(self, label: int = 0) -> np.ndarray:
        """
        Generate a synthetic raw EEG signal for testing (n_channels, 30s).
        label=1 → ASD patterns, label=0 → non-ASD
        """
        n_samples = int(30 * self.sfreq)  # 30 seconds
        t = np.linspace(0, 30, n_samples)
        data = np.zeros((self.n_ch, n_samples), dtype=np.float32)

        rng = np.random.default_rng(42)

        for ch in range(self.n_ch):
            # Base noise
            noise = rng.normal(0, 5, n_samples)

            # Add frequency components
            if label == 1:  # ASD: elevated theta
                theta_amp = rng.uniform(15, 25)
                alpha_amp = rng.uniform(5, 12)
                gamma_amp = rng.uniform(2, 6)
            else:           # Non-ASD: elevated alpha/gamma
                theta_amp = rng.uniform(5, 12)
                alpha_amp = rng.uniform(15, 25)
                gamma_amp = rng.uniform(8, 15)

            data[ch] = (
                noise
                + theta_amp * np.sin(2 * np.pi * 6  * t + rng.uniform(0, 2*np.pi))
                + alpha_amp * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2*np.pi))
                + gamma_amp * np.sin(2 * np.pi * 40 * t + rng.uniform(0, 2*np.pi))
            )

        return data  # µV scale


# ─────────────────────────────────────────────────────────────
# BATCH PROCESSING
# ─────────────────────────────────────────────────────────────

def process_eeg_directory(eeg_dir: str, cfg: dict) -> dict:
    """
    Process all EDF/CSV files in eeg_dir.
    Returns {filename: feature_vector}
    """
    processor = EEGProcessor(cfg)
    eeg_dir   = Path(eeg_dir)
    save_dir  = Path(cfg["paths"]["data_features"])
    save_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    files   = list(eeg_dir.glob("*.edf")) + list(eeg_dir.glob("*.csv"))

    for f in files:
        if f.suffix == ".edf":
            feat = processor.process_edf_file(str(f))
        else:
            feat = processor.process_csv_file(str(f))

        if feat is not None:
            out_path = save_dir / f"{f.stem}_eeg.npy"
            np.save(str(out_path), feat)
            results[f.name] = feat

    logger.info(f"EEG processing complete: {len(results)}/{len(files)} files.")
    return results


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config("config.yaml")

    # Demo: generate and process a synthetic EEG
    processor = EEGProcessor(cfg)

    print("Testing with synthetic ASD EEG signal...")
    raw_asd    = processor.generate_synthetic_raw(label=1)
    feat_asd   = processor.process_raw_array(raw_asd)
    print(f"  ASD features shape: {feat_asd.shape}, mean: {feat_asd.mean():.4f}")

    print("Testing with synthetic non-ASD EEG signal...")
    raw_nonasd  = processor.generate_synthetic_raw(label=0)
    feat_nonasd = processor.process_raw_array(raw_nonasd)
    print(f"  Non-ASD features shape: {feat_nonasd.shape}, mean: {feat_nonasd.mean():.4f}")