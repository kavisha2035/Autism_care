"""
utils/helpers.py
Shared utilities: config loading, seeding, device selection, metrics.
"""

import os
import random
import yaml
import numpy as np
import torch
from pathlib import Path
from loguru import logger
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)


# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    """Load and return the YAML config as a dict."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config loaded from {config_path}")
    return cfg


# ─────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Global seed set to {seed}")


# ─────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────

def get_device(preference: str = "auto") -> torch.device:
    """
    Return the best available device.
    preference: 'auto' | 'cpu' | 'cuda'
    """
    if preference == "cpu":
        device = torch.device("cpu")
    elif preference == "cuda":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            device = torch.device("cpu")
    else:  # auto
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    return device


# ─────────────────────────────────────────────────────────────
# PATH MANAGEMENT
# ─────────────────────────────────────────────────────────────

def ensure_dirs(cfg: dict):
    """Create all output directories from config if they don't exist."""
    for key, path in cfg["paths"].items():
        Path(path).mkdir(parents=True, exist_ok=True)
    logger.info("All output directories verified.")


# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
    label_names: list = ["Non-ASD", "ASD"]
) -> dict:
    """
    Compute a comprehensive set of classification metrics.

    Args:
        y_true:  Ground truth labels (0/1)
        y_pred:  Predicted labels (0/1)
        y_prob:  Predicted probabilities for class 1 (optional, for AUC)
        label_names: Class names for the report

    Returns:
        dict with all metrics
    """
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="binary")
    cm  = confusion_matrix(y_true, y_pred)

    # Sensitivity (recall for ASD class) and Specificity
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    ppv = tp / (tp + fp + 1e-8)  # positive predictive value

    metrics = {
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "ppv": round(ppv, 4),
        "confusion_matrix": cm.tolist(),
    }

    if y_prob is not None:
        auc = roc_auc_score(y_true, y_prob)
        metrics["auc"] = round(auc, 4)

    logger.info("\n" + classification_report(y_true, y_pred, target_names=label_names))
    logger.info(f"Metrics: {metrics}")
    return metrics


# ─────────────────────────────────────────────────────────────
# RISK SCORING
# ─────────────────────────────────────────────────────────────

def compute_risk_level(probability: float, cfg: dict) -> str:
    """
    Convert a raw ASD probability into a clinical risk level.

    Returns: 'low' | 'medium' | 'high'
    """
    levels = cfg["evaluation"]["risk_levels"]
    if levels["low"][0] <= probability < levels["low"][1]:
        return "low"
    elif levels["medium"][0] <= probability < levels["medium"][1]:
        return "medium"
    else:
        return "high"


# ─────────────────────────────────────────────────────────────
# CHECKPOINT UTILITIES
# ─────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch: int, val_loss: float, path: str):
    """Save model checkpoint."""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
    }, path)
    logger.info(f"Checkpoint saved → {path}")


def load_checkpoint(model, optimizer, path: str, device: torch.device):
    """Load model checkpoint. Returns (model, optimizer, epoch, val_loss)."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    logger.info(f"Checkpoint loaded from {path} (epoch {checkpoint['epoch']})")
    return model, optimizer, checkpoint["epoch"], checkpoint["val_loss"]


# ─────────────────────────────────────────────────────────────
# NORMALIZATION
# ─────────────────────────────────────────────────────────────

def normalize_features(features: np.ndarray, method: str = "zscore") -> np.ndarray:
    """
    Normalize a feature array.
    method: 'zscore' | 'minmax'
    """
    if method == "zscore":
        mean = features.mean(axis=0)
        std  = features.std(axis=0) + 1e-8
        return (features - mean) / std
    elif method == "minmax":
        mn = features.min(axis=0)
        mx = features.max(axis=0)
        return (features - mn) / (mx - mn + 1e-8)
    else:
        raise ValueError(f"Unknown normalization method: {method}")