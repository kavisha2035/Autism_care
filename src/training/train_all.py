"""
training/train_all.py

Unified training script for all three models:
  - GazeModel  (gaze/gesture/pose features)
  - EEGModel   (EEG spectral features)
  - FusionModel (all modalities combined)

Run:
  python -m src.training.train_all --model gaze
  python -m src.training.train_all --model eeg
  python -m src.training.train_all --model fusion
  python -m src.training.train_all --model all
"""

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from loguru import logger
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight

from src.utils.helpers import (
    load_config, set_seed, get_device, ensure_dirs,
    compute_metrics, save_checkpoint
)
from src.data_pipeline.synthetic_data_gen import generate_all_synthetic_data
from src.models.gaze_model import build_gaze_model
from src.models.eeg_model import build_eeg_model
from src.models.fusion_model import build_fusion_model


# ─────────────────────────────────────────────────────────────
# DATASETS
# ─────────────────────────────────────────────────────────────

class FeatureDataset(Dataset):
    """Simple feature-label dataset for single-modality models."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class GazeSequenceDataset(Dataset):
    """
    Wraps flat gaze features into sequences for the BiLSTM.
    Treats the 30-dim feature as a single time step and
    replicates it across sequence_len with small noise
    to simulate temporal variation.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = 30):
        self.X       = torch.tensor(X, dtype=torch.float32)
        self.y       = torch.tensor(y, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        feat = self.X[idx]  # (30,)
        # Repeat + perturb to simulate temporal sequence
        seq  = feat.unsqueeze(0).repeat(self.seq_len, 1)          # (seq_len, 30)
        noise = torch.randn_like(seq) * 0.02
        return (seq + noise), self.y[idx]


class FusionDataset(Dataset):
    """Multi-modal dataset for the fusion model."""

    def __init__(
        self,
        gaze_X: np.ndarray,
        eeg_X: np.ndarray,
        caregiver_X: np.ndarray,
        y: np.ndarray
    ):
        self.gaze_X      = torch.tensor(gaze_X, dtype=torch.float32)
        self.eeg_X       = torch.tensor(eeg_X, dtype=torch.float32)
        self.caregiver_X = torch.tensor(caregiver_X, dtype=torch.float32)
        self.y           = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            self.gaze_X[idx],
            self.eeg_X[idx],
            self.caregiver_X[idx],
            self.y[idx]
        )


# ─────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────

class EarlyStopping:
    """Stop training if validation loss doesn't improve."""

    def __init__(self, patience: int = 10, delta: float = 1e-4):
        self.patience  = patience
        self.delta     = delta
        self.counter   = 0
        self.best_loss = float("inf")
        self.stop      = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    model_type: str
) -> Tuple[float, float]:
    """Run one training epoch. Returns (loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        optimizer.zero_grad()

        if model_type == "fusion":
            gaze, eeg, caregiver, labels = [b.to(device) for b in batch]
            logits = model(gaze, eeg, caregiver)
        else:
            X, labels = batch[0].to(device), batch[1].to(device)
            logits = model(X)

        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(dim=1) == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    model_type: str
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model. Returns (loss, acc, y_true, y_pred, y_prob)."""
    model.eval()
    total_loss = 0.0
    all_true, all_pred, all_prob = [], [], []

    for batch in loader:
        if model_type == "fusion":
            gaze, eeg, caregiver, labels = [b.to(device) for b in batch]
            logits = model(gaze, eeg, caregiver)
        else:
            X, labels = batch[0].to(device), batch[1].to(device)
            logits = model(X)

        loss   = criterion(logits, labels)
        proba  = torch.softmax(logits, dim=1)

        total_loss += loss.item() * labels.size(0)
        all_true.append(labels.cpu().numpy())
        all_pred.append(logits.argmax(dim=1).cpu().numpy())
        all_prob.append(proba[:, 1].cpu().numpy())

    n = sum(len(t) for t in all_true)
    return (
        total_loss / n,
        np.concatenate(all_true),
        np.concatenate(all_pred),
        np.concatenate(all_prob),
    )


# ─────────────────────────────────────────────────────────────
# MAIN TRAINER
# ─────────────────────────────────────────────────────────────

def train_model(model_type: str, cfg: dict, device: torch.device, datasets: dict):
    """
    Full training pipeline for a given model type.
    model_type: 'gaze' | 'eeg' | 'fusion'
    """
    tcfg    = cfg["training"]
    out_dir = Path(cfg["paths"]["models"])
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*50}")
    logger.info(f"Training {model_type.upper()} model")
    logger.info(f"{'='*50}")

    # ── Build dataset ─────────────────────────────────────────
    if model_type == "gaze":
        X, y = datasets["gaze_X"], datasets["gaze_y"]
        seq_len = cfg["gaze_model"]["sequence_len"]
        full_ds = GazeSequenceDataset(X, y, seq_len)
    elif model_type == "eeg":
        X, y   = datasets["eeg_X"], datasets["eeg_y"]
        full_ds = FeatureDataset(X, y)
    else:  # fusion
        full_ds = FusionDataset(
            datasets["gaze_X"],
            datasets["eeg_X"],
            datasets["caregiver_X"],
            datasets["gaze_y"]   # labels are the same across modalities
        )
        y = datasets["gaze_y"]

    # ── Train / val / test split ──────────────────────────────
    n       = len(full_ds)
    n_test  = int(n * tcfg["test_split"])
    n_val   = int(n * tcfg["val_split"])
    n_train = n - n_val - n_test

    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg["project"]["seed"])
    )

    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True,
                              num_workers=tcfg["num_workers"])
    val_loader   = DataLoader(val_ds,   batch_size=tcfg["batch_size"], shuffle=False,
                              num_workers=tcfg["num_workers"])
    test_loader  = DataLoader(test_ds,  batch_size=tcfg["batch_size"], shuffle=False,
                              num_workers=tcfg["num_workers"])

    logger.info(f"Dataset splits — train: {n_train}, val: {n_val}, test: {n_test}")

    # ── Build model ────────────────────────────────────────────
    if model_type == "gaze":
        model = build_gaze_model(cfg)
    elif model_type == "eeg":
        model = build_eeg_model(cfg)
    else:
        model = build_fusion_model(cfg)

    model = model.to(device)

    # ── Class-weighted loss (handles class imbalance) ─────────
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y),
        y=y
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    # ── Optimizer + scheduler ─────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tcfg["epochs"], eta_min=1e-6
    )
    early_stopping = EarlyStopping(patience=tcfg["patience"])

    # ── Training loop ──────────────────────────────────────────
    best_val_loss = float("inf")
    history       = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": []}

    for epoch in range(1, tcfg["epochs"] + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, model_type
        )
        val_loss, y_true, y_pred, y_prob = eval_epoch(
            model, val_loader, criterion, device, model_type
        )

        val_acc = (y_pred == y_true).mean()
        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        scheduler.step()

        if epoch % tcfg["log_interval"] == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:3d}/{tcfg['epochs']} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f} | "
                f"val_auc={val_auc:.4f}"
            )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch, val_loss,
                str(out_dir / f"{model_type}_best.pt")
            )

        if early_stopping(val_loss):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    # ── Test evaluation ────────────────────────────────────────
    logger.info(f"\nFinal evaluation on test set ({model_type}):")
    _, y_true_test, y_pred_test, y_prob_test = eval_epoch(
        model, test_loader, criterion, device, model_type
    )
    metrics = compute_metrics(y_true_test, y_pred_test, y_prob_test)

    # Save metrics and history
    results = {"model": model_type, "metrics": metrics, "history": history}
    results_path = Path(cfg["paths"]["outputs"]) / f"{model_type}_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved → {results_path}")
    return model, metrics


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train autism care platform models")
    parser.add_argument("--model", choices=["gaze", "eeg", "fusion", "all"],
                        default="all", help="Which model to train")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    ensure_dirs(cfg)
    device = get_device(cfg["training"]["device"])

    # Generate or load synthetic data
    logger.info("Loading/generating synthetic training data...")
    syn_dir = Path(cfg["paths"]["data_synthetic"])

    if all((syn_dir / f"{m}_X.npy").exists() for m in ["gaze", "eeg", "caregiver"]):
        logger.info("Found existing synthetic data — loading from disk.")
        datasets = {}
        for modality in ["gaze", "eeg", "caregiver"]:
            datasets[f"{modality}_X"] = np.load(syn_dir / f"{modality}_X.npy")
            datasets[f"{modality}_y"] = np.load(syn_dir / f"{modality}_y.npy")
    else:
        datasets = generate_all_synthetic_data(cfg)

    # Train
    models_to_train = ["gaze", "eeg", "fusion"] if args.model == "all" else [args.model]
    all_metrics = {}

    for model_type in models_to_train:
        _, metrics = train_model(model_type, cfg, device, datasets)
        all_metrics[model_type] = metrics

    # Summary
    logger.info("\n" + "="*50)
    logger.info("TRAINING COMPLETE — SUMMARY")
    logger.info("="*50)
    for model_type, m in all_metrics.items():
        logger.info(
            f"{model_type.upper():10s} | "
            f"acc={m['accuracy']:.4f} | "
            f"f1={m['f1_score']:.4f} | "
            f"auc={m.get('auc', 0):.4f} | "
            f"sensitivity={m['sensitivity']:.4f} | "
            f"specificity={m['specificity']:.4f}"
        )


if __name__ == "__main__":
    main()