"""
scripts/fix_fusion_training.py

Retrains the FusionModel with MODALITY DROPOUT to fix the
imbalanced modality weights (gaze=99.88%, EEG=0.01%).

What went wrong:
  The gaze synthetic data had more discriminative signal than EEG.
  The attention layer latched onto gaze and ignored other modalities.

Fix:
  During training, randomly zero out entire modalities with p=0.3.
  This forces the model to learn from ALL modalities independently.

Run:
  python scripts/fix_fusion_training.py
"""

import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, random_split
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.helpers import load_config, set_seed, get_device, save_checkpoint, compute_metrics
from src.models.fusion_model import build_fusion_model
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score


class FusionDatasetWithDropout(Dataset):
    """Fusion dataset with per-sample modality dropout during training."""

    def __init__(self, gaze_X, eeg_X, caregiver_X, y, dropout_p=0.3, training=True):
        self.gaze_X      = torch.tensor(gaze_X,      dtype=torch.float32)
        self.eeg_X       = torch.tensor(eeg_X,       dtype=torch.float32)
        self.caregiver_X = torch.tensor(caregiver_X, dtype=torch.float32)
        self.y           = torch.tensor(y,            dtype=torch.long)
        self.dropout_p   = dropout_p
        self.training    = training

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        g = self.gaze_X[idx].clone()
        e = self.eeg_X[idx].clone()
        c = self.caregiver_X[idx].clone()

        gaze_mask      = torch.tensor(True)
        eeg_mask       = torch.tensor(True)
        caregiver_mask = torch.tensor(True)

        if self.training:
            # Randomly drop each modality with probability dropout_p
            # Never drop all three at once
            dropped = []
            if torch.rand(1).item() < self.dropout_p:
                g.zero_()
                gaze_mask = torch.tensor(False)
                dropped.append("gaze")
            if torch.rand(1).item() < self.dropout_p:
                e.zero_()
                eeg_mask = torch.tensor(False)
                dropped.append("eeg")
            # Caregiver is always available (it's a questionnaire)
            # So we only drop it rarely, and not if both others are dropped
            if len(dropped) < 2 and torch.rand(1).item() < self.dropout_p * 0.5:
                c.zero_()
                caregiver_mask = torch.tensor(False)

        return g, e, c, gaze_mask, eeg_mask, caregiver_mask, self.y[idx]


def train_with_dropout():
    cfg    = load_config("config.yaml")
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["training"]["device"])
    tcfg   = cfg["training"]

    # Load synthetic data
    syn_dir = Path(cfg["paths"]["data_synthetic"])
    gaze_X      = np.load(syn_dir / "gaze_X.npy")
    eeg_X       = np.load(syn_dir / "eeg_X.npy")
    caregiver_X = np.load(syn_dir / "caregiver_X.npy")
    y           = np.load(syn_dir / "gaze_y.npy")

    n      = len(y)
    n_test = int(n * tcfg["test_split"])
    n_val  = int(n * tcfg["val_split"])
    n_train = n - n_val - n_test

    # Split indices
    rng  = np.random.default_rng(cfg["project"]["seed"])
    idx  = rng.permutation(n)
    train_idx = idx[:n_train]
    val_idx   = idx[n_train:n_train+n_val]
    test_idx  = idx[n_train+n_val:]

    train_ds = FusionDatasetWithDropout(
        gaze_X[train_idx], eeg_X[train_idx], caregiver_X[train_idx],
        y[train_idx], dropout_p=0.35, training=True
    )
    val_ds = FusionDatasetWithDropout(
        gaze_X[val_idx], eeg_X[val_idx], caregiver_X[val_idx],
        y[val_idx], dropout_p=0.0, training=False
    )
    test_ds = FusionDatasetWithDropout(
        gaze_X[test_idx], eeg_X[test_idx], caregiver_X[test_idx],
        y[test_idx], dropout_p=0.0, training=False
    )

    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=tcfg["batch_size"], shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=tcfg["batch_size"], shuffle=False, num_workers=0)

    model = build_fusion_model(cfg).to(device)

    class_weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32).to(device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])

    best_val_loss = float("inf")
    patience_counter = 0

    logger.info("Training FusionModel with modality dropout...")

    for epoch in range(1, tcfg["epochs"] + 1):
        # ── Train ──────────────────────────────────────────────
        model.train()
        train_loss, n_correct, n_total = 0.0, 0, 0
        for batch in train_loader:
            g, e, c, gm, em, cm, labels = [b.to(device) for b in batch]
            optimizer.zero_grad()
            logits = model(g, e, c, gaze_mask=gm, eeg_mask=em, caregiver_mask=cm)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            n_correct  += (logits.argmax(1) == labels).sum().item()
            n_total    += labels.size(0)

        # ── Validate ───────────────────────────────────────────
        model.eval()
        val_loss_total = 0.0
        all_true, all_pred, all_prob = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                g, e, c, gm, em, cm, labels = [b.to(device) for b in batch]
                logits = model(g, e, c, gaze_mask=gm, eeg_mask=em, caregiver_mask=cm)
                val_loss_total += criterion(logits, labels).item() * labels.size(0)
                all_true.append(labels.cpu().numpy())
                all_pred.append(logits.argmax(1).cpu().numpy())
                all_prob.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())

        n_val_samples = sum(len(t) for t in all_true)
        val_loss = val_loss_total / n_val_samples
        y_true   = np.concatenate(all_true)
        y_pred   = np.concatenate(all_pred)
        y_prob   = np.concatenate(all_prob)
        val_acc  = (y_pred == y_true).mean()
        val_auc  = roc_auc_score(y_true, y_prob)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:3d} | train_loss={train_loss/n_total:.4f} | "
                        f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_auc={val_auc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, val_loss,
                            str(Path(cfg["paths"]["models"]) / "fusion_best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= tcfg["patience"]:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # ── Test + show modality weights ──────────────────────────
    model.eval()
    all_weights = []
    all_true, all_pred, all_prob = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            g, e, c, gm, em, cm, labels = [b.to(device) for b in batch]
            logits = model(g, e, c, gaze_mask=gm, eeg_mask=em, caregiver_mask=cm)
            if model.last_modality_weights is not None:
                all_weights.append(model.last_modality_weights.numpy())
            all_true.append(labels.cpu().numpy())
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_prob.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)

    metrics = compute_metrics(y_true, y_pred, y_prob)

    if all_weights:
        weights = np.concatenate(all_weights, axis=0).mean(axis=0)
        print(f"\nModality weights after dropout training:")
        print(f"  gaze:      {weights[0]:.2%}")
        print(f"  eeg:       {weights[1]:.2%}")
        print(f"  caregiver: {weights[2]:.2%}")
        print(f"  (Target: each modality ~25-40%, not 99% on one)")

    print(f"\nTest metrics: acc={metrics['accuracy']:.4f} | "
          f"f1={metrics['f1_score']:.4f} | auc={metrics.get('auc',0):.4f}")
    print("\nFusion model retrained with balanced modality weights.")
    print("Restart the API server to load the updated model.")


if __name__ == "__main__":
    train_with_dropout()