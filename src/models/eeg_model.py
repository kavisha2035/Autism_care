"""
models/eeg_model.py

EEG classification model.

Two modes:
  1. Feature-vector mode: input is (batch, 114) preprocessed EEG features
     → MLP classifier (fast, works with synthetic data)

  2. Raw-signal mode: input is (batch, n_channels, time_steps)
     → 1D CNN encoder → Transformer → MLP classifier
     (used when raw EEG segments are available)

The model auto-selects mode based on input shape.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from loguru import logger


# ─────────────────────────────────────────────────────────────
# 1D CNN ENCODER (for raw EEG signals)
# ─────────────────────────────────────────────────────────────

class EEGCNNEncoder(nn.Module):
    """
    1D convolutional encoder for raw EEG channels.
    Captures local temporal patterns at multiple scales.
    """

    def __init__(
        self,
        in_channels: int = 19,
        filters: list = None,
        dropout: float = 0.3
    ):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128]

        layers = []
        ch = in_channels
        for f in filters:
            layers += [
                nn.Conv1d(ch, f, kernel_size=5, padding=2),
                nn.BatchNorm1d(f),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Dropout(dropout)
            ]
            ch = f

        self.encoder  = nn.Sequential(*layers)
        self.out_channels = filters[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, n_channels, time_steps)
        Returns: (batch, out_channels, reduced_time)
        """
        return self.encoder(x)


# ─────────────────────────────────────────────────────────────
# POSITIONAL ENCODING
# ─────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────
# EEG MODEL
# ─────────────────────────────────────────────────────────────

class EEGModel(nn.Module):
    """
    EEG-based ASD classification model.

    Supports two input modes:
      - Feature vector: (batch, feature_dim) → MLP
      - Raw signal:     (batch, n_channels, time_steps) → CNN + Transformer + MLP
    """

    def __init__(
        self,
        feature_dim:          int = 114,
        in_channels:          int = 19,
        cnn_filters:          list = None,
        transformer_heads:    int = 4,
        transformer_layers:   int = 2,
        hidden_dim:           int = 256,
        dropout:              float = 0.3,
        num_classes:          int = 2,
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.hidden_dim  = hidden_dim

        # ── Feature-vector branch (MLP) ──────────────────────
        self.feature_branch = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Raw-signal branch (CNN + Transformer) ────────────
        if cnn_filters is None:
            cnn_filters = [32, 64, 128]

        self.cnn_encoder = EEGCNNEncoder(in_channels, cnn_filters, dropout)
        cnn_out_ch       = cnn_filters[-1]

        # Project CNN output to transformer d_model
        self.cnn_proj = nn.Linear(cnn_out_ch, hidden_dim)
        self.pos_enc  = PositionalEncoding(hidden_dim, max_len=512, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=transformer_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True   # pre-LN for stable training
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)

        # ── Shared classifier head ────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def _is_feature_input(self, x: torch.Tensor) -> bool:
        """Determine mode from input shape."""
        return x.dim() == 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, feature_dim) for feature mode
           (batch, n_channels, time_steps) for raw mode
        Returns: (batch, num_classes) logits
        """
        if self._is_feature_input(x):
            # Feature-vector mode
            h = self.feature_branch(x)   # (batch, hidden_dim)
        else:
            # Raw-signal mode
            cnn_out = self.cnn_encoder(x)               # (batch, cnn_ch, T')
            cnn_out = cnn_out.permute(0, 2, 1)          # (batch, T', cnn_ch)
            h_proj  = self.cnn_proj(cnn_out)             # (batch, T', hidden_dim)
            h_pos   = self.pos_enc(h_proj)               # (batch, T', hidden_dim)
            h_tf    = self.transformer(h_pos)            # (batch, T', hidden_dim)
            # Global average pool over time
            h = self.pool(h_tf.permute(0, 2, 1)).squeeze(-1)  # (batch, hidden_dim)

        return self.classifier(h)   # (batch, num_classes)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x), dim=-1)

    def get_risk_score(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict_proba(x)[:, 1]

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Extract latent embeddings (before classifier) for interpretability."""
        if self._is_feature_input(x):
            return self.feature_branch(x)
        else:
            cnn_out = self.cnn_encoder(x).permute(0, 2, 1)
            h_proj  = self.cnn_proj(cnn_out)
            h_pos   = self.pos_enc(h_proj)
            h_tf    = self.transformer(h_pos)
            return self.pool(h_tf.permute(0, 2, 1)).squeeze(-1)


def build_eeg_model(cfg: dict) -> EEGModel:
    """Build an EEGModel from config."""
    ecfg = cfg["eeg_model"]
    model = EEGModel(
        feature_dim=ecfg["feature_dim"],
        in_channels=ecfg["input_channels"],
        cnn_filters=ecfg["cnn_filters"],
        transformer_heads=ecfg["transformer_heads"],
        transformer_layers=ecfg["transformer_layers"],
        hidden_dim=ecfg["hidden_dim"],
        dropout=ecfg["dropout"],
        num_classes=ecfg["num_classes"],
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"EEGModel built | params: {n_params:,}")
    return model


if __name__ == "__main__":
    import torch
    from src.utils.helpers import load_config

    cfg   = load_config("config.yaml")
    model = build_eeg_model(cfg)

    # Feature-vector mode test
    x_feat = torch.randn(4, 114)
    logits  = model(x_feat)
    print(f"Feature mode — input: {x_feat.shape}, output: {logits.shape}")

    # Raw signal mode test
    x_raw  = torch.randn(4, 19, 512)
    logits2 = model(x_raw)
    print(f"Raw mode     — input: {x_raw.shape}, output: {logits2.shape}")