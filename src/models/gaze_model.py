"""
models/gaze_model.py

LSTM-based model for classifying ASD risk from temporal sequences
of gaze + gesture + pose features extracted from video.

Architecture:
  Input: (batch, seq_len, 30) temporal feature sequences
  → BiLSTM (2 layers)
  → Attention pooling
  → MLP classifier
  → Output: (batch, 2) class logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


class TemporalAttention(nn.Module):
    """
    Soft attention over time steps.
    Learns which frames are most informative for classification.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        """
        lstm_out: (batch, seq_len, hidden_dim)
        Returns: (batch, hidden_dim) weighted context vector
        """
        scores  = self.attention(lstm_out)          # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)          # (batch, seq_len, 1)
        context = (weights * lstm_out).sum(dim=1)   # (batch, hidden_dim)
        return context


class GazeModel(nn.Module):
    """
    Temporal classifier for gaze/gesture/pose sequences.

    Args:
        input_dim:   Number of features per frame (default: 30)
        hidden_dim:  LSTM hidden size (default: 128)
        num_layers:  LSTM depth (default: 2)
        dropout:     Dropout probability (default: 0.3)
        num_classes: Number of output classes (default: 2)
    """

    def __init__(
        self,
        input_dim:   int = 30,
        hidden_dim:  int = 128,
        num_layers:  int = 2,
        dropout:     float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()

        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input projection + normalization
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Attention over time
        self.attention = TemporalAttention(hidden_dim * 2)  # *2 for BiLSTM

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, num_classes)
        )

        # Explainability: store attention weights
        self.last_attention_weights = None

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
            elif "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_dim)
        Returns: (batch, num_classes) logits
        """
        # Normalize + project input
        x = self.input_norm(x)
        x = self.input_proj(x)      # (batch, seq_len, hidden_dim)

        # BiLSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim*2)

        # Attention pooling
        context = self.attention(lstm_out)  # (batch, hidden_dim*2)

        # Classify
        logits = self.classifier(context)   # (batch, num_classes)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities instead of logits."""
        return F.softmax(self.forward(x), dim=-1)

    def get_risk_score(self, x: torch.Tensor) -> torch.Tensor:
        """Return ASD class probability (index 1)."""
        return self.predict_proba(x)[:, 1]


def build_gaze_model(cfg: dict) -> GazeModel:
    """Build a GazeModel from config."""
    gcfg = cfg["gaze_model"]
    model = GazeModel(
        input_dim=gcfg["input_dim"],
        hidden_dim=gcfg["hidden_dim"],
        num_layers=gcfg["num_layers"],
        dropout=gcfg["dropout"],
        num_classes=gcfg["num_classes"],
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"GazeModel built | params: {n_params:,}")
    return model


if __name__ == "__main__":
    import torch
    from src.utils.helpers import load_config

    cfg   = load_config("config.yaml")
    model = build_gaze_model(cfg)
    print(model)

    # Test forward pass
    batch  = torch.randn(4, cfg["gaze_model"]["sequence_len"], cfg["gaze_model"]["input_dim"])
    logits = model(batch)
    proba  = model.predict_proba(batch)
    print(f"\nInput:  {batch.shape}")
    print(f"Logits: {logits.shape}")
    print(f"Proba:  {proba}")