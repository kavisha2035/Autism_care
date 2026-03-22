"""
models/fusion_model.py

Multimodal fusion model combining:
  - Gaze/gesture/pose features  (from GazeModel embedding)
  - EEG features                (from EEGModel embedding)
  - Caregiver questionnaire      (MLP embedding)

Fusion strategy: Learned weighted attention over modality embeddings
→ produces a final ASD risk confidence score with per-modality weights
for clinical explainability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from typing import Tuple, Dict


# ─────────────────────────────────────────────────────────────
# MODALITY ENCODERS
# ─────────────────────────────────────────────────────────────

class GazeEncoder(nn.Module):
    """Encodes gaze feature vector into a fixed embedding."""

    def __init__(self, input_dim: int = 30, embed_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class EEGEncoder(nn.Module):
    """Encodes EEG feature vector into a fixed embedding."""

    def __init__(self, input_dim: int = 114, embed_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class CaregiverEncoder(nn.Module):
    """Encodes caregiver questionnaire scores into a fixed embedding."""

    def __init__(self, input_dim: int = 50, embed_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


# ─────────────────────────────────────────────────────────────
# CROSS-MODAL ATTENTION
# ─────────────────────────────────────────────────────────────

class CrossModalAttention(nn.Module):
    """
    Learns attention weights over modalities.
    Produces a weighted sum of modality embeddings and
    exposes the weights for clinical explainability.
    """

    def __init__(self, embed_dims: list, dropout: float = 0.2):
        """
        embed_dims: list of embedding dimensions per modality
        """
        super().__init__()
        total_dim = sum(embed_dims)

        # One attention score per modality
        self.attention_net = nn.Sequential(
            nn.Linear(total_dim, total_dim // 2),
            nn.Tanh(),
            nn.Linear(total_dim // 2, len(embed_dims)),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, embeddings: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        embeddings: list of (batch, embed_dim_i) tensors
        Returns:
          fused:   (batch, total_embed_dim) weighted concatenation
          weights: (batch, n_modalities) attention weights
        """
        concat = torch.cat(embeddings, dim=-1)    # (batch, total_dim)
        scores  = self.attention_net(concat)       # (batch, n_modalities)
        weights = F.softmax(scores, dim=-1)        # (batch, n_modalities)

        # Weight each embedding
        weighted = []
        for i, emb in enumerate(embeddings):
            w = weights[:, i:i+1]                  # (batch, 1)
            weighted.append(emb * w)

        fused = torch.cat(weighted, dim=-1)        # (batch, total_dim)
        return self.dropout(fused), weights


# ─────────────────────────────────────────────────────────────
# FUSION MODEL
# ─────────────────────────────────────────────────────────────

class FusionModel(nn.Module):
    """
    Multimodal fusion model for ASD risk scoring.

    Clinical design principles:
      1. Handles missing modalities gracefully (zero-fill + masking)
      2. Exposes per-modality attention weights for clinician explanation
      3. Outputs a calibrated risk score with confidence level
      4. Modular — each encoder can be pretrained separately
    """

    def __init__(
        self,
        gaze_input_dim:      int = 30,
        eeg_input_dim:       int = 114,
        caregiver_input_dim: int = 50,
        gaze_embed_dim:      int = 64,
        eeg_embed_dim:       int = 64,
        caregiver_embed_dim: int = 32,
        fusion_hidden:       int = 128,
        dropout:             float = 0.3,
        num_classes:         int = 2,
    ):
        super().__init__()

        self.gaze_encoder      = GazeEncoder(gaze_input_dim, gaze_embed_dim, dropout)
        self.eeg_encoder       = EEGEncoder(eeg_input_dim, eeg_embed_dim, dropout)
        self.caregiver_encoder = CaregiverEncoder(caregiver_input_dim, caregiver_embed_dim, dropout)

        embed_dims = [gaze_embed_dim, eeg_embed_dim, caregiver_embed_dim]
        total_dim  = sum(embed_dims)

        self.cross_modal_attention = CrossModalAttention(embed_dims, dropout)

        self.classifier = nn.Sequential(
            nn.Linear(total_dim, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(fusion_hidden // 2, num_classes)
        )

        # Store last attention weights for explainability
        self.last_modality_weights = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        gaze_feat:      torch.Tensor,
        eeg_feat:       torch.Tensor,
        caregiver_feat: torch.Tensor,
        gaze_mask:      torch.Tensor = None,
        eeg_mask:       torch.Tensor = None,
        caregiver_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            gaze_feat:      (batch, 30)  gaze/gesture/pose features
            eeg_feat:       (batch, 114) EEG spectral features
            caregiver_feat: (batch, 50)  caregiver questionnaire
            *_mask:         (batch,) bool mask — True if modality is available

        Returns: (batch, num_classes) logits
        """
        batch_size = gaze_feat.size(0)
        device     = gaze_feat.device

        # Default masks: all available
        if gaze_mask is None:
            gaze_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        if eeg_mask is None:
            eeg_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        if caregiver_mask is None:
            caregiver_mask = torch.ones(batch_size, dtype=torch.bool, device=device)

        # Encode each modality; zero out missing ones
        g_emb = self.gaze_encoder(gaze_feat)           * gaze_mask.float().unsqueeze(1)
        e_emb = self.eeg_encoder(eeg_feat)             * eeg_mask.float().unsqueeze(1)
        c_emb = self.caregiver_encoder(caregiver_feat) * caregiver_mask.float().unsqueeze(1)

        # Cross-modal attention fusion
        fused, weights = self.cross_modal_attention([g_emb, e_emb, c_emb])

        # Store for explainability
        self.last_modality_weights = weights.detach().cpu()

        return self.classifier(fused)

    def predict_proba(
        self,
        gaze_feat: torch.Tensor,
        eeg_feat: torch.Tensor,
        caregiver_feat: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        return F.softmax(self.forward(gaze_feat, eeg_feat, caregiver_feat, **kwargs), dim=-1)

    def get_risk_score(self, *args, **kwargs) -> torch.Tensor:
        """Return ASD probability (class 1)."""
        return self.predict_proba(*args, **kwargs)[:, 1]

    def get_explanation(self) -> Dict:
        """
        Return per-modality attention weights from last forward pass.
        Use this for clinical explainability reports.
        """
        if self.last_modality_weights is None:
            return {}
        w = self.last_modality_weights.mean(dim=0)   # average over batch
        return {
            "gaze_weight":      round(float(w[0]), 4),
            "eeg_weight":       round(float(w[1]), 4),
            "caregiver_weight": round(float(w[2]), 4),
        }


# ─────────────────────────────────────────────────────────────
# RISK REPORT GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_risk_report(
    model: FusionModel,
    gaze_feat: torch.Tensor,
    eeg_feat: torch.Tensor,
    caregiver_feat: torch.Tensor,
    cfg: dict,
    patient_id: str = "unknown"
) -> Dict:
    """
    Run inference and generate a structured clinical risk report.
    """
    model.eval()
    with torch.no_grad():
        proba = model.predict_proba(gaze_feat, eeg_feat, caregiver_feat)
        risk_score = float(proba[0, 1])
        explanation = model.get_explanation()

    # Risk level
    levels = cfg["evaluation"]["risk_levels"]
    if risk_score < levels["low"][1]:
        risk_level = "LOW"
        recommendation = "Routine developmental monitoring. Re-screen at 18 months."
    elif risk_score < levels["medium"][1]:
        risk_level = "MEDIUM"
        recommendation = "Refer for specialist developmental assessment within 4–6 weeks."
    else:
        risk_level = "HIGH"
        recommendation = "Urgent referral to developmental pediatrician. Initiate early intervention pathway."

    # Confidence
    confidence = cfg["evaluation"]["confidence_threshold"]
    is_confident = risk_score > confidence or risk_score < (1 - confidence)

    report = {
        "patient_id":      patient_id,
        "risk_score":      round(risk_score, 4),
        "risk_level":      risk_level,
        "recommendation":  recommendation,
        "confidence":      "HIGH" if is_confident else "REVIEW RECOMMENDED",
        "modality_weights": explanation,
        "note": "This is a decision-support tool. Final diagnosis requires specialist evaluation."
    }
    return report


# ─────────────────────────────────────────────────────────────
# FACTORY
# ─────────────────────────────────────────────────────────────

def build_fusion_model(cfg: dict) -> FusionModel:
    """Build a FusionModel from config."""
    fcfg = cfg["fusion_model"]
    model = FusionModel(
        gaze_input_dim=cfg["gaze_model"]["input_dim"],
        eeg_input_dim=cfg["eeg_model"]["feature_dim"],
        caregiver_input_dim=cfg["caregiver"]["total_feature_dims"],
        gaze_embed_dim=fcfg["gaze_embed_dim"],
        eeg_embed_dim=fcfg["eeg_embed_dim"],
        caregiver_embed_dim=fcfg["caregiver_embed_dim"],
        fusion_hidden=fcfg["fusion_hidden"],
        dropout=fcfg["dropout"],
        num_classes=fcfg["num_classes"],
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"FusionModel built | params: {n_params:,}")
    return model


if __name__ == "__main__":
    import torch
    from src.utils.helpers import load_config

    cfg   = load_config("config.yaml")
    model = build_fusion_model(cfg)
    print(model)

    # Test forward pass
    gaze_feat      = torch.randn(4, 30)
    eeg_feat       = torch.randn(4, 114)
    caregiver_feat = torch.randn(4, 50)

    logits = model(gaze_feat, eeg_feat, caregiver_feat)
    proba  = model.predict_proba(gaze_feat, eeg_feat, caregiver_feat)
    expl   = model.get_explanation()

    print(f"\nInput shapes: gaze={gaze_feat.shape}, eeg={eeg_feat.shape}, caregiver={caregiver_feat.shape}")
    print(f"Output logits: {logits.shape}")
    print(f"ASD probabilities: {proba[:, 1]}")
    print(f"Modality weights (explanation): {expl}")

    # Test missing modality (EEG not available)
    eeg_mask = torch.zeros(4, dtype=torch.bool)
    logits_no_eeg = model(gaze_feat, eeg_feat, caregiver_feat, eeg_mask=eeg_mask)
    print(f"\nWith EEG missing: {logits_no_eeg.shape} — model still runs.")