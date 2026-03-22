"""
scripts/run_pipeline.py

Master pipeline script — runs the complete Phase 1 pipeline:
  1. Generate synthetic training data
  2. Train GazeModel
  3. Train EEGModel
  4. Train FusionModel
  5. Run evaluation and generate reports
  6. Demo: score a synthetic patient

Usage:
  python scripts/run_pipeline.py
  python scripts/run_pipeline.py --skip-train   (if models already trained)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.helpers import load_config, set_seed, get_device, ensure_dirs, compute_risk_level
from src.data_pipeline.synthetic_data_gen import generate_all_synthetic_data
from src.models.gaze_model import build_gaze_model
from src.models.eeg_model import build_eeg_model
from src.models.fusion_model import build_fusion_model, generate_risk_report
from src.training.train_all import train_model


def run_demo_inference(cfg: dict, device: torch.device):
    """
    Demonstrate end-to-end inference on a synthetic patient.
    Loads the best trained fusion model and generates a risk report.
    """
    logger.info("\n" + "="*50)
    logger.info("DEMO: Scoring a synthetic patient")
    logger.info("="*50)

    model_path = Path(cfg["paths"]["models"]) / "fusion_best.pt"
    if not model_path.exists():
        logger.warning("No trained fusion model found. Skipping demo.")
        return

    # Load model
    model = build_fusion_model(cfg).to(device)
    checkpoint = torch.load(str(model_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Create a synthetic patient (mild ASD indicators)
    rng = np.random.default_rng(99)
    gaze_feat      = torch.tensor(rng.normal(0.4, 0.1, (1, 30)), dtype=torch.float32).to(device)
    eeg_feat       = torch.tensor(rng.normal(0.6, 0.1, (1, 114)), dtype=torch.float32).to(device)
    caregiver_feat = torch.tensor(rng.normal(0.65, 0.1, (1, 50)), dtype=torch.float32).to(device)
    gaze_feat      = torch.clamp(gaze_feat, 0, 1)
    eeg_feat       = torch.clamp(eeg_feat, 0, 1)
    caregiver_feat = torch.clamp(caregiver_feat, 0, 1)

    # Generate report
    report = generate_risk_report(
        model, gaze_feat, eeg_feat, caregiver_feat,
        cfg=cfg, patient_id="DEMO-001"
    )

    print("\n" + "─"*50)
    print("  CLINICAL RISK REPORT")
    print("─"*50)
    for k, v in report.items():
        if k == "modality_weights":
            print(f"  {k}:")
            for mk, mv in v.items():
                print(f"    {mk}: {mv:.2%}")
        else:
            print(f"  {k}: {v}")
    print("─"*50)

    # Save report
    out_path = Path(cfg["paths"]["outputs"]) / "demo_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Demo report saved → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, go straight to demo inference")
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────────
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    ensure_dirs(cfg)
    device = get_device(cfg["training"]["device"])

    logger.info("="*50)
    logger.info("AUTISM CARE PLATFORM — PHASE 1 PIPELINE")
    logger.info("="*50)

    if not args.skip_train:
        # ── Step 1: Generate synthetic data ────────────────────
        logger.info("\nStep 1: Generating synthetic training data...")
        syn_dir = Path(cfg["paths"]["data_synthetic"])
        syn_dir.mkdir(parents=True, exist_ok=True)

        if all((syn_dir / f"{m}_X.npy").exists() for m in ["gaze", "eeg", "caregiver"]):
            logger.info("Existing synthetic data found — loading from disk.")
            datasets = {}
            for modality in ["gaze", "eeg", "caregiver"]:
                datasets[f"{modality}_X"] = np.load(syn_dir / f"{modality}_X.npy")
                datasets[f"{modality}_y"] = np.load(syn_dir / f"{modality}_y.npy")
        else:
            datasets = generate_all_synthetic_data(cfg)

        print(f"\nDataset overview:")
        for k, v in datasets.items():
            if isinstance(v, np.ndarray):
                n_asd = (v == 1).sum() if v.ndim == 1 else "N/A"
                print(f"  {k}: shape={v.shape}" + (f", ASD_count={n_asd}" if v.ndim == 1 else ""))

        # ── Step 2-4: Train all models ─────────────────────────
        all_metrics = {}
        for model_type in ["gaze", "eeg", "fusion"]:
            _, metrics = train_model(model_type, cfg, device, datasets)
            all_metrics[model_type] = metrics

        # ── Print final summary ────────────────────────────────
        print("\n" + "="*60)
        print("  PHASE 1 TRAINING COMPLETE")
        print("="*60)
        print(f"  {'Model':<10} {'Accuracy':>10} {'F1':>8} {'AUC':>8} {'Sensitivity':>13} {'Specificity':>13}")
        print("  " + "-"*56)
        for mt, m in all_metrics.items():
            print(
                f"  {mt.upper():<10} "
                f"{m['accuracy']:>10.4f} "
                f"{m['f1_score']:>8.4f} "
                f"{m.get('auc', 0):>8.4f} "
                f"{m['sensitivity']:>13.4f} "
                f"{m['specificity']:>13.4f}"
            )
        print("="*60)

    # ── Step 5: Demo inference ─────────────────────────────────
    run_demo_inference(cfg, device)
    logger.info("\nPhase 1 pipeline complete. Next: Phase 2 (Agents + API).")


if __name__ == "__main__":
    main()