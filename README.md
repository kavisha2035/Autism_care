# Autism Care Platform — Phase 1: Data Pipeline & ML Models

## Project Overview
AI-enabled early autism screening platform using multimodal behavioral + neural signals.
Phase 1 covers: synthetic data generation, video/EEG feature extraction, and three ML models.

---

## Setup (Windows)

### 1. Clone / create the project
```
cd autism_care_platform
```

### 2. Create virtual environment
```
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```
pip install -r requirements.txt
```

> Note: For GPU support install the CUDA version of PyTorch from https://pytorch.org

### 4. Verify installation
```
python -c "import torch; print(torch.__version__)"
python -c "import mediapipe; print('MediaPipe OK')"
python -c "import mne; print('MNE OK')"
```

---

## Running Phase 1

### Option A — Full pipeline (recommended)
```
python scripts/run_pipeline.py
```
This will:
1. Generate 1000 synthetic training samples per modality (500 ASD + 500 non-ASD)
2. Train GazeModel (BiLSTM + Attention)
3. Train EEGModel (1D CNN + Transformer)
4. Train FusionModel (multimodal with cross-modal attention)
5. Print a test metrics summary
6. Generate a sample clinical risk report

### Option B — Train individual models
```
python -m src.training.train_all --model gaze
python -m src.training.train_all --model eeg
python -m src.training.train_all --model fusion
```

### Option C — Test individual components
```
python src/data_pipeline/synthetic_data_gen.py
python src/data_pipeline/eeg_processor.py
python src/models/gaze_model.py
python src/models/eeg_model.py
python src/models/fusion_model.py
```

---

## Project Structure
```
autism_care_platform/
├── config.yaml                         # All settings (one place to change anything)
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                            # Place real video (.mp4) and EEG (.edf) files here
│   ├── processed/
│   ├── synthetic/                      # Auto-generated training data
│   ├── features/                       # Extracted feature arrays
│   ├── models/                         # Saved model checkpoints (.pt)
│   ├── logs/
│   └── outputs/                        # Results, reports, metrics
├── src/
│   ├── data_pipeline/
│   │   ├── synthetic_data_gen.py       # Generates ASD/non-ASD training data
│   │   ├── video_processor.py          # OpenCV + MediaPipe gaze/gesture extraction
│   │   └── eeg_processor.py           # Bandpower, coherence, epoch features
│   ├── models/
│   │   ├── gaze_model.py              # BiLSTM + Attention
│   │   ├── eeg_model.py               # 1D CNN + Transformer
│   │   └── fusion_model.py            # Multimodal fusion with XAI weights
│   ├── training/
│   │   └── train_all.py               # Unified training script
│   └── utils/
│       └── helpers.py                 # Config, metrics, checkpointing
├── scripts/
│   └── run_pipeline.py                # End-to-end pipeline runner
└── notebooks/                         # Jupyter EDA notebooks (optional)
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Synthetic data first | Enables full development without clinical data |
| Modular encoders | Each modality can be trained independently |
| Missing modality handling | EEG/video may not always be available in field |
| Cross-modal attention | Provides per-modality contribution for clinician explanation |
| Class-weighted loss | Handles ASD prevalence imbalance (1 in 100 children) |
| Early stopping | Prevents overfitting on small clinical datasets |
| Risk levels (low/medium/high) | Clinically actionable output, not just a number |

---

## Expected Results (on synthetic data)

| Model | Accuracy | F1 | AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| GazeModel | ~0.85 | ~0.85 | ~0.92 | ~0.87 | ~0.83 |
| EEGModel | ~0.88 | ~0.88 | ~0.94 | ~0.89 | ~0.87 |
| FusionModel | ~0.91 | ~0.91 | ~0.96 | ~0.92 | ~0.90 |

> Results on real clinical data will vary. Synthetic performance is optimistic.

---

## Using Real Data

**Video files:** Place `.mp4` or `.avi` files in `data/raw/` and run:
```python
from src.data_pipeline.video_processor import process_video_directory
from src.utils.helpers import load_config
cfg = load_config("config.yaml")
process_video_directory("data/raw", cfg)
```

**EEG files:** Place `.edf` files in `data/raw/` and run:
```python
from src.data_pipeline.eeg_processor import process_eeg_directory
process_eeg_directory("data/raw", cfg)
```

---

## Next Phase
Phase 2 will add:
- Agentic AI orchestration (Screening, Clinical Support, Therapy, Monitor agents)
- FastAPI REST backend
- MongoDB patient database
- React frontend dashboards