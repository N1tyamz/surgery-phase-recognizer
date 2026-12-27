# Surgery Phase Recognizer (EndoNet / Cholec80)

A modular, production-ready PyTorch implementation for **Surgical Phase Recognition** and **Tool Presence Detection** on laparoscopic cholecystectomy videos, based on the **EndoNet** architecture:

> Twinanda, A. P., Shehata, S., Mutter, D., Marescaux, J., De Mathelin, M., & Padoy, N. (2016). *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*. IEEE Transactions on Medical Imaging / [arXiv:1602.03012](https://arxiv.org/abs/1602.03012).

## Key Features

- **Multi-task Learning on Cholec80 (1 fps):**
  - **7 Surgical Phases:** `Preparation`, `CalotTriangleDissection`, `ClippingCutting`, `GallbladderDissection`, `GallbladderPackaging`, `CleaningCoagulation`, `GallbladderRetraction`
  - **7 Binary Tool Labels:** `Grasper`, `Bipolar`, `Hook`, `Scissors`, `Clipper`, `Irrigator`, `SpecimenBag`
  - **Official Split:** Videos `01–40` train (with optional deterministic video-level validation split so frames never leak), Videos `41–80` test.
- **EndoNet Architecture + Modern Backbone:**
  - Pretrained **AlexNet** (original EndoNet, 4096-dim shared features) or **ResNet50** (2048-dim shared features)
  - Shared feature vector `f` feeds a **Tool Head** (`BCEWithLogitsLoss`)
  - Concatenates `[f, sigmoid(tool_logits)]` (configurable to raw logits) into the **Phase Head** (`CrossEntropyLoss`)
- **Stage 2 Temporal Smoothing (Optional):**
  - **BiLSTM / LSTM** (`TemporalBiLSTM` & `EndoNetWithTemporal`) trained on cached per-video feature sequences with masked sequence loss
  - **HMM / Viterbi** (`PhaseHMM`) pure-NumPy log-space post-processing with Laplace smoothing and optional forward-phase transition penalty
- **Production Pipeline:**
  - 1 fps frame extraction supporting **OpenCV** and **FFmpeg** (`--skip_existing`, optional resizing)
  - Exact frame-index alignment between 1 fps tool annotations and 25 fps phase annotations
  - Joint-loss training with AMP (CUDA), AdamW/SGD, Cosine/Step LR, gradient clipping, optional class/pos weighting, checkpointing (`best` + `last`), `--resume`, CSV logs, and loss/metric curves
  - Comprehensive evaluation: **Accuracy**, **Macro Precision/Recall/F1**, **Macro Jaccard (IoU)**, **Tool mAP**, per-phase & per-tool tables, **confusion matrix**, and **phase timeline ribbon** (Raw vs. HMM vs. BiLSTM)
  - Batched single-video inference outputting a **CSV timeline**, optional **timeline ribbon PNG**, and optional **annotated MP4 video**
- **Cross-Platform:** Runs cleanly on **Google Colab (GPU)** and locally on **CUDA**, **Apple Silicon (MPS)**, or **CPU**.

## Project Structure

```text
surgery_phase_recognizer/
├── README.md                          # Setup, dataset, and usage guide
├── PROMPT.md                          # Original project specification
├── requirements.txt                   # Core Python dependencies
├── configs/
│   └── config.yaml                    # Hyperparameters, splits, phase/tool names
├── notebooks/
│   └── colab_quickstart.ipynb         # Turnkey Google Colab GPU notebook
├── src/
│   ├── __init__.py
│   ├── utils.py                       # Device, seeding, splitting, checkpointing, AMP helpers
│   ├── extract_frames.py              # 1 fps frame extractor (OpenCV / FFmpeg)
│   ├── dataset.py                     # Cholec80Dataset & Stage 2 sequence dataset
│   ├── model.py                       # EndoNet, TemporalBiLSTM, EndoNetWithTemporal
│   ├── temporal.py                    # Pure-NumPy log-space Viterbi PhaseHMM
│   ├── train.py                       # Stage 1 multi-task EndoNet training loop
│   ├── train_temporal.py              # Stage 2 feature caching & BiLSTM trainer
│   ├── evaluate.py                    # Metrics, confusion matrix, timeline ribbon
│   └── inference.py                   # Single-video inference (CSV, PNG, annotated MP4)
└── tests/
    └── smoke_test.py                  # Synthetic Cholec80 end-to-end verification suite
```

## 1. Obtaining the Cholec80 Dataset

Cholec80 is hosted by the **CAMMA research group (University of Strasbourg)** and requires academic registration:

1. Request access at `http://camma.u-strasbg.fr/datasets` (select **Cholec80**).
2. Extract into `data/cholec80/`:
   ```text
   data/cholec80/
   ├── videos/video01.mp4 ... video80.mp4
   ├── phase_annotations/video01-phase.txt ... video80-phase.txt
   └── tool_annotations/video01-tool.txt ... video80-tool.txt
   ```

## 2. Installation

```bash
pip install -r requirements.txt
```

> **Note:** For macOS Apple Silicon (MPS), install a recent PyTorch wheel with Metal support (`pip install torch torchvision`). On Google Colab, PyTorch and CUDA are preinstalled.

## 3. Usage

### Step 1: Extract 1 fps frames
```bash
# OpenCV backend (works everywhere)
python src/extract_frames.py \
  --video_dir data/cholec80/videos \
  --out_dir data/cholec80/frames \
  --fps 1 \
  --skip_existing

# FFmpeg backend (faster for all 80 videos on Linux/Colab)
python src/extract_frames.py \
  --video_dir data/cholec80/videos \
  --out_dir data/cholec80/frames \
  --fps 1 \
  --backend ffmpeg \
  --resize_short_side 256 \
  --skip_existing
```

### Step 2: Train EndoNet (Stage 1)
By default, `configs/config.yaml` holds out 20% of training videos (`01–40`) at the **video level** for validation (no frame leakage), keeping videos `41–80` strictly for final testing. To train on all 40 videos once hyperparameters are fixed, pass `--val_split_ratio 0.0`.

```bash
# ResNet50 backbone (modern upgrade) + fit HMM from training annotations
python src/train.py --config configs/config.yaml --backbone resnet50 --fit_hmm

# Original EndoNet AlexNet backbone
python src/train.py --config configs/config.yaml --backbone alexnet --fit_hmm

# Resume training after interruption (e.g. Colab disconnect)
python src/train.py --config configs/config.yaml --resume checkpoints/last_endonet.pt
```

### Step 3 (Optional): Train BiLSTM Temporal Smoothing (Stage 2)
Caches per-video `[visual_features, tool_logits]` from the Stage 1 model and trains a bidirectional LSTM over full video sequences:

```bash
python src/train_temporal.py \
  --config configs/config.yaml \
  --checkpoint checkpoints/best_endonet.pt \
  --epochs 25 \
  --batch_size 4 \
  --fit_hmm
```

### Step 4: Evaluate on Test Split (Videos 41–80)
Reports **Raw EndoNet**, **EndoNet + HMM**, and **EndoNet + BiLSTM** side-by-side and saves `eval_metrics.json`, `test_predictions.csv`, `confusion_matrix.png`, and `timeline_videoXX.png` into `outputs/`.

```bash
python src/evaluate.py \
  --config configs/config.yaml \
  --checkpoint checkpoints/best_endonet.pt \
  --hmm_path checkpoints/phase_hmm.npz \
  --temporal_checkpoint checkpoints/best_bilstm.pt
```

### Step 5: Single-Video Inference
```bash
python src/inference.py \
  --video path/to/video.mp4 \
  --checkpoint checkpoints/best_endonet.pt \
  --hmm_path checkpoints/phase_hmm.npz \
  --temporal_checkpoint checkpoints/best_bilstm.pt \
  --out_csv outputs/predictions.csv \
  --out_plot outputs/phase_ribbon.png \
  --out_video outputs/annotated.mp4
```

## 4. Liquid Glass Web App Studio

A full-stack interactive web studio lives in [`webapp/`](webapp/) combining a **React + TypeScript + Vite** frontend (Vanilla CSS Liquid Glass design system) with a **FastAPI** backend wrapping all `src/*.py` scripts.

Built with inspiration and libraries from:
- [`motiondivision/motion`](https://github.com/motiondivision/motion) — spring-physics transitions & `layoutId` navigation capsules
- [`airbnb/lottie-web`](https://github.com/airbnb/lottie-web) — vector pulse & radar-scan animations
- [`flohoeller/affectui`](https://github.com/flohoeller/affectui) — calm AI execution cards, thinking pills, progress trackers & segmented controls
- [`remotion-dev/skills`](https://github.com/remotion-dev/skills) — frame-accurate timeline playback studio, synced lower-third HUD & multi-track phase ribbons

### Run Full-Stack (Frontend + FastAPI Backend)

```bash
# 1. Build the React frontend
cd webapp && npm install && npm run build && cd ..

# 2. Install backend API deps and start the server
pip install -r webapp/requirements-web.txt
python webapp/server.py
```

Open `http://localhost:8000` in your browser. When Cholec80 data or checkpoints are not yet present, the studio runs cleanly in **Interactive Demo Mode** (clearly badged) so every chart, confusion matrix, architecture diagram, and video timeline control can be explored immediately.

## 5. Google Colab Usage

Open [notebooks/colab_quickstart.ipynb](notebooks/colab_quickstart.ipynb) in Google Colab with a **GPU runtime** (`Runtime → Change runtime type → T4 GPU`). The notebook walks through mounting Google Drive, linking `cholec80`, extracting 1 fps frames with FFmpeg, training Stage 1/2 models with CUDA AMP, evaluating, inspecting plots inline, and running single-video inference.

## 6. Verification

Run the included end-to-end smoke test on synthetic Cholec80 data (no real dataset or GPU required):

```bash
python tests/smoke_test.py
```
