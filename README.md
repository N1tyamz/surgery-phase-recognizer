<div align="center">

<img src="docs/assets/banner.png" alt="Surgery Phase Recognizer — EndoNet / Cholec80 Banner" width="100%" />

<br />

# Surgery Phase Recognizer

**Production-ready PyTorch multi-task system for surgical phase recognition and tool presence detection on Cholec80, paired with an interactive Liquid Glass React + FastAPI web studio.**

<p>
  <a href="https://endonet-studio.cloud.run"><img src="docs/assets/badges/live-demo.svg" alt="Live Demo: endonet-studio.cloud.run" height="28" /></a>
</p>

<p>
  <a href="https://arxiv.org/abs/1602.03012"><img src="docs/assets/badges/arxiv.svg" alt="arXiv 1602.03012" height="28" /></a>
  <a href="http://camma.u-strasbg.fr/datasets"><img src="docs/assets/badges/dataset.svg" alt="Dataset: Cholec80" height="28" /></a>
  <a href="https://pytorch.org"><img src="docs/assets/badges/pytorch.svg" alt="PyTorch 2.1+" height="28" /></a>
  <a href="https://react.dev"><img src="docs/assets/badges/react.svg" alt="React 19" height="28" /></a>
  <a href="https://www.typescriptlang.org"><img src="docs/assets/badges/typescript.svg" alt="TypeScript 5" height="28" /></a>
  <a href="https://fastapi.tiangolo.com"><img src="docs/assets/badges/fastapi.svg" alt="FastAPI 0.115+" height="28" /></a>
  <a href="notebooks/colab_quickstart.ipynb"><img src="docs/assets/badges/colab.svg" alt="Google Colab GPU Ready" height="28" /></a>
</p>

<p>
  <a href="https://www.python.org"><img src="docs/assets/badges/python.svg" alt="Python 3.10+" height="22" /></a>
  <a href="https://github.com/motiondivision/motion"><img src="docs/assets/badges/motion.svg" alt="Motion: motion/react" height="22" /></a>
  <a href="https://github.com/airbnb/lottie-web"><img src="docs/assets/badges/lottie.svg" alt="Lottie: lottie-web" height="22" /></a>
  <a href="#installation"><img src="docs/assets/badges/compute.svg" alt="Compute: CUDA, MPS, CPU" height="22" /></a>
  <a href="#-architecture"><img src="docs/assets/badges/temporal.svg" alt="Temporal: BiLSTM and HMM" height="22" /></a>
  <a href="#-citation"><img src="docs/assets/badges/license.svg" alt="Use: Research and Edu" height="22" /></a>
</p>

<p>
  <a href="https://endonet-studio.cloud.run"><strong>Live Demo</strong></a> •
  <a href="#-screenshots">Screenshots</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-dataset--taxonomy">Dataset &amp; Data</a> •
  <a href="#-languages--tech-stack">Languages</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-liquid-glass-web-studio">Web Studio</a> •
  <a href="#-citation">Citation</a>
</p>

</div>

---

## ✨ Overview

**Surgery Phase Recognizer** is an end-to-end medical computer vision framework inspired by **EndoNet** (*Twinanda et al., IEEE TMI 2016*). It jointly predicts **7 surgical phases** and **7 binary laparoscopic tool presence labels** at **1 fps** from cholecystectomy videos, with optional **BiLSTM** and **HMM (Viterbi)** temporal smoothing to eliminate frame-level flicker.

What sets this repository apart is its unified workflow: a clean, verified PyTorch training/evaluation/inference pipeline wrapped inside a **Liquid Glass Web Studio** (`webapp/`) with live API orchestration, interactive architecture inspection, real-time video timeline scrubbing, and instant CSV/JSON/MP4 exports.

### Highlights
- **Faithful EndoNet + Modern Upgrade:** Switch seamlessly between pretrained **AlexNet** (original 4096-dim descriptor) and **ResNet50** (2048-dim modern upgrade) with `[features, sigmoid(tool_logits)]` fusion into the Phase Head.
- **Stage 2 Temporal Smoothing:** Packed variable-length **BiLSTM / LSTM** sequence modeling (`src/train_temporal.py`) plus pure-NumPy log-space **HMM Viterbi** decoding (`src/temporal.py`) with optional forward-transition enforcement.
- **Leak-Free Cholec80 Pipeline:** Official split (`01–40` train, `41–80` test), deterministic video-level validation splitting, exact native frame-index alignment between 25 fps phase and 1 fps tool annotation files, CUDA AMP, class/`pos_weight` balancing, and resume-safe checkpointing.
- **Cross-Platform Ready:** Runs cleanly on **Google Colab (T4/A100 GPU)** as well as local **CUDA**, **Apple Silicon (MPS)**, and **CPU**.
- **Liquid Glass Interactive Studio:** Dark (surgical theater) & light (frosted ice) themes, zero-config Demo Mode when Cholec80 isn't mounted yet, and live FastAPI job execution when running locally.

---

## 📸 Screenshots

### Video Inference Studio (Dark & Light Liquid Glass)
Frame-accurate 1 fps playback stage with frosted lower-third phase HUD, active instrument badges, confidence progress bar, live tool probability meters, smoothing switcher (`Raw CNN` / `HMM` / `BiLSTM`), and one-click CSV/JSON/MP4 export.

| Dark Theme — Surgical Theater | Light Theme — Frosted Ice |
| :---: | :---: |
| <img src="docs/assets/inference-studio.png" alt="Inference Studio Dark Theme" width="100%" /> | <img src="docs/assets/inference-light.png" alt="Inference Studio Light Theme" width="100%" /> |

### Studio Overview & Architecture Inspector

| Overview & 1 fps Frame Extraction Studio | Interactive EndoNet Architecture & Config |
| :---: | :---: |
| <img src="docs/assets/studio-overview.png" alt="Studio Overview" width="100%" /> | <img src="docs/assets/architecture.png" alt="Architecture Inspector" width="100%" /> |

### Training Lab & Evaluation Analytics

| Training Lab & Convergence Curves | Evaluation Analytics (7×7 Confusion Matrix & Tool AP) |
| :---: | :---: |
| <img src="docs/assets/training-lab.png" alt="Training Lab" width="100%" /> | <img src="docs/assets/evaluation.png" alt="Evaluation Analytics" width="100%" /> |

> **Note:** The studio screenshots above display **Interactive Demo Mode** sample data (clearly badged inside the UI) so you can preview every view before downloading the restricted academic Cholec80 dataset. Running `src/train.py` and `src/evaluate.py` on Cholec80 automatically replaces demo visuals with your live training curves, confusion matrix, metrics, and predictions.

---

## 🏗 Architecture

```mermaid
flowchart LR
    A["Laparoscopic Frame<br/>1 fps · 224×224 RGB"] --> B["Pretrained Backbone<br/>AlexNet (4096) or ResNet50 (2048)"]
    B --> C["Shared Feature Vector f<br/>with Dropout"]
    C --> D["Tool Head (Linear)<br/>7 Tool Logits · BCEWithLogitsLoss"]
    D --> E["sigmoid(tool_logits)"]
    C --> F["Concat [f, σ(tool_logits)]<br/>2055-dim or 4103-dim"]
    E --> F
    F --> G["Phase Head (Linear)<br/>7 Phase Logits · CrossEntropyLoss"]
    G --> H["Optional Stage 2 Smoothing<br/>BiLSTM / LSTM · HMM Viterbi"]
```

### Multi-Task Joint Loss
```text
L_total = λ_phase · CrossEntropyLoss(phase_logits, y_phase)
        + λ_tool  · BCEWithLogitsLoss(tool_logits, y_tool)
```
Optional `class_weights` (inverse-frequency) for imbalanced phases and `pos_weight` (`neg / pos`, clipped) for rare instruments like `Scissors` and `Clipper` are built directly into `src/train.py`.

---

## 📊 Dataset & Data

This project targets the **Cholec80** dataset curated by the **CAMMA Research Group (University of Strasbourg)**.

| Property | Specification |
| :--- | :--- |
| **Total Videos** | 80 laparoscopic cholecystectomy procedures |
| **Official Split** | **Videos 01–40** Training (with video-level val split) · **Videos 41–80** Testing |
| **Sampling Rate** | **1 fps** extracted frames (`frame_000000.jpg`, …) |
| **Phase Annotations** | 25 fps tab-separated (`Frame`, `Phase`) aligned to exact native frame index |
| **Tool Annotations** | 1 fps tab-separated (`Frame`, 7 binary instrument presence columns) |
| **Access** | Academic request required at [`camma.u-strasbg.fr/datasets`](http://camma.u-strasbg.fr/datasets) |

### 7 Surgical Phases
| ID | Phase | Color | Clinical Description |
| :-: | :--- | :-: | :--- |
| `0` | `Preparation` | <img src="docs/assets/badges/swatch-p0.svg" alt="#5B8FC9" /> | Trocar placement, camera calibration, and liver exposure |
| `1` | `CalotTriangleDissection` | <img src="docs/assets/badges/swatch-p1.svg" alt="#F29B44" /> | Dissection of Calot's triangle to expose cystic duct & artery |
| `2` | `ClippingCutting` | <img src="docs/assets/badges/swatch-p2.svg" alt="#E66465" /> | Clipping and transection of the cystic duct and artery |
| `3` | `GallbladderDissection` | <img src="docs/assets/badges/swatch-p3.svg" alt="#52B8AE" /> | Detaching the gallbladder from the hepatic bed |
| `4` | `GallbladderPackaging` | <img src="docs/assets/badges/swatch-p4.svg" alt="#56B870" /> | Placing the resected gallbladder into a specimen retrieval bag |
| `5` | `CleaningCoagulation` | <img src="docs/assets/badges/swatch-p5.svg" alt="#E6C84F" /> | Irrigation, suction, and hemostatic coagulation |
| `6` | `GallbladderRetraction` | <img src="docs/assets/badges/swatch-p6.svg" alt="#94A3B8" /> | Extracting the specimen bag through the umbilical port |

### 7 Binary Tool Labels
`Grasper` · `Bipolar` · `Hook` · `Scissors` · `Clipper` · `Irrigator` · `SpecimenBag`

### Evaluation Metrics Generated
Running `src/evaluate.py` exports `outputs/eval_metrics.json`, `outputs/test_predictions.csv`, `outputs/confusion_matrix.png`, and `outputs/timeline_videoXX.png` comparing **EndoNet (Raw)**, **EndoNet + HMM (Viterbi)**, and **EndoNet + BiLSTM** across:
- **Phase Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1**, **Macro Jaccard (IoU)**
- **Tool Mean Average Precision (mAP)** & per-tool AP breakdown
- **Side-by-side confusion matrix** (counts & row-normalized percentages)
- **Color-coded phase timeline ribbon** (Ground Truth vs. Raw vs. HMM vs. BiLSTM)

### Expected Dataset Layout
```text
data/cholec80/
├── videos/             # video01.mp4 ... video80.mp4
├── phase_annotations/  # video01-phase.txt ... video80-phase.txt
└── tool_annotations/   # video01-tool.txt ... video80-tool.txt
```

---

## 💻 Languages & Tech Stack

<div align="center">
  <img src="docs/assets/languages.svg" alt="Repository language breakdown" width="100%" />
</div>

<br />

| Language | Share | Role in Repository |
| :--- | :-: | :--- |
| **Python** | `49.2%` | PyTorch EndoNet / BiLSTM models, pure-NumPy Viterbi HMM, frame extractor, training/eval/inference CLI, FastAPI backend, smoke test suite |
| **TypeScript** | `38.0%` | React 19 Liquid Glass studio views, typed API service, timeline player state, AffectUI & Lottie components |
| **CSS** | `10.7%` | Pure Vanilla CSS Liquid Glass design system (dark & light themes, refractive caustics, specular rims, responsive grids) |
| **Jupyter Notebook** | `1.7%` | Turnkey Google Colab GPU quickstart notebook (`notebooks/colab_quickstart.ipynb`) |
| **HTML** | `0.3%` | Web app entrypoint, SEO metadata, and Google Fonts (`Plus Jakarta Sans`, `Inter`, `JetBrains Mono`) |

### Design & Animation Ecosystem
The web studio integrates libraries and interaction patterns from:
- **[`motiondivision/motion`](https://github.com/motiondivision/motion)** — spring-physics transitions, `layoutId` floating navigation capsules, `AnimatePresence`, and reduced-motion accessibility.
- **[`airbnb/lottie-web`](https://github.com/airbnb/lottie-web)** — custom vector animations (`surgicalPulse.json`, `radarScan.json`) for live telemetry and processing overlays.
- **[`flohoeller/affectui`](https://github.com/flohoeller/affectui)** — calm AI execution patterns (`PipelineCallCard`, `ThinkingPill`, `ProgressTracker`, `SegmentedGlassControl`).
- **[`remotion-dev/skills`](https://github.com/remotion-dev/skills)** — frame-accurate playback controls, synced lower-third HUD overlay, and multi-track seekable phase timeline ribbons.

---

## 🗂 Project Structure

```text
surgery-phase-recognizer/
├── configs/
│   └── config.yaml                  # Splits, backbones, Stage 1/2 & HMM hyperparameters
├── docs/assets/                     # README hero banner, language bar & studio screenshots
├── notebooks/
│   └── colab_quickstart.ipynb       # Turnkey Google Colab GPU notebook
├── src/
│   ├── __init__.py
│   ├── utils.py                     # Device (CUDA/MPS/CPU), seeding, splits, AMP & checkpoint I/O
│   ├── extract_frames.py            # 1 fps extraction (OpenCV & FFmpeg backends)
│   ├── dataset.py                   # Cholec80Dataset & Stage 2 feature sequence dataset
│   ├── model.py                     # EndoNet, TemporalBiLSTM & EndoNetWithTemporal
│   ├── temporal.py                  # Pure-NumPy log-space Viterbi PhaseHMM
│   ├── train.py                     # Stage 1 multi-task training loop with resume & curves
│   ├── train_temporal.py            # Stage 2 feature caching & BiLSTM trainer
│   ├── evaluate.py                  # Metrics, confusion matrix, timeline ribbon & JSON/CSV
│   └── inference.py                 # Batched single-video inference (CSV, PNG, annotated MP4)
├── tests/
│   └── smoke_test.py                # Synthetic Cholec80 end-to-end verification suite
├── webapp/
│   ├── server.py                    # FastAPI backend wrapping src/*.py + static SPA server
│   ├── requirements-web.txt         # FastAPI / Uvicorn dependencies
│   ├── public/demo-laparoscopy.jpg  # Simulated laparoscopic training phantom preview
│   └── src/                         # React + TypeScript + Vanilla CSS Liquid Glass studio
├── requirements.txt                 # Core PyTorch ML dependencies
└── README.md
```

---

## 🚀 Quickstart

### Installation

```bash
git clone https://github.com/N1tyamz/surgery-phase-recognizer.git
cd surgery-phase-recognizer
pip install -r requirements.txt
```

> **Apple Silicon (MPS) / CUDA / CPU:** Device selection is automatic. Mixed precision (`torch.amp`) activates automatically only when CUDA is available.

### 1. Extract 1 fps Frames
```bash
# FFmpeg backend (recommended on Linux / Google Colab)
python src/extract_frames.py \
  --video_dir data/cholec80/videos \
  --out_dir data/cholec80/frames \
  --fps 1 \
  --backend ffmpeg \
  --resize_short_side 256 \
  --skip_existing

# OpenCV backend (zero external binaries)
python src/extract_frames.py \
  --video_dir data/cholec80/videos \
  --out_dir data/cholec80/frames \
  --fps 1 \
  --skip_existing
```

### 2. Train Stage 1 EndoNet (+ Fit PhaseHMM)
Uses a deterministic video-level validation split inside videos `01–40` (zero frame leakage); videos `41–80` remain strictly held out for testing. Pass `--val_split_ratio 0.0` to train on all 40 videos.

```bash
# Modern ResNet50 backbone
python src/train.py --config configs/config.yaml --backbone resnet50 --fit_hmm

# Original EndoNet AlexNet backbone
python src/train.py --config configs/config.yaml --backbone alexnet --fit_hmm

# Resume seamlessly after interruption
python src/train.py --config configs/config.yaml --resume checkpoints/last_endonet.pt
```

### 3. Train Stage 2 BiLSTM Temporal Smoothing (Optional)
```bash
python src/train_temporal.py \
  --config configs/config.yaml \
  --checkpoint checkpoints/best_endonet.pt \
  --epochs 25 \
  --batch_size 4 \
  --fit_hmm
```

### 4. Evaluate on Test Split (Videos 41–80)
```bash
python src/evaluate.py \
  --config configs/config.yaml \
  --checkpoint checkpoints/best_endonet.pt \
  --hmm_path checkpoints/phase_hmm.npz \
  --temporal_checkpoint checkpoints/best_bilstm.pt
```

### 5. Single-Video Inference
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

---

## 🖥 Liquid Glass Web Studio

> **Live Demo:** **[endonet-studio.cloud.run](https://endonet-studio.cloud.run)** *(also available via [Cloud Run default URL](https://surgery-phase-recognizer-109339326499.asia-south1.run.app))*

Launch the full-stack studio locally (React frontend served via FastAPI):

```bash
# Build frontend
cd webapp && npm install && npm run build && cd ..

# Install web API deps & run server
pip install -r webapp/requirements-web.txt
python webapp/server.py
```

Then visit `http://localhost:8080` (configurable via the `PORT` environment variable). All views work immediately in **Demo Mode** without Cholec80, and seamlessly unlock live extraction, training, evaluation, and video upload inference once your dataset and checkpoints are present.

---

## ✅ Verification

Run the included end-to-end synthetic Cholec80 smoke test (no real dataset or GPU required):

```bash
python tests/smoke_test.py
```

It generates miniature 25 fps MP4s with matching Cholec80 tab-separated annotations and verifies `EndoNet` (`alexnet` & `resnet50`, `sigmoid` & `logits`), `TemporalBiLSTM`, `PhaseHMM`, `extract_frames.py`, `train.py` (with `--resume` and `--fit_hmm`), `train_temporal.py`, `evaluate.py`, and `inference.py`.

---

## 🏷 Topics & Tags

`pytorch` · `computer-vision` · `medical-ai` · `surgical-phase-recognition` · `cholec80` · `endonet` · `laparoscopy` · `deep-learning` · `bilstm` · `hmm` · `fastapi` · `react` · `typescript` · `liquid-glass` · `lottie` · `framer-motion`

---

## 📚 Citation

If you use this codebase or reference the EndoNet architecture and Cholec80 dataset in your research, please cite:

```bibtex
@article{twinanda2017endonet,
  title   = {EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos},
  author  = {Twinanda, Andru P. and Shehata, Sherif and Mutter, Didier and Marescaux, Jacques and De Mathelin, Michel and Padoy, Nicolas},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {36},
  number  = {1},
  pages   = {86--97},
  year    = {2017},
  doi     = {10.1109/TMI.2016.2593957}
}
```

---

<div align="center">

Built by **[Forlàn (@N1tyamz)](https://github.com/N1tyamz)**

<sub>For academic research and educational use only — not cleared for clinical diagnosis or intraoperative decision-making.</sub>

</div>
