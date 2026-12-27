# AI Project Prompt: Surgery Phase Recognizer (EndoNet / Cholec80)

Copy and paste the prompt below into your AI coding assistant (e.g., Antigravity IDE, Cursor, Claude, ChatGPT, or OpenCode) to build or extend the **Surgery Phase Recognizer** based on the **EndoNet** paper (*"EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos"*, Twinanda et al., 2016 — https://arxiv.org/abs/1602.03012).

---

```markdown
You are a senior computer vision and medical AI engineer. Build a complete, modular, production-ready PyTorch project called **Surgery Phase Recognizer** based on the EndoNet architecture and the Cholec80 dataset (arXiv:1602.03012).

### 1. Problem & Dataset Specifications (Cholec80)
- **Task:** Multi-task learning on laparoscopic cholecystectomy videos:
  1. **Surgical Phase Recognition** (7 phases, frame-level / temporal classification):
     0. Preparation
     1. CalotTriangleDissection
     2. ClippingCutting
     3. GallbladderDissection
     4. GallbladderPackaging
     5. CleaningCoagulation
     6. GallbladderRetraction
  2. **Tool Presence Detection** (7 binary multi-label outputs):
     Grasper, Bipolar, Hook, Scissors, Clipper, Irrigator, SpecimenBag
- **Data Format:**
  - Videos sampled at **1 fps** (`videos/video01.mp4` ... `video80.mp4`).
  - Phase annotations: `phase_annotations/video01-phase.txt` (tab-separated: `Frame`, `Phase`).
  - Tool annotations: `tool_annotations/video01-tool.txt` (tab-separated: `Frame`, 7 binary columns).
  - Official split: Videos 01–40 for **training** (with 41–48 optional validation or 80/20 split within 1–40), Videos 41–80 for **testing**.
- **Environment:** Must run cleanly on **Google Colab (GPU)** and locally on CPU/MPS/CUDA.

### 2. Architecture (EndoNet + Modern Upgrade Option)
Implement `src/model.py` with:
- **Backbone:** Pretrained CNN (default: `AlexNet` as in original EndoNet, plus a flag for `ResNet50` as a modern upgrade).
- **Multi-Task Head (EndoNet Core):**
  - Shared feature extractor producing a feature vector `f` (e.g., 4096-dim for AlexNet / 2048-dim for ResNet50).
  - **Tool Branch:** FC layer -> 7 logits (trained with `BCEWithLogitsLoss`).
  - **Phase Branch:** Concatenate `[f, tool_logits]` (or `sigmoid(tool_logits)`) -> FC layer -> 7 phase logits (trained with `CrossEntropyLoss`).
- **Temporal Smoothing (Optional Stage 2):**
  - Provide a clean wrapper/module to pass per-frame features through a **LSTM / BiLSTM** or **HMM post-processing** to enforce valid surgical phase transitions and boost frame-level accuracy.

### 3. Training & Evaluation Pipeline
- **Data Pipeline (`src/dataset.py`):**
  - Custom PyTorch `Dataset` for Cholec80 frames & annotations.
  - Handle 1 fps extraction with `scripts/extract_frames.py` (using `opencv-python` or `ffmpeg`).
  - Standard ImageNet normalization, random horizontal flip / color jitter for training.
- **Training (`src/train.py`):**
  - Joint loss: `L_total = lambda_phase * L_phase + lambda_tool * L_tool`.
  - Optimizer: AdamW or SGD with cosine/step LR schedule and mixed precision (`torch.cuda.amp`).
  - Save best checkpoint based on validation phase accuracy / F1.
- **Evaluation (`src/evaluate.py`):**
  - Compute **Phase Accuracy**, **Macro Precision/Recall/F1**, **Jaccard Index (IoU)**, and **Tool Mean Average Precision (mAP)**.
  - Generate a **confusion matrix** and **phase timeline ribbon** (ground truth vs. predicted phases across a full video).
- **Inference (`src/inference.py`):**
  - Accept any `.mp4` laparoscopic video, sample at 1 fps, run inference, output a CSV timeline + annotated video or matplotlib phase bar.

### 4. Deliverables
Provide clean, well-documented files:
- `configs/config.yaml` (all hyperparameters, paths, phase/tool names)
- `src/dataset.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`, `src/inference.py`
- `src/extract_frames.py` (extracts 1 fps frames from Cholec80 videos)
- `requirements.txt`
- `README.md` with exact setup, Cholec80 download instructions, and Google Colab usage commands.
```
