# Real-Time Surgical Tool Detection

Detecting surgical instruments in laparoscopic surgery video, then making the detector fast enough for real time: **YOLO → ONNX → TensorRT → C++**.

Built on the [CholecTrack20](https://github.com/camma-public/cholectrack20) dataset: 20 laparoscopic cholecystectomy (gallbladder removal) videos, annotated at 1 fps with 7 tool classes.

> **Status:** 🚧 In progress. Training, evaluation, ONNX export, and TensorRT FP32/FP16/INT8 engines are done and benchmarked on an NVIDIA T4. Next: Nsight profiling, then the C++ inference app.

---

## Why

Knowing which tools are in use, and where, is a building block for surgical workflow analysis, skill assessment, and AI assistance in the operating room. For any of that to be useful *during* surgery, the model has to be both **accurate** and **fast**. This project covers both: a careful, honestly evaluated detector, and an optimized inference path for real-time use.

## Pipeline

```
CholecTrack20 (JSON labels + frames)
        │  scripts/converter.py
        ▼
YOLO format (labels + data.yaml)
        │  Ultralytics YOLO11
        ▼
Trained detector (.pt)
        │  export
        ▼
ONNX  ──►  TensorRT engine (FP16 / INT8)  ──►  C++ inference app
```

## Progress

- [x] Download the dataset and document its format ([docs/dataset.md](docs/dataset.md))
- [x] Write a converter from CholecTrack20 JSON to YOLO format ([docs/converter.md](docs/converter.md))
- [x] Verify labels visually and audit data quality
- [x] Smoke-test training (YOLO11n, 1 epoch): the pipeline works end to end
- [x] Train a baseline YOLO11s and report per-class results
- [x] Extract test-set frames from video and run the final evaluation
- [x] Export to ONNX and benchmark with ONNX Runtime
- [x] Build TensorRT engines (FP32 / FP16 / INT8) and compare latency and accuracy
- [x] Latency tables: PyTorch vs. ONNX Runtime (CPU) and PyTorch vs. TensorRT (GPU)
- [x] Per-layer TensorRT profile (FP16 vs. INT8)
- [x] Profile with Nsight Systems (kernel timeline with CUDA graph replay)
- [ ] Profile the main INT8 conv kernel with Nsight Compute
- [ ] Test larger batch sizes (FP16 vs. INT8)
- [ ] C++ inference application

## Data

| Split | Videos | Labeled frames used |
|---|---|---|
| Train | 10 | 16,928 |
| Val | 1 (VID110) | 1,713 |
| Test | 8 | 15,281 (extracted from `.mp4` at the labeled frame IDs) |

**Classes:** grasper, bipolar, hook, scissors, clipper, irrigator, specimen-bag

### Data-quality decisions

Every decision and the evidence behind it is recorded in [docs/converter.md](docs/converter.md). The main ones:

- **Splits are by video**, following the official split. Frames from the same video are near-duplicates, so mixing them across splits would leak data and inflate scores.
- **VID30 is excluded.** Its image frame numbers (11,801–84,776) don't match its label IDs (2,876–34,026). Visual checks showed boxes on empty tissue and visible tools left unlabeled. A control video (VID02) aligned correctly. Validation therefore uses VID110, which still contains all 7 classes.
- **Labels with missing images are skipped** (20 in train) and reported rather than silently dropped.
- **The test set ships as video,** so frames are extracted at the labeled frame IDs.
- **Boxes cover tool tips,** not whole instruments, so predictions should be read the same way.
- **Boxes clipped** Boxes extending past the image border are clipped to the frame (946 edges across all splits). One box lying entirely outside the image is dropped.

## Results

### Accuracy (test set, PyTorch)

15,281 images, 29,993 instances. Overall: **mAP50 0.718, mAP50-95 0.424**.

| Class | Test mAP50 | Test mAP50-95 | Val mAP50-95 |
|---|---|---|---|
| grasper | 0.882 | 0.584 | 0.631 |
| bipolar | 0.840 | 0.476 | 0.636 |
| hook | 0.940 | 0.558 | 0.499 |
| scissors | 0.510 | 0.313 | 0.496 |
| clipper | 0.844 | 0.525 | 0.604 |
| irrigator | 0.446 | 0.151 | 0.033 |
| specimen-bag | 0.564 | 0.360 | 0.625 |

Model size comparison (val, VID110): YOLO11s improved mAP50-95 from 0.491 → 0.504 over YOLO11n, but the irrigator stayed near zero (0.026 → 0.033). This supports the finding that the irrigator problem comes from training data concentration (75% from 2 videos), not model capacity.

### Latency

#### CPU: PyTorch vs. ONNX Runtime

| Backend | Preprocess | Inference | Postprocess | Total | FPS |
|---|---|---|---|---|---|
| PyTorch | 1.0 ms | 58.7 ms | 0.3 ms | 60.0 ms | 16.7 |
| ONNX Runtime | 0.8 ms | 42.0 ms | 0.9 ms | 43.7 ms | 22.9 |

**Conditions:** YOLO11s, Apple M4 CPU, batch size 1, 640×640 input, mean over 200 test frames after 10 warm-up runs, with the two backends alternated per frame. Times are per image.

ONNX Runtime runs inference about 1.4× faster than PyTorch on the same CPU, with matching detections (verified on test frames: same classes, confidence within 0.001, boxes within 0.04 px).

#### GPU: PyTorch vs. TensorRT

| Backend | Preprocess | Inference | Postprocess | Total | p95 inference | FPS | Engine size |
|---|---|---|---|---|---|---|---|
| PyTorch | 1.2 ms | 15.5 ms | 1.1 ms | 17.8 ms | 16.0 ms | 56.1 | — |
| TensorRT FP32 | 1.3 ms | 8.1 ms | 1.1 ms | 10.4 ms | 9.5 ms | 95.8 | 130 MiB |
| TensorRT FP16 | 1.3 ms | **4.2 ms** | 1.1 ms | **6.6 ms** | 4.9 ms | **152.4** | 91 MiB |
| TensorRT INT8 | 1.3 ms | 5.0 ms | 1.1 ms | 7.4 ms | 5.0 ms | 134.7 | 57 MiB |

**Conditions:** YOLO11s, NVIDIA Tesla T4 (Kaggle), TensorRT 11, batch size 1, 640×640 input, mean over 200 test frames (VID01) after 10 warm-up runs, all four backends in one session. Times are per image. A separate session gave the same results within 0.4 ms. Ultralytics runs TensorRT engines by replaying a recorded CUDA graph, which cuts per-kernel launch overhead; these numbers include that.

TensorRT FP16 runs inference **3.7× faster** than PyTorch on the same GPU (15.5 → 4.2 ms), and the full pipeline reaches about 150 FPS.

#### Accuracy after optimization (test set)

| Backend | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| PyTorch | 0.808 | 0.678 | 0.718 | 0.424 |
| TensorRT FP32 | 0.800 | 0.678 | 0.719 | 0.424 |
| TensorRT FP16 | 0.801 | 0.679 | 0.720 | 0.424 |
| TensorRT INT8 | 0.818 | 0.674 | 0.719 | 0.423 |

No backend loses meaningful accuracy: every one is within ±0.002 mAP of PyTorch.

### INT8 findings

The INT8 engine uses entropy (KL) calibration on 500 validation images. Of 672 nodes, 108 (the convolutions) were quantized to INT8, and the rest stayed in FP16.

**Accuracy held.** mAP50 changed by +0.001 and mAP50-95 by −0.001. Calibration picks a clipping threshold T for each activation tensor: clipping a few rare outliers makes the step size (T / 127) smaller, so most values get a small rounding error. The output layers (DFL softmax, box decoding) stayed in FP16, so the final boxes and scores don't pick up extra rounding.

**But INT8 was slower than FP16 at batch 1** (5.0 vs. 4.2 ms inference, about 19% slower). I profiled both engines two ways.

**Nsight Systems (real conditions).** `nsys` recorded every GPU kernel over 60 test frames with CUDA graph replay on (`--cuda-graph-trace=node`), the same way the benchmark runs:

| | FP16 | INT8 |
|---|---|---|
| GPU kernel time per image | ~3.8 ms | ~5.2 ms |
| Convolution kernels per image (approx.) | ~2.2 ms | ~3.5 ms |

- **INT8 is slower mainly because its convolution kernels take longer in total.** One INT8 kernel (`trt_turing_int8_i8816cudnn_int8_128x128_small`) handles most layers and accounts for 45% of GPU time. FP16 uses several kernels tuned to different layer shapes.
- **Format conversions add a smaller extra cost.** INT8 kernels work in the NC32HW32 layout (channels in groups of 32), so the engine also runs layout and quantize kernels such as `nc32hw32ToNc32hw32` and `nchwToNcqhw4`.
- Likely reasons, still to be confirmed with Nsight Compute: padding channels to groups of 32, fewer optimized INT8 kernels on the T4 (Turing), and small layers that are limited by memory rather than math. YOLO11s needs only 21.4 GFLOPs per image, about 0.33 ms of math at the T4's FP16 peak.

**Per-layer profile ([`scripts/profile_layers.py`](scripts/profile_layers.py), TensorRT's `IProfiler`).** This times each layer separately, which requires turning off the CUDA graph. It showed that the large backbone convolutions do get 25–42% faster in INT8 (for example `model.3`: 0.169 → 0.102 ms) while some others get slower (one detection-head conv: 0.093 → 0.170 ms). But it adds a similar overhead to every layer (FP16 conv layers: 4.13 ms profiled vs. ~2.2 ms in Nsight), which hides the overall difference: profiled totals came out about equal (5.50 vs. 5.47 ms). The Nsight numbers match the benchmark, so they are the ones to trust for totals.

INT8 still has a clear win on size: the engine is 57 MiB vs. 91 MiB for FP16, with less GPU memory at runtime. It should also gain on speed at larger batch sizes, where the GPU becomes compute-bound (not yet tested).

## Run it

```bash
# Environment
conda create -n surgtools python=3.11 -y
conda activate surgtools
pip install ultralytics opencv-python matplotlib synapseclient

# 1. Download CholecTrack20 (requires an approved access request + Synapse token)
export CHOLECTRACK_ACCESS_KEY="..."      # from the dataset approval email
python scripts/download_cholec.py

# 2. Convert to YOLO format (writes yolo/ with labels, image symlinks, data.yaml)
python scripts/converter.py

# 3. Train
yolo detect train data=yolo/data.yaml model=yolo11s.pt epochs=50 imgsz=640

# 4. Extract labeled test frames from the test videos
python scripts/extract.py

# 5. Export to ONNX and compare against PyTorch on CPU
python scripts/export_onnx.py
python scripts/verify_onnx.py
python scripts/benchmark.py
```

TensorRT engines are built on the GPU they will run on (here, a Kaggle T4):

```python
from ultralytics import YOLO
model = YOLO("yolo11s_best.pt")
model.export(format="engine", imgsz=640, device=0)                    # FP32
model.export(format="engine", imgsz=640, device=0, half=True)         # FP16
model.export(format="engine", imgsz=640, device=0, quantize=8,
             data="data.yaml", fraction=500)                          # INT8, calibrated on 500 val images
```

Per-layer profile of the engines (on the same GPU):

```bash
python scripts/profile_layers.py --engines yolo11s_fp16.engine yolo11s_int8.engine \
    --images yolo/images/test
```

Secrets are never stored in code. Synapse login uses `~/.synapseConfig`, and the access key comes from an environment variable.

## Project structure

```
scripts/
  download_cholec.py   download from Synapse (no secrets in code)
  converter.py         CholecTrack20 JSON → YOLO labels + data.yaml
  visualizer.py        draw ground-truth boxes to verify labels
  debug.py             VID30 frame/label ID mismatch check
  training_irr.py      irrigator label analysis
  training_vid10.py    per-video label counts (train)
  yolo_print.py        inspect converted YOLO labels
  extract.py           extract labeled test frames from .mp4
  export_onnx.py       export trained weights to ONNX
  verify_onnx.py       check ONNX detections match PyTorch
  benchmark.py         CPU latency benchmark (PyTorch vs. ONNX Runtime)
  profile_layers.py    per-layer TensorRT timing (FP16 vs. INT8) with IProfiler
docs/
  dataset.md           dataset format and label fields
  converter.md         conversion plan, decisions, and data issues
  extract.md           test-frame extraction
  kaggle.md            Kaggle training setup
  notes.md             experiment notes
data/                  dataset (gitignored)
yolo/                  generated YOLO dataset (gitignored)
runs/                  training outputs (gitignored)
```

## Data license

CholecTrack20 is released under **CC BY-NC-SA 4.0** by CAMMA (University of Strasbourg). This repository contains **code only**: no images, videos, labels, or trained weights derived from the dataset are distributed here.

> C.I. Nwoye et al., "CholecTrack20: A Multi-Perspective Tracking Dataset for Surgical Tools," CVPR 2025.

## Author

**DeAndre Bailey**, Computer Science, University of Central Florida
