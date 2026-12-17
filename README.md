# Real-Time Surgical Tool Detection

Detecting surgical instruments in laparoscopic surgery video, then making the detector fast enough for real time: **YOLO → ONNX → TensorRT → C++**.

Built on the [CholecTrack20](https://github.com/camma-public/cholectrack20) dataset: 20 laparoscopic cholecystectomy (gallbladder removal) videos, annotated at 1 fps with 7 tool classes.

> **Status:** C++ Inference in progress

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
- [x] Build a TensorRT engine (FP16 / INT8) and compare latency and accuracy
- [ ] Nsight-profiling
- [ ] C++ inference application
- [ ] Latency table: PyTorch vs. ONNX Runtime vs. TensorRT

## Data

| Split | Videos | Labeled frames used |
|---|---|---|
| Train | 10 | 16,928 |
| Val | 1 (VID110) | 1,713 |
| Test | 8 | 15,281 test frames |

**Classes:** grasper, bipolar, hook, scissors, clipper, irrigator, specimen-bag

### Data-quality decisions

Every decision and the evidence behind it is recorded in [docs/converter.md](docs/converter.md). The main ones:

- **Splits are by video**, following the official split. Frames from the same video are near-duplicates, so mixing them across splits would leak data and inflate scores.
- **VID30 is excluded.** Its image frame numbers (11,801–84,776) don't match its label IDs (2,876–34,026). Visual checks showed boxes on empty tissue and visible tools left unlabeled. A control video (VID02) aligned correctly. Validation therefore uses VID110, which still contains all 7 classes.
- **Labels with missing images are skipped** (20 in train) and reported rather than silently dropped.
- **The test set ships as video,** so frames are extracted at the labeled frame IDs.
- **Boxes cover tool tips,** not whole instruments, so predictions should be read the same way.

## Results

Overall: mAP50 0.718, mAP50-95 0.424

Class	Test mAP50	Test mAP50-95	Val mAP50-95
grasper	0.882	0.584	0.631
bipolar	0.840	0.476	0.636
hook	0.940	0.558	0.499
scissors	0.510	0.313	0.496
clipper	0.844	0.525	0.604
irrigator	0.446	0.151	0.033
specimen-bag	0.564	0.360	0.625

Below the official YOLOv8 number (maybe more epochs or other reasons)

Model size comparison (val, VID110): YOLO11s improved mAP50-95 from 0.491 → 0.504 over YOLO11n, but the irrigator stayed near zero (0.026 → 0.033). This supports the finding that the irrigator problem comes from training data concentration (75% from 2 videos), not model capacity.

### Latency

# Apple M4 CPU

| Backend | Preprocess | Inference | Postprocess | Total  | FPS |
|---|---|---|---|---|---|
| PyTorch | 1.0 ms | 58.7 ms | 0.3 ms | 60.0 ms | 16.7 |
| ONNX Runtime (CPU) | 0.8 ms | 42.0 ms | 0.9 ms | 43.7 ms | 22.9 |

# Tesla T4, Dec 15

| Backend | Inference | Total | FPS |
|---|---|---|---|
| PyTorch | 15.9 ms | 18.8 ms | 53.3 |
| TensorRT FP32 | 8.4 ms | 10.9 ms | 91.7 |
| TensorRT FP16 | 4.4 ms | 6.9 ms | 145.3 |
| TensorRT INT8 | 5.1 ms | 7.7 ms | 129.4 |


**Conditions:** YOLO11s, Apple M4 CPU, Tesla T4, batch size 1, 640×640 input, mean over 200 test frames after 10 warm-up runs, with the two backends alternated per frame. Times are per image.

ONNX Runtime runs inference about 1.4× faster than PyTorch on the same CPU, with matching detections (verified on test frames: same classes, confidence within 0.001, boxes within 0.04 px). TensorRT results on an NVIDIA T4 are next.

INT8 resulted in a slower total time compared to FP16 which was a surprising result. This may be due to the fact that not a lot of the nodes remained in FP16 which can slow down the process when converting the data (Quantize/Dequantize) from INT8 to non-INT8. Only 108/672 nodes were quantized.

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
```

Secrets are never stored in code. Synapse login uses `~/.synapseConfig`, and the access key comes from an environment variable.

## Project structure

```
scripts/
  download_cholec.py   download from Synapse (no secrets in code)
  converter.py         CholecTrack20 JSON → YOLO labels + data.yaml
  visualizer.py        draw ground-truth boxes to verify labels
docs/
  dataset.md           dataset format and label fields
  converter.md         conversion plan, decisions, and data issues
data/                  dataset (gitignored)
yolo/                  generated YOLO dataset (gitignored)
runs/                  training outputs (gitignored)
```

## Data license

CholecTrack20 is released under **CC BY-NC-SA 4.0** by CAMMA (University of Strasbourg). This repository contains **code only**: no images, videos, labels, or trained weights derived from the dataset are distributed here.

> C.I. Nwoye et al., "CholecTrack20: A Multi-Perspective Tracking Dataset for Surgical Tools," CVPR 2025.

## Author

**DeAndre Bailey**, Computer Science, University of Central Florida
