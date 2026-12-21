"""Per-layer timing of TensorRT engines (FP16 vs INT8) with TensorRT's IProfiler.

Run on the GPU the engines were built on (here: a Kaggle Tesla T4).

Ultralytics replays TensorRT engines through a recorded CUDA graph, which skips
TensorRT's per-layer timing. After the warm-up we set `backend.graph = None`, so
inference goes through `context.execute_v2` and every layer reports its time.

Profiled times are higher than the normal benchmark (no CUDA graph, plus timing
events between layers), so compare shares and differences between engines,
not absolute numbers.

Usage:
    python scripts/profile_layers.py --engines yolo11s_fp16.engine yolo11s_int8.engine \
        --images path/to/yolo/images/test
"""

import argparse
from pathlib import Path

import tensorrt as trt
from ultralytics import YOLO


class Profiler(trt.IProfiler):
    """TensorRT calls report_layer_time once per layer after every inference."""

    def __init__(self):
        super().__init__()
        self.time = {}  # layer name -> total ms over all runs

    def report_layer_time(self, layer_name, ms):
        self.time[layer_name] = self.time.get(layer_name, 0) + ms


def profile_engine(engine_path, image_paths, warmup=10):
    """Return {layer name: average ms per image} for one engine."""
    model = YOLO(engine_path, task="detect")
    settings = dict(imgsz=640, conf=0.25, device=0, verbose=False)

    # Warm-up: also creates model.predictor (and the TensorRT context inside it)
    for path in image_paths[:warmup]:
        model.predict(path, **settings)

    backend = model.predictor.model.backend
    backend.graph = None  # use execute_v2 so TensorRT reports per-layer times

    prof = Profiler()
    backend.context.profiler = prof

    for path in image_paths:
        model.predict(path, **settings)

    n = len(image_paths)
    return {name: total / n for name, total in prof.time.items()}


def by_category(times):
    """Approximate grouping by layer name. Check '/Conv' first: INT8 convs also
    contain 'QuantizeLinear' because the weight quantization is fused into them."""
    cats = {"conv": 0.0, "convert (Q/DQ, reformat, cast)": 0.0, "other": 0.0}
    for name, ms in times.items():
        if "/Conv" in name:
            cats["conv"] += ms
        elif any(k in name for k in ["Quantize", "Dequantize", "Reformat", "cast"]):
            cats["convert (Q/DQ, reformat, cast)"] += ms
        else:
            cats["other"] += ms
    return cats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", required=True)
    parser.add_argument("--images", required=True, help="folder of test frames")
    parser.add_argument("--pattern", default="VID01_*.png")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    image_paths = sorted(Path(args.images).glob(args.pattern))[: args.n]
    print(f"Found {len(image_paths)} images")

    for engine in args.engines:
        times = profile_engine(engine, image_paths)
        print(f"\n{Path(engine).name}: {len(times)} layers, "
              f"sum {sum(times.values()):.2f} ms per image")
        for cat, ms in by_category(times).items():
            print(f"   {cat:<32} {ms:.2f} ms")
        print(f"   top {args.top} layers:")
        for name, ms in sorted(times.items(), key=lambda item: item[1], reverse=True)[: args.top]:
            print(f"   {ms:.3f} ms  {name}")


if __name__ == "__main__":
    main()
