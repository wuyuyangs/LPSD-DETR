"""
Stage 3 CLI: Unified Evaluation & Complexity Profiler for LPSD-DETR.

Computes:
- Fused & unfused Parameters (x10^6) and GFLOPs (2 * THOP MACs / 1e9 at 640x640)
- Weight file size (MB)
- Single-frame inference latency (ms) and FPS (batch=1, strict FP32 with TF32=False)
- Detection accuracy on dataset split(s): Precision (P), Recall (R), F1, mAP50, mAP50-95, and per-class metrics

Examples:
    # Complexity & latency check only (no dataset required)
    python val.py --weights weights/lpsd_detr_yrdg.pt --complexity-only

    # Full accuracy + complexity evaluation on bundled YRDG / FloW-Img test splits
    python val.py --weights weights/lpsd_detr_yrdg.pt --data configs/yrdg.yaml --split test
    python val.py --weights weights/lpsd_detr_flow_img.pt --data configs/flow_img.yaml --split test
"""

from __future__ import annotations

import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import RTDETR

from lpsd_detr_core import count_flops_and_params, remove_all_hooks


def measure_latency(
    weights_path: str | Path,
    imgsz: int = 640,
    batch_size: int = 1,
    warmup: int = 100,
    iterations: int = 400,
    device: str = "cuda:0",
) -> dict[str, float]:
    """Measure pure forward-pass latency and FPS on a fused FP32 model."""
    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    det = RTDETR(str(weights_path))
    model = deepcopy(det.model).float().to(dev).eval()
    remove_all_hooks(model)
    for p in model.parameters():
        p.requires_grad_(False)
    model.fuse()

    x = torch.randn(batch_size, 3, imgsz, imgsz, device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        times = []
        for _ in range(iterations):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            times.append(t1 - t0)

    times_np = np.array(times, dtype=np.float64)
    mean_sec = float(times_np.mean()) / batch_size
    std_sec = float(times_np.std()) / batch_size
    return {
        "latency_ms": round(mean_sec * 1000.0, 3),
        "latency_std_ms": round(std_sec * 1000.0, 3),
        "fps": round(1.0 / mean_sec, 2) if mean_sec > 0 else 0.0,
    }


def evaluate_model(
    weights_path: str | Path,
    data_yaml: str | Path | None = None,
    splits: tuple[str, ...] = ("test",),
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    warmup: int = 100,
    iterations: int = 400,
    complexity_only: bool = False,
) -> dict[str, Any]:
    """Evaluate model complexity, speed, and (optionally) detection accuracy in strict FP32."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    dev_str = f"cuda:{device}" if (device.isdigit() and torch.cuda.is_available()) else device
    dev = torch.device(dev_str if (dev_str != "cpu" and torch.cuda.is_available()) else "cpu")

    det = RTDETR(str(weights_path))
    unfused_model = deepcopy(det.model).float().to(dev).eval()
    example_inputs = torch.randn(1, 3, imgsz, imgsz, device=dev)
    unfused_flops, unfused_params = count_flops_and_params(unfused_model, example_inputs)

    fused_model = deepcopy(unfused_model).eval()
    remove_all_hooks(fused_model)
    for p in fused_model.parameters():
        p.requires_grad_(False)
    fused_model.fuse()
    fused_flops, fused_params = count_flops_and_params(fused_model, example_inputs)
    nc = int(getattr(fused_model, "nc", -1))
    names = getattr(fused_model, "names", {})
    del unfused_model, fused_model

    weight_mb = round(os.stat(weights_path).st_size / (1024 * 1024), 2)
    speed_info = measure_latency(
        weights_path,
        imgsz=imgsz,
        batch_size=1,
        warmup=warmup,
        iterations=iterations,
        device=str(dev),
    )

    result: dict[str, Any] = {
        "weights": str(weights_path),
        "nc": nc,
        "names": names,
        "weight_size_mb": weight_mb,
        "fused_params": fused_params,
        "fused_params_m": round(fused_params / 1e6, 2),
        "fused_gflops": round(fused_flops / 1e9, 1),
        "unfused_params_m": round(unfused_params / 1e6, 2),
        "unfused_gflops": round(unfused_flops / 1e9, 1),
        "device": str(dev),
        "precision": "FP32 (TF32=False)",
        "speed_bs1": speed_info,
    }

    if not complexity_only and data_yaml:
        split_metrics: dict[str, Any] = {}
        for sp in splits:
            det_val = RTDETR(str(weights_path))
            res = det_val.val(
                data=str(data_yaml),
                split=sp,
                imgsz=imgsz,
                batch=batch,
                device=device,
                half=False,
                project=str(Path("runs") / "val"),
                name=f"{weights_path.stem}_{sp}",
                exist_ok=True,
                plots=False,
                save=False,
                verbose=False,
            )
            mp = float(res.box.mp)
            mr = float(res.box.mr)
            map50 = float(res.box.map50)
            map50_95 = float(res.box.map)
            f1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0

            per_class = {}
            cls_names = res.names
            for idx, cls_idx in enumerate(res.box.ap_class_index):
                c_name = cls_names[int(cls_idx)]
                cp, cr, cap50, cap = res.box.class_result(idx)
                per_class[c_name] = {
                    "P_pct": round(float(cp) * 100.0, 2),
                    "R_pct": round(float(cr) * 100.0, 2),
                    "mAP50_pct": round(float(cap50) * 100.0, 2),
                    "mAP50_95_pct": round(float(cap) * 100.0, 2),
                }

            split_metrics[sp] = {
                "P_pct": round(mp * 100.0, 2),
                "R_pct": round(mr * 100.0, 2),
                "F1_pct": round(f1 * 100.0, 2),
                "mAP50_pct": round(map50 * 100.0, 2),
                "mAP50_95_pct": round(map50_95 * 100.0, 2),
                "per_class": per_class,
            }
        result["metrics"] = split_metrics

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LPSD-DETR accuracy, Params, GFLOPs, and latency.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained LPSD-DETR .pt checkpoint")
    parser.add_argument("--data", type=str, default="", help="Dataset YAML path (e.g. configs/yrdg.yaml)")
    parser.add_argument(
        "--split",
        type=str,
        nargs="+",
        default=["test"],
        help="Dataset split(s) to evaluate (default: test; e.g. --split val test)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size (default: 16)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or cpu (default: 0)")
    parser.add_argument("--warmup", type=int, default=100, help="Speed benchmark warmup iterations (default: 100)")
    parser.add_argument("--iterations", type=int, default=400, help="Speed benchmark timed iterations (default: 400)")
    parser.add_argument(
        "--complexity-only",
        action="store_true",
        help="Only profile Params, GFLOPs, weight size, and latency without running dataset validation",
    )
    parser.add_argument("--output", type=str, default="", help="Optional JSON path to save evaluation report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = evaluate_model(
        weights_path=args.weights,
        data_yaml=args.data or None,
        splits=tuple(args.split),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        warmup=args.warmup,
        iterations=args.iterations,
        complexity_only=args.complexity_only,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
