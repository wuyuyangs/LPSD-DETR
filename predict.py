"""
Inference & Edge ONNX Export CLI for LPSD-DETR.

Examples:
    # Run inference on an image, folder, or video
    python predict.py --weights weights/lpsd_detr_yrdg.pt --source path/to/images --conf 0.25

    # Export simplified ONNX model for Jetson Nano / ONNX Runtime deployment (Section 4.6)
    python predict.py --weights weights/lpsd_detr_yrdg.pt --export-onnx --imgsz 640
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import RTDETR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LPSD-DETR inference or export ONNX for edge deployment.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained LPSD-DETR .pt checkpoint")
    parser.add_argument("--source", type=str, default="", help="Image, directory, or video source for inference")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference / export resolution (default: 640)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold (default: 0.7)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or cpu (default: 0)")
    parser.add_argument("--project", type=str, default="runs/predict", help="Output directory for prediction results")
    parser.add_argument("--name", type=str, default="exp", help="Run subdirectory name")
    parser.add_argument("--export-onnx", action="store_true", help="Export model to simplified ONNX format")
    parser.add_argument("--opset", type=int, default=16, help="ONNX opset version (default: 16)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")

    model = RTDETR(str(weights))

    if args.export_onnx:
        exported = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True, dynamic=False)
        print(f"[LPSD-DETR] Exported ONNX model: {exported}")
        if not args.source:
            return

    if not args.source:
        raise ValueError("Please provide --source for inference, or pass --export-onnx to export ONNX.")

    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
        exist_ok=True,
    )
    print(f"[LPSD-DETR] Inference results saved under: {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()
