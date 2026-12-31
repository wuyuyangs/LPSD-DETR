"""
Stage 1 CLI: S-LAMP (and baseline L1 / Group Norm / LAMP) Structured Pruning for LPSD-DETR.

Example:
    python prune.py --weights weights/rtdetr_baseline.pt --method slamp --speed-up 2.0 \
        --output-dir runs/prune/slamp_2.0x --device cuda:0
"""

from __future__ import annotations

import argparse
import json

import torch

from lpsd_detr_core import run_structural_pruning


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute structural channel pruning (S-LAMP / LAMP / Group Norm / L1) on RT-DETR."
    )
    parser.add_argument("--weights", type=str, required=True, help="Path to trained native RT-DETR baseline .pt")
    parser.add_argument("--output-dir", type=str, default="runs/prune/slamp_2.0x", help="Directory to save pruned model")
    parser.add_argument(
        "--method",
        type=str,
        default="slamp",
        choices=("slamp", "lamp", "group_norm", "l1"),
        help="Structured pruning criterion (default: slamp)",
    )
    parser.add_argument("--speed-up", type=float, default=2.0, help="Target FLOPs compression ratio (default: 2.0)")
    parser.add_argument("--base-p", type=float, default=None, help="Base global pruning ratio P (auto if omitted)")
    parser.add_argument("--max-p", type=float, default=None, help="Maximum per-layer pruning ratio cap (auto if omitted)")
    parser.add_argument("--iterative-steps", type=int, default=50, help="Maximum iterative pruning steps (default: 50)")
    parser.add_argument("--round-to", type=int, default=8, help="Channel alignment multiple (default: 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size for FLOPs tracing (default: 640)")
    parser.add_argument("--eps", type=float, default=1e-6, help="Stability constant eps in Eq. (3) (default: 1e-6)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Compute device, e.g. cuda:0 or cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = f"cuda:{args.device}" if args.device.isdigit() else args.device

    ckpt_path, summary = run_structural_pruning(
        baseline_weights=args.weights,
        output_dir=args.output_dir,
        method=args.method,
        speed_up=args.speed_up,
        base_pruning_ratio=args.base_p,
        max_pruning_ratio=args.max_p,
        iterative_steps=args.iterative_steps,
        round_to=args.round_to,
        imgsz=args.imgsz,
        eps=args.eps,
        device=device,
    )
    print(f"\nPruned checkpoint saved to: {ckpt_path}")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "step_history"},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
