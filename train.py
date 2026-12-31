"""
Stage 2 CLI: Train LPSD-DETR with Scale-Aware Cascaded Self-Distillation (Eqs. 5-8).

Supports two entry modes:
  1. From an already-pruned checkpoint (--pruned-weights):
       python train.py --pruned-weights runs/prune/slamp_2.0x/weights/slamp_prune_2.0x.pt \
           --data configs/yrdg.yaml --epochs 300 --patience 50 --name lpsd_detr_yrdg
  2. End-to-end from a native RT-DETR baseline (--baseline-weights, runs S-LAMP pruning first):
       python train.py --baseline-weights weights/rtdetr_baseline.pt --speed-up 2.0 \
           --data configs/flow_img.yaml --epochs 150 --patience 35 --name lpsd_detr_flow_img
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from lpsd_detr_core import LPSDDETRSelfDistillTrainer, run_slamp_pruning, unwrap_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LPSD-DETR (S-LAMP pruning + Scale-Aware Cascaded Self-Distillation)."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--pruned-weights",
        type=str,
        help="Path to an S-LAMP pruned checkpoint (.pt) to train directly",
    )
    src_group.add_argument(
        "--baseline-weights",
        type=str,
        help="Path to a native RT-DETR baseline checkpoint (.pt); runs S-LAMP pruning before training",
    )

    # S-LAMP pruning parameters (used only with --baseline-weights)
    parser.add_argument("--prune-dir", type=str, default="runs/prune/slamp_2.0x", help="Pruning output directory")
    parser.add_argument("--speed-up", type=float, default=2.0, help="Target FLOPs compression ratio (default: 2.0)")
    parser.add_argument("--base-p", type=float, default=None, help="Base pruning ratio P (auto if omitted)")
    parser.add_argument("--max-p", type=float, default=None, help="Per-layer pruning ratio cap (auto if omitted)")
    parser.add_argument("--iterative-steps", type=int, default=50, help="Iterative pruning steps (default: 50)")
    parser.add_argument("--round-to", type=int, default=8, help="Channel alignment multiple (default: 8)")
    parser.add_argument("--force-prune", action="store_true", help="Re-run S-LAMP even if pruned weights already exist")

    # Dataset & optimization parameters
    parser.add_argument("--data", type=str, default="configs/yrdg.yaml", help="Dataset YAML path")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size (default: 640)")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs (default: 150; e.g. 300 for YRDG)")
    parser.add_argument("--patience", type=int, default=35, help="Early stopping patience (default: 35)")
    parser.add_argument("--batch", type=int, default=16, help="Mini-batch size (default: 16)")
    parser.add_argument("--nbs", type=int, default=16, help="Nominal batch size for gradient accumulation (default: 16)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes (default: 4)")
    parser.add_argument("--lr0", type=float, default=1e-4, help="Initial AdamW learning rate (default: 1e-4)")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor (default: 0.01)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or cpu (default: 0)")
    parser.add_argument("--project", type=str, default="runs/train", help="Output project directory")
    parser.add_argument("--name", type=str, default="lpsd_detr", help="Experiment run name")
    parser.add_argument("--resume", action="store_true", help="Resume from project/name/weights/last.pt if present")

    # Scale-Aware Cascaded Self-Distillation hyperparameters (Eqs. 5-8)
    parser.add_argument("--no-sd", action="store_true", help="Disable self-distillation (pure GT fine-tuning)")
    parser.add_argument(
        "--weight-mode",
        type=str,
        default="scale_aware",
        choices=("scale_aware", "cascaded_only", "equal_weight"),
        help="Distillation weighting mode (default: scale_aware)",
    )
    parser.add_argument("--alpha", type=float, default=2.0, help="Small-object scale amplification factor alpha (Eq. 5)")
    parser.add_argument("--temperature", type=float, default=4.0, help="Distillation temperature T (Eq. 6)")
    parser.add_argument("--tau", type=float, default=0.0025, help="Normalized small-object area threshold tau (Eq. 5)")
    parser.add_argument("--lambda1", type=float, default=5.0, help="L1 box distillation weight lambda1 (Eq. 7)")
    parser.add_argument("--lambda2", type=float, default=2.0, help="GIoU box distillation weight lambda2 (Eq. 7)")
    parser.add_argument("--beta", type=float, default=5.0, help="Self-distillation total balance weight beta (Eq. 8)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.pruned_weights:
        init_weights = Path(args.pruned_weights)
        if not init_weights.is_file():
            raise FileNotFoundError(f"Pruned weights not found: {init_weights}")
    else:
        prune_dir = Path(args.prune_dir)
        expected_ckpt = prune_dir / "weights" / f"slamp_prune_{args.speed_up:.1f}x.pt"
        if expected_ckpt.is_file() and not args.force_prune:
            init_weights = expected_ckpt
            print(f"[LPSD-DETR] Reusing existing S-LAMP checkpoint: {init_weights}")
        else:
            torch.manual_seed(args.seed)
            prune_dev = f"cuda:{args.device}" if args.device.isdigit() else args.device
            init_weights, _ = run_slamp_pruning(
                baseline_weights=args.baseline_weights,
                output_dir=prune_dir,
                speed_up=args.speed_up,
                base_pruning_ratio=args.base_p,
                max_pruning_ratio=args.max_p,
                iterative_steps=args.iterative_steps,
                round_to=args.round_to,
                imgsz=args.imgsz,
                device=prune_dev,
            )

    last_pt = Path(args.project) / args.name / "weights" / "last.pt"
    use_resume = bool(args.resume and last_pt.is_file())
    if use_resume:
        print(f"[LPSD-DETR] Resuming training from: {last_pt}")

    overrides = {
        "model": str(last_pt if use_resume else init_weights),
        "resume": str(last_pt) if use_resume else False,
        "data": str(args.data),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "nbs": args.nbs,
        "workers": args.workers,
        "cache": False,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": 0.9,
        "weight_decay": args.weight_decay,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.0,
        "amp": False,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "close_mosaic": 0,
        "seed": args.seed,
        "deterministic": False,
        "plots": True,
        "save": True,
        "val": True,
    }

    trainer = LPSDDETRSelfDistillTrainer(
        sd_enabled=not args.no_sd,
        sd_alpha=args.alpha,
        sd_temperature=args.temperature,
        sd_eps_area=args.tau,
        sd_lambda1=args.lambda1,
        sd_lambda2=args.lambda2,
        sd_beta=args.beta,
        sd_weight_mode=args.weight_mode,
        overrides=overrides,
    )

    def _log_kd_epoch(tr):
        from ultralytics.utils import LOGGER

        stats = getattr(unwrap_model(tr.model), "_last_kd_stats", None)
        if stats is not None:
            LOGGER.info(
                f"[LPSD-DETR Epoch {tr.epoch + 1}] "
                f"L_GT={float(stats[0]):.4f}, beta*L_KD={float(stats[1]):.4f} "
                f"(L_cls={float(stats[2]):.4f}, L_box={float(stats[3]):.4f})"
            )

    if not args.no_sd:
        trainer.add_callback("on_train_epoch_end", _log_kd_epoch)

    trainer.train()
    best_pt = Path(trainer.save_dir) / "weights" / "best.pt"
    print(f"\n[LPSD-DETR] Training finished. Best weights: {best_pt}")

    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
