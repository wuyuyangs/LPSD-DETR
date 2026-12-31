# LPSD-DETR

Official PyTorch implementation of **"LPSD-DETR: Water-Surface Floating Garbage Detection Model Based on Layer-Adaptive Pruning and Self-Distillation Compensation"** (*LPSD-DETR：层自适应剪枝与自蒸馏补偿的水面漂浮垃圾检测模型*).

## Overview / 简介

**LPSD-DETR** compresses native **RT-DETR** without modifying its core detection topology or introducing external teacher models, combining two complementary mechanisms:

1. **S-LAMP (Structure-Contribution Layer-Adaptive Magnitude-based Pruning, Eqs. 1–4)**  
   Evaluates each prunable layer's structural contribution $C_l = \mathrm{mean}(S^l) + \mathrm{std}(S^l)$ from LAMP channel importance scores $S^l$, computes layer redundancy weights $r_l = (C_l + \varepsilon)^{-1}$, and adaptively allocates layer-wise pruning ratios $P_l$ to aggressively prune redundant deep layers while protecting small-object-sensitive shallow high-resolution layers.
2. **Scale-Aware Cascaded Self-Distillation Compensation (Eqs. 5–8)**  
   Uses the stop-gradient top decoder layer (`Layer 5`) as an internal teacher to supervise preceding shallow decoder layers (`Layer 0–4`), dynamically reweighting classification KL divergence (supporting both multi-class $N_c > 1$ and single-class $N_c = 1$ via implicit-background logit augmentation $\tilde{z} = [z, 0]^{\mathrm{T}} \in \mathbb{R}^2$) and $L_1 + L_{\mathrm{GIoU}}$ regression distillation by target relative area ($A_k < \tau = 0.0025$) and teacher confidence $P_{\mathrm{conf}}^k$, incurring **zero extra inference overhead**.

---

## Repository Structure / 目录结构

```text
LPSD-DETR/
├── lpsd_detr_core.py       # S-LAMP pruner, Scale-Aware Cascaded Self-Distillation loss, and trainer
├── prune.py                # Stage 1 CLI: S-LAMP / LAMP / Group Norm / L1 structured pruning
├── train.py                # Stage 2 CLI: End-to-end or pruned-init self-distillation training
├── val.py                  # Stage 3 CLI: Accuracy (P/R/F1/mAP) + fused Params/GFLOPs + Latency/FPS
├── predict.py              # Image/video inference & simplified ONNX export for edge deployment
├── configs/
│   ├── yrdg.yaml           # YRDG dataset config (7 classes, defaults to bundled test/YRDG)
│   └── flow_img.yaml       # FloW-Img dataset config (1 class, defaults to bundled test/FloW-Img)
├── test/
│   ├── YRDG/               # Bundled YRDG test split (381 images & YOLO labels)
│   └── FloW-Img/           # Bundled FloW-Img test split (200 images & YOLO labels)
├── weights/
│   ├── lpsd_detr_yrdg.pt       # Optimal LPSD-DETR checkpoint trained on YRDG
│   └── lpsd_detr_flow_img.pt   # Optimal LPSD-DETR checkpoint trained on FloW-Img
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Optimal Pretrained Weights / 预训练最优模型

Both checkpoints are standard `ultralytics.RTDETR` weights (zero custom pickle dependencies) obtained with `S-LAMP (speed_up = 2.0)` + `Scale-Aware Cascaded Self-Distillation (α = 2.0, T = 4.0, β = 5.0, τ = 0.0025)`:

| Dataset | Checkpoint | Bundled Test Set | Classes ($N_c$) | Input Size | Fused Params ($\times 10^6$) | Fused GFLOPs | File Size |
|---|---|---|---:|---:|---:|---:|---:|
| **YRDG** | `weights/lpsd_detr_yrdg.pt` | `test/YRDG` (381 imgs) | 7 | $640 \times 640$ | 15.19 (~15.20) | 51.3 | ~30.6 MB |
| **FloW-Img** | `weights/lpsd_detr_flow_img.pt` | `test/FloW-Img` (200 imgs) | 1 | $640 \times 640$ | 15.27 (~15.3) | 49.6 | ~30.8 MB |

---

## Installation / 环境配置

```bash
conda create -n lpsd_detr python=3.10 -y
conda activate lpsd_detr
pip install -r requirements.txt
```

---

## Quick Evaluation on Bundled Test Sets / 开箱即用测试集复现

The repository bundles ready-to-use test splits under `test/YRDG/` (381 images) and `test/FloW-Img/` (200 images). Run evaluation directly without extra dataset downloads (strict FP32, `TF32=False`):

```bash
# Evaluate pretrained LPSD-DETR on bundled YRDG test set
python val.py --weights weights/lpsd_detr_yrdg.pt --data configs/yrdg.yaml --split test

# Evaluate pretrained LPSD-DETR on bundled FloW-Img test set
python val.py --weights weights/lpsd_detr_flow_img.pt --data configs/flow_img.yaml --split test

# Profile fused Params, GFLOPs, and latency only
python val.py --weights weights/lpsd_detr_yrdg.pt --complexity-only
python val.py --weights weights/lpsd_detr_flow_img.pt --complexity-only
```

---

## Inference & Edge ONNX Export / 推理与端侧 ONNX 导出

```bash
# Run detection visualization on the bundled YRDG / FloW-Img test sets
python predict.py --weights weights/lpsd_detr_yrdg.pt --source test/YRDG/images --conf 0.25
python predict.py --weights weights/lpsd_detr_flow_img.pt --source test/FloW-Img/images --conf 0.25

# Export simplified ONNX for NVIDIA Jetson Nano / ONNX Runtime deployment
python predict.py --weights weights/lpsd_detr_yrdg.pt --export-onnx --imgsz 640
```

---

## Full Retraining Pipeline / 完整剪枝与自蒸馏重训流程

### Dataset Preparation (For Full Retraining)

Test splits are already included under `./test/`. To retrain from scratch, prepare the complete **YRDG** and/or **FloW-Img** datasets under `./datasets/` and update `val:` in `configs/yrdg.yaml` / `configs/flow_img.yaml`:

```text
datasets/
├── YRDG/
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
└── FloW-Img/
    ├── train/{images,labels}/
    └── val/{images,labels}/
```

### 1. Stage 1 — S-LAMP Structured Pruning (结构化剪枝)

```bash
python prune.py \
    --weights path/to/rtdetr_l_baseline.pt \
    --method slamp \
    --speed-up 2.0 \
    --output-dir runs/prune/slamp_2.0x \
    --device cuda:0
```

> Baseline pruning methods (`lamp`, `group_norm`, `l1`) and different compression ratios (`--speed-up 1.5 / 2.0 / 2.5 / 3.0 / 3.5 / 4.0`) are supported via `--method` and `--speed-up`.

### 2. Stage 2 — Scale-Aware Cascaded Self-Distillation Training (自蒸馏训练)

Train directly from a pruned checkpoint:

```bash
# YRDG (7 classes)
python train.py \
    --pruned-weights runs/prune/slamp_2.0x/weights/slamp_prune_2.0x.pt \
    --data configs/yrdg.yaml \
    --epochs 300 --patience 50 --batch 16 --lr0 1e-4 \
    --alpha 2.0 --temperature 4.0 --beta 5.0 --tau 0.0025 \
    --name lpsd_detr_yrdg

# FloW-Img (1 class, automatic implicit-background binary KL distillation)
python train.py \
    --pruned-weights runs/prune/slamp_2.0x/weights/slamp_prune_2.0x.pt \
    --data configs/flow_img.yaml \
    --epochs 150 --patience 35 --batch 16 --lr0 1e-4 \
    --alpha 2.0 --temperature 4.0 --beta 5.0 --tau 0.0025 \
    --name lpsd_detr_flow_img
```

Or run Stage 1 + Stage 2 end-to-end from a trained native RT-DETR baseline via `--baseline-weights path/to/rtdetr_baseline.pt`.

---

## License

This project is released under the [MIT License](LICENSE).
