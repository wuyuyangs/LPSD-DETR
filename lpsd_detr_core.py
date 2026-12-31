"""
LPSD-DETR Core Implementation
=============================
Official PyTorch implementation of the two core components of LPSD-DETR
built directly on native RT-DETR (without modifying the core network topology):

1. S-LAMP (Structure-Contribution Layer-Adaptive Magnitude-based Pruning, Eqs. 1-4):
   - Channel importance score via LAMP (Eq. 1)
   - Layer structure contribution C_l = mean(S^l) + std(S^l) (Eq. 2)
   - Layer redundancy weight r_l = 1 / (C_l + eps) (Eq. 3)
   - Adaptive layer-wise pruning ratio allocation P_l (Eq. 4)

2. Scale-Aware Cascaded Self-Distillation Compensation (Eqs. 5-8):
   - Top decoder layer (Layer 5) as stop-gradient internal teacher supervising
     preceding shallow decoder layers (Layer 0..4)
   - Scale-aware dynamic weight W_scale^k = (1 + alpha * I(A_k < tau)) * P_conf^k (Eq. 5)
   - Multi-class & single-class (implicit background [z, 0]^T) temperature-scaled
     KL divergence classification distillation L_cls^l (Eq. 6)
   - Native L1 + GIoU bounding-box regression distillation L_box^l (Eq. 7)
   - Joint optimization objective L_total = L_GT + beta * sum_l (L_cls^l + L_box^l) (Eq. 8)
"""

from __future__ import annotations

import csv
import gc
import inspect
import json
import os
import platform
from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

import dill as pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_pruning as tp
from thop import profile

from ultralytics.cfg import get_cfg
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.utils.loss import RTDETRDetectionLoss
from ultralytics.nn.modules import AIFI, RTDETRDecoder
from ultralytics.nn.modules.conv import RepConv
from ultralytics.utils import LOGGER, RANK, colorstr
from ultralytics.utils.metrics import bbox_iou

try:
    from ultralytics.utils.torch_utils import get_num_params, unwrap_model
except ImportError:
    from ultralytics.utils.torch_utils import de_parallel as unwrap_model
    from ultralytics.utils.torch_utils import get_num_params

_BBOX_IOU_PARAMS = set(inspect.signature(bbox_iou).parameters.keys())


def _pure_bbox_iou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = True,
    GIoU: bool = False,
) -> torch.Tensor:
    """Compute standard IoU or GIoU safely across both upstream and custom Ultralytics builds."""
    kwargs: dict[str, Any] = {
        "xywh": xywh,
        "GIoU": GIoU,
        "DIoU": False,
        "CIoU": False,
    }
    if "SDIoU" in _BBOX_IOU_PARAMS:
        kwargs["SDIoU"] = False
    if "FSIoU" in _BBOX_IOU_PARAMS:
        kwargs["FSIoU"] = False
    return bbox_iou(box1, box2, **kwargs)


def remove_all_hooks(model: nn.Module) -> None:
    """Clear all forward/backward hooks and THOP profiling buffers from a model."""
    for m in model.modules():
        if hasattr(m, "_forward_hooks"):
            m._forward_hooks.clear()
        if hasattr(m, "_forward_pre_hooks"):
            m._forward_pre_hooks.clear()
        if hasattr(m, "_backward_hooks"):
            m._backward_hooks.clear()
        if hasattr(m, "total_ops"):
            delattr(m, "total_ops")
        if hasattr(m, "total_params"):
            delattr(m, "total_params")


def extract_tensors(obj: Any) -> list[torch.Tensor]:
    """Recursively extract all tensors from nested RT-DETR outputs (ignoring None entries)."""
    if torch.is_tensor(obj):
        return [obj]
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            out.extend(extract_tensors(item))
        return out
    if isinstance(obj, dict):
        out = []
        for item in obj.values():
            out.extend(extract_tensors(item))
        return out
    return []


def count_flops_and_params(model: nn.Module, example_inputs: torch.Tensor) -> tuple[float, int]:
    """Compute FLOPs (2 * MACs) and parameter count cleanly via THOP on a cloned copy."""
    m_copy = deepcopy(model).eval()
    remove_all_hooks(m_copy)
    macs, _ = profile(m_copy, inputs=(example_inputs,), verbose=False)
    params = get_num_params(m_copy)
    del m_copy
    return float(macs * 2.0), int(params)


class RepConvPruner(tp.pruner.BasePruningFunc):
    """Structural channel pruner for Ultralytics RepConv blocks inside RepC3."""

    TARGET_MODULES = RepConv

    def prune_out_channels(self, layer: RepConv, idxs: Sequence[int]):
        layer.c2 = layer.c2 - len(idxs)
        tp.prune_conv_out_channels(layer.conv1.conv, idxs)
        tp.prune_conv_out_channels(layer.conv2.conv, idxs)
        tp.prune_batchnorm_out_channels(layer.conv1.bn, idxs)
        tp.prune_batchnorm_out_channels(layer.conv2.bn, idxs)
        return layer

    def prune_in_channels(self, layer: RepConv, idxs: Sequence[int]):
        layer.c1 = layer.c1 - len(idxs)
        tp.prune_conv_in_channels(layer.conv1.conv, idxs)
        tp.prune_conv_in_channels(layer.conv2.conv, idxs)
        return layer

    def get_out_channels(self, layer: RepConv) -> int:
        return layer.c2

    def get_in_channels(self, layer: RepConv) -> int:
        return layer.c1

    def get_in_channel_groups(self, layer: RepConv) -> int:
        return layer.g

    def get_out_channel_groups(self, layer: RepConv) -> int:
        return layer.g


def run_structural_pruning(
    baseline_weights: str | Path,
    output_dir: str | Path,
    method: str = "slamp",
    speed_up: float = 2.0,
    base_pruning_ratio: float | None = None,
    max_pruning_ratio: float | None = None,
    iterative_steps: int = 50,
    round_to: int = 8,
    imgsz: int = 640,
    eps: float = 1e-6,
    device: str = "cuda:0",
    ckpt_filename: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Execute structural channel pruning (l1, group_norm, lamp, or slamp) directly on native
    RT-DETR until the target FLOPs speed_up ratio is reached.
    """
    from ultralytics import RTDETR

    method = method.lower()
    assert method in {"l1", "group_norm", "lamp", "slamp"}, f"Unsupported pruning method: {method}"

    if base_pruning_ratio is None:
        base_pruning_ratio = 0.55 if speed_up <= 2.0 else 0.92
    if max_pruning_ratio is None:
        if method == "slamp":
            max_pruning_ratio = 0.88 if speed_up <= 2.0 else 0.96
        else:
            max_pruning_ratio = 0.95

    output_dir = Path(output_dir)
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    det = RTDETR(str(baseline_weights))
    model = deepcopy(det.model).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(True)

    example_inputs = torch.randn(1, 3, imgsz, imgsz, device=dev)
    ori_flops, ori_params = count_flops_and_params(model, example_inputs)

    base_fused = deepcopy(model).eval()
    remove_all_hooks(base_fused)
    for p in base_fused.parameters():
        p.requires_grad_(False)
    base_fused.fuse()
    ori_fused_flops, ori_fused_params = count_flops_and_params(base_fused, example_inputs)
    del base_fused

    customized_pruners = {RepConv: RepConvPruner()}
    ignored_layers = [m for _, m in model.named_modules() if isinstance(m, (AIFI, RTDETRDecoder))]
    ignored_expanded = []
    for layer in ignored_layers:
        ignored_expanded.extend(list(layer.modules()))

    root_types = [torch.nn.Conv2d, torch.nn.Linear, RepConv]
    mod2name = {m: n for n, m in model.named_modules()}

    dg = tp.DependencyGraph().build_dependency(
        model,
        example_inputs=example_inputs,
        customized_pruners=customized_pruners,
        output_transform=extract_tensors,
    )
    lamp_for_stats = tp.importance.LAMPImportance(p=2)
    groups_meta = []
    for group in dg.get_all_groups(ignored_layers=ignored_expanded, root_module_types=root_types):
        root_m = group[0][0].target.module
        scores = lamp_for_stats(group)
        if scores is None or scores.numel() == 0:
            continue
        # Eq. (1): LAMPImportance(p=2) computes S_c^l; Eq. (2): C_l = mean(S^l) + std(S^l)
        mean_s = float(scores.mean().item())
        std_s = float(scores.std(unbiased=False).item())
        c_l = mean_s + std_s
        # Eq. (3): r_l = 1 / (C_l + eps)
        r_l = 1.0 / (c_l + eps)
        groups_meta.append(
            {
                "name": mod2name.get(root_m, str(type(root_m))),
                "module": root_m,
                "init_channels": int(scores.numel()),
                "mean_s": mean_s,
                "std_s": std_s,
                "C_l": c_l,
                "r_l": r_l,
            }
        )

    # Eq. (4): P_l = P * r_l / ((1/M) * sum_k r_k)
    mean_r = sum(g["r_l"] for g in groups_meta) / len(groups_meta)
    pruning_ratio_dict = {}
    for g in groups_meta:
        rel_factor = g["r_l"] / mean_r
        p_l = min(max_pruning_ratio, base_pruning_ratio * rel_factor)
        g["relative_redundancy"] = rel_factor
        g["target_ratio_at_base_P"] = p_l
        if method == "slamp":
            pruning_ratio_dict[g["module"]] = p_l

    if method == "slamp":
        imp = tp.importance.LAMPImportance(p=2)
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs,
            importance=imp,
            global_pruning=False,
            pruning_ratio=base_pruning_ratio,
            pruning_ratio_dict=pruning_ratio_dict,
            max_pruning_ratio=max_pruning_ratio,
            iterative_steps=iterative_steps,
            ignored_layers=ignored_layers,
            customized_pruners=customized_pruners,
            round_to=round_to,
            root_module_types=root_types,
            output_transform=extract_tensors,
        )
    elif method == "lamp":
        imp = tp.importance.LAMPImportance(p=2)
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs,
            importance=imp,
            global_pruning=True,
            pruning_ratio=1.0,
            max_pruning_ratio=max_pruning_ratio,
            iterative_steps=iterative_steps,
            ignored_layers=ignored_layers,
            customized_pruners=customized_pruners,
            round_to=round_to,
            root_module_types=root_types,
            output_transform=extract_tensors,
        )
    elif method == "l1":
        imp = tp.importance.MagnitudeImportance(p=1)
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs,
            importance=imp,
            global_pruning=True,
            pruning_ratio=1.0,
            max_pruning_ratio=max_pruning_ratio,
            iterative_steps=iterative_steps,
            ignored_layers=ignored_layers,
            customized_pruners=customized_pruners,
            round_to=round_to,
            root_module_types=root_types,
            output_transform=extract_tensors,
        )
    else:  # group_norm
        imp = tp.importance.GroupNormImportance(p=2)
        pruner = tp.pruner.GroupNormPruner(
            model,
            example_inputs,
            importance=imp,
            global_pruning=True,
            pruning_ratio=1.0,
            max_pruning_ratio=max_pruning_ratio,
            iterative_steps=iterative_steps,
            ignored_layers=ignored_layers,
            customized_pruners=customized_pruners,
            round_to=round_to,
            root_module_types=root_types,
            output_transform=extract_tensors,
        )

    LOGGER.info(
        colorstr(
            f"[LPSD-DETR | {method.upper()}] Starting iterative pruning on {len(groups_meta)} groups "
            f"(target speed_up={speed_up:.2f}x, Unfused={ori_flops/1e9:.2f}G/{ori_params/1e6:.2f}M, "
            f"Fused={ori_fused_flops/1e9:.2f}G/{ori_fused_params/1e6:.2f}M)..."
        )
    )

    step_history = []
    achieved_su = 1.0
    cur_flops, cur_params = ori_flops, ori_params
    for step in range(1, iterative_steps + 1):
        pruner.step(interactive=False)
        cur_flops, cur_params = count_flops_and_params(model, example_inputs)
        achieved_su = ori_flops / cur_flops
        step_history.append(
            {
                "step": step,
                "unfused_gflops": round(cur_flops / 1e9, 4),
                "unfused_params_m": round(cur_params / 1e6, 4),
                "speed_up": round(achieved_su, 4),
            }
        )
        LOGGER.info(
            f"[{method.upper()}] Step {step:02d}/{iterative_steps}: "
            f"Unfused GFLOPs={cur_flops/1e9:.3f} ({cur_flops/ori_flops*100:.1f}%), "
            f"Params={cur_params/1e6:.3f}M ({cur_params/ori_params*100:.1f}%), "
            f"speed_up={achieved_su:.4f}x"
        )
        if achieved_su >= speed_up:
            break

    layer_records = []
    for g in groups_meta:
        m = g["module"]
        if isinstance(m, RepConv):
            pruned_ch = int(m.c2)
        elif isinstance(m, nn.Conv2d):
            pruned_ch = int(m.out_channels)
        elif isinstance(m, nn.Linear):
            pruned_ch = int(m.out_features)
        else:
            pruned_ch = g["init_channels"]
        layer_records.append(
            {
                "layer": g["name"],
                "init_channels": g["init_channels"],
                "pruned_channels": pruned_ch,
                "retention_rate": round(pruned_ch / g["init_channels"], 4),
                "pruning_rate": round(1.0 - pruned_ch / g["init_channels"], 4),
                "C_l": round(g["C_l"], 6),
                "r_l": round(g["r_l"], 6),
                "relative_redundancy": round(g["relative_redundancy"], 4),
            }
        )
    layer_records.sort(key=lambda x: x["layer"])

    fused_test = deepcopy(model).eval()
    remove_all_hooks(fused_test)
    for p in fused_test.parameters():
        p.requires_grad_(False)
    fused_test.fuse()
    pruned_fused_flops, pruned_fused_params = count_flops_and_params(fused_test, example_inputs)
    del fused_test

    remove_all_hooks(model)
    fname = ckpt_filename or f"{method}_prune_{speed_up:.1f}x.pt"
    prune_ckpt_path = weights_dir / fname
    ckpt = {"model": deepcopy(unwrap_model(model)).cpu(), "ema": None}
    torch.save(ckpt, prune_ckpt_path, pickle_module=pickle)

    summary = {
        "method": method,
        "baseline_weights": str(baseline_weights),
        "pruned_weights": str(prune_ckpt_path),
        "target_speed_up": speed_up,
        "achieved_unfused_speed_up": round(achieved_su, 4),
        "achieved_fused_speed_up": round(ori_fused_flops / pruned_fused_flops, 4),
        "baseline_unfused_gflops": round(ori_flops / 1e9, 3),
        "baseline_unfused_params": ori_params,
        "baseline_fused_gflops": round(ori_fused_flops / 1e9, 3),
        "baseline_fused_params": ori_fused_params,
        "pruned_unfused_gflops": round(cur_flops / 1e9, 3),
        "pruned_unfused_params": cur_params,
        "pruned_unfused_params_m": round(cur_params / 1e6, 2),
        "pruned_fused_gflops": round(pruned_fused_flops / 1e9, 3),
        "pruned_fused_params": pruned_fused_params,
        "pruned_fused_params_m": round(pruned_fused_params / 1e6, 2),
        "param_reduction_pct": round((1.0 - pruned_fused_params / ori_fused_params) * 100.0, 2),
        "gflops_reduction_pct": round((1.0 - pruned_fused_flops / ori_fused_flops) * 100.0, 2),
        "steps_taken": len(step_history),
        "step_history": step_history,
    }

    with open(output_dir / "prune_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    if method == "slamp" and abs(speed_up - 2.0) < 1e-6:
        with open(output_dir / "slamp_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(output_dir / "layer_retention.json", "w", encoding="utf-8") as f:
        json.dump(layer_records, f, indent=2, ensure_ascii=False)
    if layer_records:
        with open(output_dir / "layer_retention.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(layer_records[0].keys()))
            writer.writeheader()
            writer.writerows(layer_records)

    LOGGER.info(
        colorstr(
            f"[LPSD-DETR | {method.upper()}] Done! Fused RT-DETR: "
            f"{ori_fused_params/1e6:.2f}M -> {pruned_fused_params/1e6:.2f}M "
            f"(-{summary['param_reduction_pct']:.1f}%), "
            f"GFLOPs: {ori_fused_flops/1e9:.1f} -> {pruned_fused_flops/1e9:.1f} "
            f"(-{summary['gflops_reduction_pct']:.1f}%). Saved to {prune_ckpt_path}"
        )
    )
    del det, model, dg, pruner, example_inputs, groups_meta
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return prune_ckpt_path, summary


def run_slamp_pruning(
    baseline_weights: str | Path,
    output_dir: str | Path,
    speed_up: float = 2.0,
    base_pruning_ratio: float | None = None,
    max_pruning_ratio: float | None = None,
    iterative_steps: int = 50,
    round_to: int = 8,
    imgsz: int = 640,
    eps: float = 1e-6,
    device: str = "cuda:0",
) -> tuple[Path, dict[str, Any]]:
    """Convenience wrapper for S-LAMP structured channel pruning (Eqs. 1-4)."""
    return run_structural_pruning(
        baseline_weights=baseline_weights,
        output_dir=output_dir,
        method="slamp",
        speed_up=speed_up,
        base_pruning_ratio=base_pruning_ratio,
        max_pruning_ratio=max_pruning_ratio,
        iterative_steps=iterative_steps,
        round_to=round_to,
        imgsz=imgsz,
        eps=eps,
        device=device,
        ckpt_filename=f"slamp_prune_{speed_up:.1f}x.pt",
    )


class PureRTDETRDetectionLoss(RTDETRDetectionLoss):
    """Standard native RT-DETR ground-truth detection loss using pure IoU + L1 + GIoU."""

    def _get_loss(
        self,
        pred_bboxes: torch.Tensor,
        pred_scores: torch.Tensor,
        gt_bboxes: torch.Tensor,
        gt_cls: torch.Tensor,
        gt_groups: list[int],
        masks: torch.Tensor | None = None,
        gt_mask: torch.Tensor | None = None,
        postfix: str = "",
        match_indices: list[tuple] | None = None,
    ) -> dict[str, torch.Tensor]:
        if match_indices is None:
            match_indices = self.matcher(
                pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, masks=masks, gt_mask=gt_mask
            )

        idx, gt_idx = self._get_index(match_indices)
        pred_bboxes, gt_bboxes = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        gt_scores = torch.zeros([bs, nq], device=pred_scores.device)
        if len(gt_bboxes):
            gt_scores[idx] = (
                _pure_bbox_iou(pred_bboxes.detach(), gt_bboxes, xywh=True, GIoU=False)
                .clamp(0.0, 1.0)
                .squeeze(-1)
            )

        return {
            **self._get_loss_class(pred_scores, targets, gt_scores, len(gt_bboxes), postfix),
            **self._get_loss_bbox(pred_bboxes, gt_bboxes, postfix),
        }

    def _get_loss_bbox(
        self, pred_bboxes: torch.Tensor, gt_bboxes: torch.Tensor, postfix: str = ""
    ) -> dict[str, torch.Tensor]:
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"
        loss = {}
        if len(gt_bboxes) == 0:
            loss[name_bbox] = torch.tensor(0.0, device=self.device)
            loss[name_giou] = torch.tensor(0.0, device=self.device)
            return loss

        loss[name_bbox] = self.loss_gain["bbox"] * F.l1_loss(pred_bboxes, gt_bboxes, reduction="sum") / len(gt_bboxes)
        loss[name_giou] = 1.0 - _pure_bbox_iou(pred_bboxes, gt_bboxes, xywh=True, GIoU=True)
        loss[name_giou] = loss[name_giou].sum() / len(gt_bboxes)
        loss[name_giou] = self.loss_gain["giou"] * loss[name_giou]
        return {k: v.squeeze() for k, v in loss.items()}


class ScaleAwareCascadedSelfDistillLoss(nn.Module):
    """
    Scale-Aware Cascaded Self-Distillation Compensation Module (Eqs. 5-8).

    - Top decoder layer (Layer 5) acts as stop-gradient internal teacher (.detach()).
    - Preceding decoder layers (Layer 0..4) act as student group.
    - Eq. (5): W_scale^k = (1 + alpha * I(A_k < tau)) * P_conf^k, tau = 0.0025.
    - Eq. (6): Temperature-scaled KL divergence (supports both multi-class N_c > 1 and
      single-class N_c = 1 via implicit-background logit augmentation [z, 0]^T in R^2).
    - Eq. (7): Native RT-DETR L1 + GIoU regression distillation (lambda1=5.0, lambda2=2.0).
    - Eq. (8): Weighted sum scaled by beta=5.0 across student layers l = 0..L-2.
    """

    def __init__(
        self,
        alpha: float = 2.0,
        temperature: float = 4.0,
        eps_area: float = (32.0 / 640.0) ** 2,
        lambda1: float = 5.0,
        lambda2: float = 2.0,
        beta: float = 5.0,
        weight_mode: str = "scale_aware",
    ):
        super().__init__()
        assert weight_mode in {"scale_aware", "cascaded_only", "equal_weight"}, (
            f"Invalid weight_mode: {weight_mode}"
        )
        self.alpha = alpha
        self.temperature = temperature
        self.eps_area = eps_area
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.beta = beta
        self.weight_mode = weight_mode

    def forward(
        self,
        match_dec_bboxes: torch.Tensor,  # (L=6, B, N=300, 4) normalized cxcywh
        match_dec_scores: torch.Tensor,  # (L=6, B, N=300, N_c) raw logits
        num_gts: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del num_gts
        num_layers, bs, num_queries, _ = match_dec_bboxes.shape
        assert num_layers >= 2, f"Expected >=2 decoder layers for cascaded self-distillation, got {num_layers}"

        # Internal teacher: top decoder layer (Layer 5) with gradient truncation
        z_t = match_dec_scores[-1].detach().float()  # (B, N, N_c)
        b_t = match_dec_bboxes[-1].detach().float()  # (B, N, 4)

        # Compute teacher foreground confidence P_conf^k before single-class logit augmentation
        p_conf = z_t.sigmoid().max(dim=-1)[0]  # (B, N)
        if self.weight_mode == "scale_aware":
            # Eq. (5): W_scale^k = (1 + alpha * I(A_k < tau)) * P_conf^k
            rel_area = b_t[..., 2].clamp(min=0.0) * b_t[..., 3].clamp(min=0.0)  # (B, N)
            is_small = (rel_area < self.eps_area).to(z_t.dtype)
            w_scale = (1.0 + self.alpha * is_small) * p_conf  # (B, N)
        elif self.weight_mode == "cascaded_only":
            # Cascaded self-distillation without small-object scale amplification (alpha = 0)
            w_scale = p_conf
        else:
            # Uniform equal-weight distillation across all object queries
            w_scale = p_conf.mean().expand_as(p_conf)

        norm_denom = float(bs * num_queries)

        T = self.temperature
        z_s = match_dec_scores[:-1].float()  # (L-1, B, N, N_c)
        b_s = match_dec_bboxes[:-1].float()  # (L-1, B, N, 4)
        s_layers = z_s.shape[0]
        w_bcast = w_scale.unsqueeze(0)  # (1, B, N)

        # Eq. (6): For single-class detection (N_c = 1), augment logits with implicit background 0
        # so z_tilde = [z, 0]^T in R^2 preserves temperature-scaled foreground-background KL.
        if z_t.shape[-1] == 1:
            z_t = torch.cat([z_t, torch.zeros_like(z_t)], dim=-1)
            z_s = torch.cat([z_s, torch.zeros_like(z_s)], dim=-1)

        p_t_soft = F.softmax(z_t / T, dim=-1)
        log_p_s = F.log_softmax(z_s / T, dim=-1)
        kl_per_query = F.kl_div(
            log_p_s, p_t_soft.unsqueeze(0).expand_as(log_p_s), reduction="none"
        ).sum(dim=-1)  # (L-1, B, N)
        total_cls_kd = (w_bcast * (T * T) * kl_per_query).sum() / norm_denom

        # Eq. (7): L_box^l = (1/N) * sum_k W_scale^k * (lambda1 * ||b_s - b_t||_1 + lambda2 * L_GIoU)
        b_t_exp = b_t.unsqueeze(0).expand_as(b_s)
        l1_per_query = F.l1_loss(b_s, b_t_exp, reduction="none").sum(dim=-1)  # (L-1, B, N)
        giou_per_query = (
            1.0 - _pure_bbox_iou(b_s.reshape(-1, 4), b_t_exp.reshape(-1, 4), xywh=True, GIoU=True)
        ).view(s_layers, bs, num_queries)
        total_box_kd = (w_bcast * (self.lambda1 * l1_per_query + self.lambda2 * giou_per_query)).sum() / norm_denom

        # Eq. (8): beta * sum_{l=0}^{L-2} (L_cls^l + L_box^l)
        kd_total = self.beta * (total_cls_kd + total_box_kd)
        return kd_total, total_cls_kd.detach(), total_box_kd.detach()


def attach_lpsd_rtdetr_loss(
    model: nn.Module,
    sd_enabled: bool = True,
    alpha: float = 2.0,
    temperature: float = 4.0,
    eps_area: float = (32.0 / 640.0) ** 2,
    lambda1: float = 5.0,
    lambda2: float = 2.0,
    beta: float = 5.0,
    weight_mode: str = "scale_aware",
) -> nn.Module:
    """
    Bind PureRTDETRDetectionLoss and optional ScaleAwareCascadedSelfDistillLoss onto an
    RTDETRDetectionModel instance (active only during training; inference and saved checkpoints
    remain 100% standard Ultralytics RTDETRDetectionModel).
    """
    model.criterion = PureRTDETRDetectionLoss(nc=model.nc, use_vfl=True)
    sd_module = (
        ScaleAwareCascadedSelfDistillLoss(
            alpha=alpha,
            temperature=temperature,
            eps_area=eps_area,
            lambda1=lambda1,
            lambda2=lambda2,
            beta=beta,
            weight_mode=weight_mode,
        )
        if sd_enabled
        else None
    )

    def lpsd_loss_fn(batch: dict[str, Any], preds: Any = None):
        if not hasattr(model, "criterion") or not isinstance(model.criterion, PureRTDETRDetectionLoss):
            model.criterion = PureRTDETRDetectionLoss(nc=model.nc, use_vfl=True)

        img = batch["img"]
        bs = img.shape[0]
        batch_idx = batch["batch_idx"]
        batch_idx_long = batch_idx.to(dtype=torch.long).view(-1)
        gt_groups = torch.bincount(batch_idx_long, minlength=bs).tolist() if batch_idx_long.numel() else [0] * bs
        targets = {
            "cls": batch["cls"].to(img.device, dtype=torch.long, non_blocking=True).view(-1),
            "bboxes": batch["bboxes"].to(device=img.device, non_blocking=True),
            "batch_idx": batch_idx_long.to(img.device, non_blocking=True),
            "gt_groups": gt_groups,
        }

        if preds is None:
            preds = model.predict(img, batch=targets)
        dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds if model.training else preds[1]
        if dn_meta is None:
            dn_bboxes, dn_scores = None, None
            match_dec_bboxes, match_dec_scores = dec_bboxes, dec_scores
        else:
            dn_bboxes, match_dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
            dn_scores, match_dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)

        all_bboxes = torch.cat([enc_bboxes.unsqueeze(0), match_dec_bboxes])  # (7, B, 300, 4)
        all_scores = torch.cat([enc_scores.unsqueeze(0), match_dec_scores])  # (7, B, 300, N_c)

        gt_loss_dict = model.criterion(
            (all_bboxes, all_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta
        )
        loss_gt = sum(gt_loss_dict.values())

        if model.training and sd_module is not None:
            kd_loss, kd_cls, kd_box = sd_module(
                match_dec_bboxes, match_dec_scores, num_gts=targets["bboxes"].shape[0]
            )
            total_loss = loss_gt + kd_loss
            model._last_kd_stats = (loss_gt.detach(), kd_loss.detach(), kd_cls, kd_box)
        else:
            total_loss = loss_gt
            if model.training:
                model._last_kd_stats = (loss_gt.detach(), 0.0, 0.0, 0.0)

        loss_items = torch.as_tensor(
            [gt_loss_dict[k].detach() for k in ["loss_giou", "loss_class", "loss_bbox"]],
            device=img.device,
        )
        return total_loss, loss_items

    model._lpsd_custom_loss = lpsd_loss_fn
    orig_loss_method = model.loss

    def dispatched_loss(batch: dict[str, Any], preds: Any = None):
        if hasattr(model, "_lpsd_custom_loss") and model._lpsd_custom_loss is not None:
            return model._lpsd_custom_loss(batch, preds=preds)
        return orig_loss_method(batch, preds=preds)

    model.loss = dispatched_loss
    return model


class LPSDDETRSelfDistillTrainer(RTDETRTrainer):
    """
    Trainer for S-LAMP pruned RT-DETR with Scale-Aware Cascaded Self-Distillation.
    Enforces RT-DETR gradient norm clipping (max_norm=0.1) and saves standard Ultralytics
    RTDETRDetectionModel checkpoints with zero custom pickle dependencies.
    """

    def __init__(
        self,
        sd_enabled: bool = True,
        sd_alpha: float = 2.0,
        sd_temperature: float = 4.0,
        sd_eps_area: float = (32.0 / 640.0) ** 2,
        sd_lambda1: float = 5.0,
        sd_lambda2: float = 2.0,
        sd_beta: float = 5.0,
        sd_weight_mode: str = "scale_aware",
        overrides: dict[str, Any] | None = None,
        _callbacks=None,
    ):
        self.sd_cfg = {
            "sd_enabled": sd_enabled,
            "alpha": sd_alpha,
            "temperature": sd_temperature,
            "eps_area": sd_eps_area,
            "lambda1": sd_lambda1,
            "lambda2": sd_lambda2,
            "beta": sd_beta,
            "weight_mode": sd_weight_mode,
        }
        super().__init__(overrides=overrides, _callbacks=_callbacks)

    def check_resume(self, overrides):
        resume = self.args.resume
        if resume:
            last = Path(resume) if isinstance(resume, (str, Path)) and Path(resume).exists() else None
            if last is None:
                raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
            ckpt = torch.load(last, map_location="cpu", weights_only=False)
            ckpt_args = ckpt.get("train_args", {})
            self.args = get_cfg(ckpt_args)
            self.args.model = self.args.resume = str(last)
            if overrides:
                for k in ("imgsz", "batch", "device", "close_mosaic", "patience", "epochs"):
                    if k in overrides:
                        setattr(self.args, k, overrides[k])
            self.resume = True
        else:
            self.resume = False

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        if str(self.args.model).endswith((".yaml", ".yml")):
            return super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        ckpt = torch.load(self.args.model, map_location=self.device, weights_only=False)
        model = (ckpt["ema"] if ckpt.get("ema") else ckpt["model"]).float()
        remove_all_hooks(model)
        for p in model.parameters():
            p.requires_grad_(True)
        LOGGER.info(colorstr("[LPSD-DETR] Loaded S-LAMP pruned model for training:"))
        model.info(detailed=False, verbose=verbose and RANK in (-1, 0))
        return model

    def setup_model(self):
        if isinstance(self.model, torch.nn.Module):
            return None
        if str(self.args.model).endswith((".yaml", ".yml")):
            return super().setup_model()
        ckpt = torch.load(self.args.model, map_location=self.device, weights_only=False)
        model = (ckpt["ema"] if ckpt.get("ema") else ckpt["model"]).float()
        remove_all_hooks(model)
        for p in model.parameters():
            p.requires_grad_(True)
        LOGGER.info(colorstr("[LPSD-DETR] Loaded S-LAMP pruned model for training:"))
        model.info(detailed=False, verbose=RANK in (-1, 0))
        self.model = model
        return ckpt if self.resume else None

    def optimizer_step(self):
        """Perform a single optimizer step with RT-DETR gradient clipping (max_norm=0.1) and EMA update."""
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def _load_checkpoint_state(self, ckpt):
        if ckpt.get("optimizer") is not None:
            n_fixed = n_total = 0
            for state in ckpt["optimizer"].get("state", {}).values():
                was_fp16 = any(
                    isinstance(v, torch.Tensor) and v.dtype == torch.float16 for k, v in state.items() if k != "step"
                )
                for k, v in list(state.items()):
                    if k != "step" and isinstance(v, torch.Tensor) and v.dtype == torch.float16:
                        state[k] = v.float()
                if was_fp16 and "exp_avg" in state and "exp_avg_sq" in state:
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    bad = v <= 0
                    n_fixed += int(bad.sum())
                    n_total += v.numel()
                    state["exp_avg_sq"] = torch.where(bad, m * m, v)
            if n_total:
                LOGGER.warning(
                    f"[LPSD-DETR] Repaired FP16-underflowed Adam exp_avg_sq: {n_fixed}/{n_total} "
                    f"({n_fixed / n_total * 100:.2f}%) entries reset to exp_avg^2"
                )
        super()._load_checkpoint_state(ckpt)

    def _setup_train(self, *args, **kwargs):
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        omp = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
        if omp and omp.isdigit():
            torch.set_num_threads(max(1, int(omp)))
        super()._setup_train(*args, **kwargs)
        attach_lpsd_rtdetr_loss(unwrap_model(self.model), **self.sd_cfg)
        if self.ema and getattr(self.ema, "ema", None) is not None:
            self.ema.ema.criterion = PureRTDETRDetectionLoss(nc=self.ema.ema.nc, use_vfl=True)
        if self.resume and self.best.exists():
            best_ckpt = torch.load(self.best, map_location="cpu", weights_only=False)
            self.stopper.best_fitness = float(best_ckpt.get("best_fitness", self.best_fitness or 0.0))
            self.stopper.best_epoch = int(best_ckpt["epoch"]) + 1
            LOGGER.info(
                colorstr(
                    f"[LPSD-DETR] Resumed EarlyStopping state from best.pt: "
                    f"best_epoch={self.stopper.best_epoch}, best_fitness={self.stopper.best_fitness:.5f}"
                )
            )
        if self.sd_cfg["sd_enabled"]:
            LOGGER.info(
                colorstr(
                    f"[LPSD-DETR] Attached Scale-Aware Cascaded Self-Distillation "
                    f"(mode={self.sd_cfg['weight_mode']}): alpha={self.sd_cfg['alpha']}, "
                    f"T={self.sd_cfg['temperature']}, tau={self.sd_cfg['eps_area']:.5f}, "
                    f"beta={self.sd_cfg['beta']}"
                )
            )
        else:
            LOGGER.info(colorstr("[LPSD-DETR] Pure GT fine-tuning mode (Self-Distillation disabled)."))

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        from ultralytics.data.build import build_dataloader
        from ultralytics.utils.torch_utils import torch_distributed_zero_first

        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        if mode == "val":
            batch_size = min(batch_size, self.batch_size)
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train" and not getattr(dataset, "rect", False)
        is_wsl = "microsoft" in platform.uname().release.lower()
        nw = self.args.workers if mode == "train" else min(int(self.args.workers), 2)
        return build_dataloader(
            dataset,
            batch=batch_size,
            workers=nw,
            shuffle=shuffle,
            rank=rank,
            drop_last=getattr(self.args, "compile", False) and mode == "train",
            pin_memory=not is_wsl,
        )

    def validate(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if self.ema and getattr(self.ema, "ema", None) is not None:
            if not isinstance(getattr(self.ema.ema, "criterion", None), PureRTDETRDetectionLoss):
                self.ema.ema.criterion = PureRTDETRDetectionLoss(nc=self.ema.ema.nc, use_vfl=True)
        return super().validate()

    def save_model(self):
        """Strip custom loss closures before pickling so checkpoints load natively in Ultralytics."""
        raw_m = unwrap_model(self.model)
        saved_loss = raw_m.__dict__.pop("loss", None)
        saved_custom = raw_m.__dict__.pop("_lpsd_custom_loss", None)
        saved_crit = raw_m._modules.pop("criterion", None) or raw_m.__dict__.pop("criterion", None)
        saved_stats = raw_m.__dict__.pop("_last_kd_stats", None)
        ema_m = getattr(self.ema, "ema", None) if self.ema else None
        saved_ema_crit = (
            (ema_m._modules.pop("criterion", None) or ema_m.__dict__.pop("criterion", None))
            if ema_m is not None
            else None
        )
        import ultralytics.engine.trainer as ul_trainer

        orig_fp16_conv = getattr(ul_trainer, "convert_optimizer_state_dict_to_fp16", None)
        if orig_fp16_conv is not None:
            ul_trainer.convert_optimizer_state_dict_to_fp16 = lambda sd: sd
        try:
            super().save_model()
        finally:
            if orig_fp16_conv is not None:
                ul_trainer.convert_optimizer_state_dict_to_fp16 = orig_fp16_conv
            if saved_crit is not None:
                raw_m.criterion = saved_crit
            if saved_custom is not None:
                raw_m._lpsd_custom_loss = saved_custom
            if saved_loss is not None:
                raw_m.loss = saved_loss
            if saved_stats is not None:
                raw_m._last_kd_stats = saved_stats
            if ema_m is not None and saved_ema_crit is not None:
                ema_m.criterion = saved_ema_crit
