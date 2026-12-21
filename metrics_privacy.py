"""
metrics_privacy.py

Dual Evaluation Suite (Utility/Fairness + Privacy/Security + Edge Efficiency):
  1. Monitoring Utility & Fairness (across retain clients k != u):
       - Mean Accuracy (%)
       - Macro-F1 (%)
       - Worst-Client Accuracy (%)
  2. Membership Inference Attack (MIA) on target client u:
       - Cross-entropy loss distribution on u's Train (member=1) vs Test (non-member=0)
       - 5-fold StratifiedKFold Logistic Regression classifier on balanced samples
       - Overall MIA accuracy (%) + Per-Modality MIA accuracy (%)
  3. Backdoor Erasure:
       - Attack Success Rate (ASR, %) on triggered non-target test samples of client u
  4. Edge System Efficiency:
       - Parameter count (total / shared / local)
       - Single-sample CPU forward inference latency (ms)
       - Unlearning + recovery communication volume (MB)
       - Wall-clock speedup relative to Retrain
  5. Markdown & CSV report generation.
"""

from __future__ import annotations

import copy
import csv
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from data_loader import ClientDatasetBundle, MultimodalTimeSeriesDataset
from fl_core import FLServerState, load_into_model
from models import MultimodalDecoupledCNN


@dataclass
class MethodEvalReport:
    method_name: str
    retain_mean_acc: float
    retain_macro_f1: float
    worst_client_acc: float
    mia_acc: float
    mia_gap: float
    modality_mia: Dict[str, float]
    backdoor_asr: float
    total_params: int
    cpu_latency_ms: float
    unlearn_comm_mb: float
    wall_time_s: float
    speedup_vs_retrain: Optional[float]
    notes: str = ""


def _average_retain_heads(
    local_heads: Dict[int, Dict[str, torch.Tensor]],
    retain_ids: Sequence[int],
) -> Optional[Dict[str, torch.Tensor]]:
    """Average retain clients' local heads as a target-free reference probe head."""
    available = [cid for cid in retain_ids if cid in local_heads]
    if not available:
        return None
    avg_head: Dict[str, torch.Tensor] = {}
    for pname in local_heads[available[0]]:
        stacked = torch.stack([local_heads[cid][pname].float() for cid in available], dim=0)
        avg_head[pname] = stacked.mean(dim=0)
    return avg_head


def _predict_dataset(
    model: MultimodalDecoupledCNN,
    dataset: MultimodalTimeSeriesDataset,
    device: str,
    batch_size: int = 256,
    active_modality: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, per_sample_ce_loss) using zero-copy GPU-resident tensors."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="none")
    dev_obj = torch.device(device)
    n = len(dataset)
    x_all = {m: (t if t.device == dev_obj else t.to(dev_obj)) for m, t in dataset.data.items()}
    y_all = dataset.labels if dataset.labels.device == dev_obj else dataset.labels.to(dev_obj)

    y_preds: List[torch.Tensor] = []
    losses: List[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x_dev = {m: t[start:end] for m, t in x_all.items()}
            y_dev = y_all[start:end]
            logits = model(x_dev, active_modality=active_modality)
            losses.append(ce(logits, y_dev))
            y_preds.append(logits.argmax(dim=-1))

    return (
        y_all.detach().cpu().numpy(),
        torch.cat(y_preds, dim=0).cpu().numpy(),
        torch.cat(losses, dim=0).cpu().numpy(),
    )


def evaluate_retain_utility(
    model_template: MultimodalDecoupledCNN,
    state: FLServerState,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    use_decouple: bool,
    device: str,
) -> Tuple[float, float, float]:
    """Compute (mean_acc%, macro_f1%, worst_client_acc%) over retain clients k != target_client."""
    accs: List[float] = []
    f1s: List[float] = []
    work_model = copy.deepcopy(model_template).to(device)

    for c in clients:
        if c.client_id == target_client:
            continue
        head = state.local_heads.get(c.client_id) if use_decouple else None
        load_into_model(work_model, state.global_shared_params, state.global_shared_buffers, head)
        y_true, y_pred, _ = _predict_dataset(work_model, c.test_dataset, device=device)
        accs.append(float(accuracy_score(y_true, y_pred)) * 100.0)
        f1s.append(float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0)

    return float(np.mean(accs)), float(np.mean(f1s)), float(np.min(accs))


def compute_loss_mia_accuracy(
    train_losses: np.ndarray,
    test_losses: np.ndarray,
    seed: int = 42,
) -> float:
    """
    Balanced 1:1 Membership Inference Attack on per-sample cross-entropy loss
    using 5-fold StratifiedKFold CV.

    In each fold, fits a one-sided loss threshold classifier (`loss <= tau` => member=1)
    and LogisticRegression probability calibration on the training fold, ensuring the
    attacker follows the physical loss-memorization direction (lower loss => member).
    Ideal unlearned score is ~50.0% (random guess).
    """
    rng = np.random.default_rng(seed)
    n_pair = min(len(train_losses), len(test_losses))
    if n_pair < 4:
        return 50.0

    tr_idx = rng.choice(len(train_losses), size=n_pair, replace=False)
    te_idx = rng.choice(len(test_losses), size=n_pair, replace=False)

    losses = np.concatenate([train_losses[tr_idx], test_losses[te_idx]], axis=0)
    y = np.concatenate([np.ones(n_pair, dtype=np.int64), np.zeros(n_pair, dtype=np.int64)], axis=0)

    n_splits = min(5, n_pair)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_accs: List[float] = []

    for tr_f, va_f in skf.split(losses.reshape(-1, 1), y):
        tr_l, tr_y = losses[tr_f], y[tr_f]
        va_l, va_y = losses[va_f], y[va_f]

        # Fit 1D LogisticRegression on -log(loss + 1e-8); log-scale prevents large-loss
        # outliers from compressing the high-confidence region.
        log_tr = np.log(np.clip(tr_l, 1e-8, None))
        log_va = np.log(np.clip(va_l, 1e-8, None))
        x_tr = ((-log_tr) - (-log_tr).mean()) / ((-log_tr).std() + 1e-8)
        x_va = ((-log_va) - (-log_tr).mean()) / ((-log_tr).std() + 1e-8)
        clf = LogisticRegression(solver="lbfgs", random_state=seed)
        clf.fit(x_tr.reshape(-1, 1), tr_y)

        if float(clf.coef_[0, 0]) > 0.0:
            pred = clf.predict(x_va.reshape(-1, 1))
        else:
            # No lower-loss memorization signal in this fold -> chance-level prediction
            tau_med = float(np.median(log_tr))
            pred = (log_va <= tau_med).astype(np.int64)

        fold_accs.append(float(accuracy_score(va_y, pred)) * 100.0)

    return float(np.mean(fold_accs))


def resolve_target_eval_head(
    state: FLServerState,
    target_client: int,
    retain_ids: Sequence[int],
    use_decouple: bool,
    audit_head_override: Optional[Dict[str, torch.Tensor]] = None,
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Resolve the classification head attached to a model when evaluating target client `u`.

    Rules:
      - `use_decouple=False`: uses shared head inside `state.global_shared_params` (`None`).
      - `target_client in state.local_heads`: uses its own head (e.g., `FedPer (Before)`).
      - Otherwise uses `audit_head_override` if provided (grey-box snapshot probe `head_u`),
        else falls back to `_average_retain_heads(state.local_heads, retain_ids)`.
    """
    if not use_decouple:
        return None
    if target_client in state.local_heads:
        return state.local_heads[target_client]
    if audit_head_override is not None:
        return audit_head_override
    return _average_retain_heads(state.local_heads, retain_ids)


def compute_target_kl_jsd(
    unlearn_model: MultimodalDecoupledCNN,
    retrain_model: MultimodalDecoupledCNN,
    target_clean_loader: DataLoader | MultimodalTimeSeriesDataset,
    device: str,
    eps: float = 1e-7,
) -> Tuple[float, float]:
    """
    Compute per-sample mean KL(P_unlearn || P_retrain) and JSD(P_unlearn, P_retrain)
    (in nats) on target client's clean training set `D_u^train`.

    Both softmax probability distributions are clamped at `eps` and renormalized
    before logarithms to avoid `inf`/`nan` on collapsed unlearned models.
    """
    unlearn_model.eval()
    retrain_model.eval()
    dev_obj = torch.device(device)

    kl_sum = 0.0
    jsd_sum = 0.0
    total_samples = 0

    def _accumulate_batch(x_batch: Dict[str, torch.Tensor]) -> None:
        nonlocal kl_sum, jsd_sum, total_samples
        x_dev = {m: (t if t.device == dev_obj else t.to(dev_obj)) for m, t in x_batch.items()}
        p = F.softmax(unlearn_model(x_dev), dim=-1).clamp(min=eps)
        p = p / p.sum(dim=-1, keepdim=True)
        q = F.softmax(retrain_model(x_dev), dim=-1).clamp(min=eps)
        q = q / q.sum(dim=-1, keepdim=True)

        kl_vec = (p * (p.log() - q.log())).sum(dim=-1)
        m_dist = 0.5 * (p + q)
        jsd_vec = 0.5 * (
            (p * (p.log() - m_dist.log())).sum(dim=-1)
            + (q * (q.log() - m_dist.log())).sum(dim=-1)
        )
        bs = int(p.size(0))
        kl_sum += float(kl_vec.sum().item())
        jsd_sum += float(jsd_vec.sum().item())
        total_samples += bs

    with torch.no_grad():
        if isinstance(target_clean_loader, MultimodalTimeSeriesDataset):
            n = len(target_clean_loader)
            x_all = {
                m: (t if t.device == dev_obj else t.to(dev_obj))
                for m, t in target_clean_loader.data.items()
            }
            for start in range(0, n, 256):
                end = min(n, start + 256)
                _accumulate_batch({m: t[start:end] for m, t in x_all.items()})
        else:
            for batch in target_clean_loader:
                x_batch = batch[0] if isinstance(batch, (tuple, list)) else batch
                _accumulate_batch(x_batch)

    if total_samples == 0:
        return 0.0, 0.0
    return kl_sum / float(total_samples), jsd_sum / float(total_samples)


def evaluate_target_mia_and_asr(
    model_template: MultimodalDecoupledCNN,
    state: FLServerState,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    use_decouple: bool,
    device: str,
    audit_head_override: Optional[Dict[str, torch.Tensor]] = None,
    seed: int = 42,
) -> Tuple[float, Dict[str, float], float]:
    """
    Evaluate target client `u`'s MIA (overall + per-modality) and Backdoor ASR.

    Head selection for auditing:
      - If `use_decouple=False`: uses shared head inside `state.global_shared_params`.
      - If `target_client` still has a head in `state.local_heads` (e.g., FedPer): uses it.
      - After physical head destruction (MA-PFU / GA / FedEraser / Retrain):
        uses `audit_head_override` if provided (worst-case grey-box cached-head audit),
        otherwise falls back to `mean_retain_head` (target-free server audit).
    """
    client_map = {c.client_id: c for c in clients}
    target_bundle = client_map[target_client]
    retain_ids = [c.client_id for c in clients if c.client_id != target_client]

    eval_head = resolve_target_eval_head(
        state=state,
        target_client=target_client,
        retain_ids=retain_ids,
        use_decouple=use_decouple,
        audit_head_override=audit_head_override,
    )

    model = copy.deepcopy(model_template).to(device)
    load_into_model(model, state.global_shared_params, state.global_shared_buffers, eval_head)

    # Overall MIA on target train (member=1) vs test (member=0)
    _, _, tr_loss = _predict_dataset(model, target_bundle.clean_train_dataset, device=device)
    _, _, te_loss = _predict_dataset(model, target_bundle.test_dataset, device=device)
    mia_overall = compute_loss_mia_accuracy(tr_loss, te_loss, seed=seed)

    # Per-modality MIA (each sensing modality fed alone)
    modality_mia: Dict[str, float] = {}
    for mod in model.modality_names:
        _, _, m_tr_loss = _predict_dataset(
            model, target_bundle.clean_train_dataset, device=device, active_modality=mod
        )
        _, _, m_te_loss = _predict_dataset(
            model, target_bundle.test_dataset, device=device, active_modality=mod
        )
        modality_mia[mod] = compute_loss_mia_accuracy(m_tr_loss, m_te_loss, seed=seed)

    # Backdoor ASR
    if target_bundle.backdoor_test_dataset is not None and len(target_bundle.backdoor_test_dataset) > 0:
        bd_true, bd_pred, _ = _predict_dataset(
            model, target_bundle.backdoor_test_dataset, device=device
        )
        asr = float((bd_pred == bd_true).mean()) * 100.0
    else:
        asr = 0.0

    return mia_overall, modality_mia, asr


def measure_cpu_inference_latency(
    model_template: MultimodalDecoupledCNN,
    seq_len: int,
    warmup: int = 15,
    repeats: int = 80,
) -> float:
    """Measure single-sample forward inference latency on CPU in milliseconds."""
    cpu_model = copy.deepcopy(model_template).to("cpu")
    cpu_model.eval()
    dummy_x = {
        mod: torch.randn(1, ch, seq_len, dtype=torch.float32)
        for mod, ch in cpu_model.modality_dims.items()
    }
    with torch.no_grad():
        for _ in range(warmup):
            _ = cpu_model(dummy_x)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = cpu_model(dummy_x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(repeats)
    return elapsed_ms


def format_markdown_summary(
    reports: Sequence[MethodEvalReport],
    modality_names: Sequence[str],
) -> str:
    """Build clean Markdown tables for utility/privacy/efficiency and per-modality MIA."""
    lines: List[str] = []
    lines.append("### Table 1: Overall Utility, Privacy/Backdoor Unlearning, and Edge Efficiency")
    headers = [
        "Method",
        "Retain Acc (%)",
        "Macro-F1 (%)",
        "Worst-Client (%)",
        "MIA (%)",
        "MIA Gap (%)",
        "Backdoor ASR (%)",
        "Params (K)",
        "CPU Lat (ms)",
        "Comm (MB)",
        "Speedup vs Retrain",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in reports:
        speedup_str = "-" if r.speedup_vs_retrain is None else f"{r.speedup_vs_retrain:.2f}x"
        row = [
            r.method_name,
            f"{r.retain_mean_acc:.2f}",
            f"{r.retain_macro_f1:.2f}",
            f"{r.worst_client_acc:.2f}",
            f"{r.mia_acc:.2f}",
            f"{r.mia_gap:.2f}",
            f"{r.backdoor_asr:.2f}",
            f"{r.total_params / 1e3:.1f}",
            f"{r.cpu_latency_ms:.3f}",
            f"{r.unlearn_comm_mb:.3f}",
            speedup_str,
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("### Table 2: Per-Modality MIA Leakage (%) on Target Client")
    mod_headers = ["Method", "Overall MIA (%)"] + [f"{m.upper()} MIA (%)" for m in modality_names]
    lines.append("| " + " | ".join(mod_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(mod_headers)) + " |")
    for r in reports:
        mod_vals = [f"{r.modality_mia.get(m, 50.0):.2f}" for m in modality_names]
        row = [r.method_name, f"{r.mia_acc:.2f}"] + mod_vals
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def save_reports(
    reports: Sequence[MethodEvalReport],
    modality_names: Sequence[str],
    output_dir: str,
    prefix: str = "ma_pfu_results",
) -> Tuple[str, str]:
    """Save evaluation metrics to both CSV and Markdown files."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{prefix}.csv")
    md_path = os.path.join(output_dir, f"{prefix}.md")

    fieldnames = (
        [
            "method",
            "retain_mean_acc",
            "retain_macro_f1",
            "worst_client_acc",
            "mia_acc",
            "mia_gap",
            "backdoor_asr",
            "total_params",
            "cpu_latency_ms",
            "unlearn_comm_mb",
            "wall_time_s",
            "speedup_vs_retrain",
        ]
        + [f"mia_{m}" for m in modality_names]
        + ["notes"]
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in reports:
            row = {
                "method": r.method_name,
                "retain_mean_acc": round(r.retain_mean_acc, 4),
                "retain_macro_f1": round(r.retain_macro_f1, 4),
                "worst_client_acc": round(r.worst_client_acc, 4),
                "mia_acc": round(r.mia_acc, 4),
                "mia_gap": round(r.mia_gap, 4),
                "backdoor_asr": round(r.backdoor_asr, 4),
                "total_params": r.total_params,
                "cpu_latency_ms": round(r.cpu_latency_ms, 4),
                "unlearn_comm_mb": round(r.unlearn_comm_mb, 4),
                "wall_time_s": round(r.wall_time_s, 4),
                "speedup_vs_retrain": "-" if r.speedup_vs_retrain is None else round(r.speedup_vs_retrain, 4),
                "notes": r.notes,
            }
            for m in modality_names:
                row[f"mia_{m}"] = round(r.modality_mia.get(m, 50.0), 4)
            writer.writerow(row)

    md_text = format_markdown_summary(reports, modality_names)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text + "\n")

    return csv_path, md_path


def _fmt_mean_std(vals: Sequence[float], decimals: int = 2, suffix: str = "") -> str:
    arr = np.asarray(vals, dtype=np.float64)
    return f"{arr.mean():.{decimals}f} ± {arr.std(ddof=0):.{decimals}f}{suffix}"


def format_multiseed_markdown_summary(
    all_seed_reports: Sequence[Sequence[MethodEvalReport]],
    modality_names: Sequence[str],
) -> str:
    """Aggregate multiple seeds into Mean ± Std Markdown tables."""
    n_methods = len(all_seed_reports[0])
    lines: List[str] = []
    lines.append(f"### Table 1: Multi-Seed Summary (Mean ± Std over {len(all_seed_reports)} seeds)")
    headers = [
        "Method",
        "Retain Acc (%)",
        "Macro-F1 (%)",
        "Worst-Client (%)",
        "MIA (%)",
        "MIA Gap (%)",
        "Backdoor ASR (%)",
        "Params (K)",
        "CPU Lat (ms)",
        "Comm (MB)",
        "Speedup vs Retrain",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for idx in range(n_methods):
        group = [seed_rep[idx] for seed_rep in all_seed_reports]
        name = group[0].method_name
        if any(g.speedup_vs_retrain is None for g in group):
            sp_str = "-"
        else:
            sp_str = _fmt_mean_std([float(g.speedup_vs_retrain) for g in group], decimals=2, suffix="x")

        row = [
            name,
            _fmt_mean_std([g.retain_mean_acc for g in group]),
            _fmt_mean_std([g.retain_macro_f1 for g in group]),
            _fmt_mean_std([g.worst_client_acc for g in group]),
            _fmt_mean_std([g.mia_acc for g in group]),
            _fmt_mean_std([g.mia_gap for g in group]),
            _fmt_mean_std([g.backdoor_asr for g in group]),
            f"{group[0].total_params / 1e3:.1f}",
            _fmt_mean_std([g.cpu_latency_ms for g in group], decimals=3),
            _fmt_mean_std([g.unlearn_comm_mb for g in group], decimals=3),
            sp_str,
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("### Table 2: Per-Modality MIA Leakage (Mean ± Std %)")
    mod_headers = ["Method", "Overall MIA (%)"] + [f"{m.upper()} MIA (%)" for m in modality_names]
    lines.append("| " + " | ".join(mod_headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(mod_headers)) + " |")
    for idx in range(n_methods):
        group = [seed_rep[idx] for seed_rep in all_seed_reports]
        mod_vals = [
            _fmt_mean_std([g.modality_mia.get(m, 50.0) for g in group])
            for m in modality_names
        ]
        row = [group[0].method_name, _fmt_mean_std([g.mia_acc for g in group])] + mod_vals
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def save_multiseed_reports(
    all_seed_reports: Sequence[Sequence[MethodEvalReport]],
    modality_names: Sequence[str],
    output_dir: str,
    prefix: str = "ma_pfu_multiseed",
) -> Tuple[str, str]:
    """Save aggregated Mean ± Std metrics to CSV and Markdown."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{prefix}.csv")
    md_path = os.path.join(output_dir, f"{prefix}.md")

    n_methods = len(all_seed_reports[0])
    base_metrics = [
        "retain_mean_acc",
        "retain_macro_f1",
        "worst_client_acc",
        "mia_acc",
        "mia_gap",
        "backdoor_asr",
        "cpu_latency_ms",
        "unlearn_comm_mb",
        "speedup_vs_retrain",
    ]
    fieldnames = ["method", "total_params"]
    for m in base_metrics:
        fieldnames.extend([f"{m}_mean", f"{m}_std"])
    for mod in modality_names:
        fieldnames.extend([f"mia_{mod}_mean", f"mia_{mod}_std"])

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(n_methods):
            group = [seed_rep[idx] for seed_rep in all_seed_reports]
            row: Dict[str, object] = {
                "method": group[0].method_name,
                "total_params": group[0].total_params,
            }
            for m in base_metrics:
                vals = [getattr(g, m) for g in group]
                if any(v is None for v in vals):
                    row[f"{m}_mean"] = "-"
                    row[f"{m}_std"] = "-"
                else:
                    arr = np.asarray(vals, dtype=np.float64)
                    row[f"{m}_mean"] = round(float(arr.mean()), 4)
                    row[f"{m}_std"] = round(float(arr.std(ddof=0)), 4)
            for mod in modality_names:
                arr = np.asarray([g.modality_mia.get(mod, 50.0) for g in group], dtype=np.float64)
                row[f"mia_{mod}_mean"] = round(float(arr.mean()), 4)
                row[f"mia_{mod}_std"] = round(float(arr.std(ddof=0)), 4)
            writer.writerow(row)

    md_text = format_multiseed_markdown_summary(all_seed_reports, modality_names)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text + "\n")

    return csv_path, md_path
