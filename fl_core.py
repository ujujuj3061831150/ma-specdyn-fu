"""
fl_core.py

Core Federated Learning engine supporting:
  - FedPer (decoupled shared representation + never-uploaded Local Personalized Head)
  - FedAvg ablation (`use_decouple=False`)
  - Aggregation-weighted cumulative contribution tracking (`cum_delta[k]`) required by MA-PFU
  - Periodic checkpoint/update recording for the FedEraser baseline
  - Exact parameter communication accounting (bytes / MB)
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_loader import ClientDatasetBundle
from models import MultimodalDecoupledCNN


def set_seed(seed: int) -> None:
    """Fix all RNG seeds for deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class FLConfig:
    num_rounds: int = 15
    local_epochs: int = 2
    batch_size: int = 256
    lr: float = 8e-3
    weight_decay: float = 1e-4
    beta: float = 0.8  # Legacy CLI arg (superseded by exact agg_weight_k accumulation)
    calib_interval: int = 4  # Checkpoint interval for FedEraser baseline
    use_decouple: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class FLServerState:
    global_shared_params: Dict[str, torch.Tensor]
    global_shared_buffers: Dict[str, torch.Tensor]
    local_heads: Dict[int, Dict[str, torch.Tensor]]
    cum_delta: Dict[int, Dict[str, torch.Tensor]]
    calib_history: List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]]]] = field(
        default_factory=list
    )
    h_states: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    last_buffers: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    client_agg_weights: Dict[int, float] = field(default_factory=dict)
    comm_bytes: int = 0
    wall_time: float = 0.0
    total_local_epochs: int = 0


def clone_tensor_dict(d: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in d.items()}


def copy_server_state(state: FLServerState) -> FLServerState:
    return FLServerState(
        global_shared_params=clone_tensor_dict(state.global_shared_params),
        global_shared_buffers=clone_tensor_dict(state.global_shared_buffers),
        local_heads={cid: clone_tensor_dict(hd) for cid, hd in state.local_heads.items()},
        cum_delta={cid: clone_tensor_dict(cd) for cid, cd in state.cum_delta.items()},
        calib_history=[],  # No need to deep-copy large replay trace per unlearning run
        h_states={cid: clone_tensor_dict(hd) for cid, hd in state.h_states.items()},
        last_buffers={cid: clone_tensor_dict(bd) for cid, bd in state.last_buffers.items()},
        client_agg_weights=dict(state.client_agg_weights),
        comm_bytes=state.comm_bytes,
        wall_time=state.wall_time,
        total_local_epochs=state.total_local_epochs,
    )


def extract_shared_params(
    model: MultimodalDecoupledCNN,
    use_decouple: bool = True,
) -> Dict[str, torch.Tensor]:
    shared_names = set(model.shared_param_names(use_decouple=use_decouple))
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if n in shared_names
    }


def extract_shared_buffers(
    model: MultimodalDecoupledCNN,
    use_decouple: bool = True,
) -> Dict[str, torch.Tensor]:
    buf_names = set(model.shared_buffer_names(use_decouple=use_decouple))
    return {
        n: b.detach().cpu().clone()
        for n, b in model.named_buffers()
        if n in buf_names
    }


def extract_local_head(model: MultimodalDecoupledCNN) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if n.startswith("head.")
    }


def load_into_model(
    model: MultimodalDecoupledCNN,
    shared_params: Dict[str, torch.Tensor],
    shared_buffers: Dict[str, torch.Tensor],
    local_head: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Load shared weights/buffers and optional local personalized head into `model`."""
    device = next(model.parameters()).device
    with torch.no_grad():
        param_map = dict(model.named_parameters())
        for n, t in shared_params.items():
            param_map[n].copy_(t if t.device == device else t.to(device))
        if local_head is not None:
            for n, t in local_head.items():
                if n in param_map:
                    param_map[n].copy_(t if t.device == device else t.to(device))
        buf_map = dict(model.named_buffers())
        for n, b in shared_buffers.items():
            if n in buf_map:
                buf_map[n].copy_(b if b.device == device else b.to(device))


def count_comm_bytes(
    tensor_dict: Dict[str, torch.Tensor],
    mask_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> int:
    """Compute float32 payload size in bytes (sparse nnz*4 when `mask_dict` is provided)."""
    if mask_dict is None:
        return sum(int(t.numel()) * 4 for t in tensor_dict.values())
    nnz = sum(int((mask_dict[k] > 0.5).sum().item()) for k in tensor_dict if k in mask_dict)
    return nnz * 4


def train_client_local(
    model_template: MultimodalDecoupledCNN,
    client: ClientDatasetBundle,
    shared_params: Dict[str, torch.Tensor],
    shared_buffers: Dict[str, torch.Tensor],
    local_head: Optional[Dict[str, torch.Tensor]],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    use_decouple: bool,
    device: str,
    param_mask: Optional[Dict[str, torch.Tensor]] = None,
    gradient_ascent: bool = False,
    max_grad_norm: float = 2.0,
    work_model: Optional[MultimodalDecoupledCNN] = None,
    keep_on_device: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], int, float]:
    """
    Run local training (or masked recovery / gradient ascent) for one client.

    Returns:
      delta_shared: updated_shared - initial_shared (CPU float32 dict)
      new_shared_buffers: updated shared BN buffers
      new_local_head: updated local head (or None if use_decouple=False)
      n_samples: number of local training samples
      avg_loss: mean training CE loss
    """
    model = work_model if work_model is not None else copy.deepcopy(model_template).to(device)
    load_into_model(model, shared_params, shared_buffers, local_head)
    model.train()

    # Fast GPU-resident tensor slicing (zero-copy when already on `device`)
    ds = client.train_dataset
    n_samples = len(ds)
    dev_obj = torch.device(device)
    x_all = {m: (t if t.device == dev_obj else t.to(dev_obj)) for m, t in ds.data.items()}
    y_all = ds.labels if ds.labels.device == dev_obj else ds.labels.to(dev_obj)
    criterion = nn.CrossEntropyLoss()

    if param_mask is not None:
        # Selective-freeze recovery: keep frozen entries untouched and avoid weight decay drift
        optimizer = torch.optim.SGD(model.parameters(), lr=lr * 10.0, momentum=0.0, weight_decay=0.0)
        mask_dev = {k: v.to(device) for k, v in param_mask.items()}
        ref_dev = {k: shared_params[k].to(device) for k in param_mask}
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        mask_dev = None
        ref_dev = None

    named_params = dict(model.named_parameters())
    total_loss = 0.0
    total_count = 0

    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            x_dev = {m: t[idx] for m, t in x_all.items()}
            y_dev = y_all[idx]

            optimizer.zero_grad()
            logits = model(x_dev)
            loss = criterion(logits, y_dev)
            if gradient_ascent:
                loss = -loss
            loss.backward()

            if mask_dev is not None:
                for pname, m_tensor in mask_dev.items():
                    p = named_params[pname]
                    if p.grad is not None:
                        p.grad.mul_(m_tensor)

            if gradient_ascent:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()

            if mask_dev is not None and ref_dev is not None:
                with torch.no_grad():
                    for pname, m_tensor in mask_dev.items():
                        p = named_params[pname]
                        p.copy_(torch.where(m_tensor > 0.5, p, ref_dev[pname]))

            bs = int(y_dev.size(0))
            total_loss += float(loss.item()) * bs
            total_count += bs

    if keep_on_device:
        delta_shared = {
            k: (p.detach() - shared_params[k]).clone()
            for k, p in named_params.items()
            if k in shared_params
        }
        if param_mask is not None:
            for k in delta_shared:
                if k in param_mask:
                    delta_shared[k].mul_(param_mask[k].to(delta_shared[k].device))
        buf_names = set(model.shared_buffer_names(use_decouple=use_decouple))
        new_buffers = {n: b.detach().clone() for n, b in model.named_buffers() if n in buf_names}
        new_head = (
            {n: p.detach().clone() for n, p in named_params.items() if n.startswith("head.")}
            if use_decouple
            else None
        )
    else:
        updated_shared = extract_shared_params(model, use_decouple=use_decouple)
        delta_shared = {
            k: (updated_shared[k] - shared_params[k].detach().cpu()).detach().cpu()
            for k in shared_params
        }
        if param_mask is not None:
            for k in delta_shared:
                if k in param_mask:
                    delta_shared[k].mul_(param_mask[k])

        new_buffers = extract_shared_buffers(model, use_decouple=use_decouple)
        new_head = extract_local_head(model) if use_decouple else None
    avg_loss = total_loss / max(1, total_count)
    return delta_shared, new_buffers, new_head, len(client.train_dataset), avg_loss


def aggregate_deltas_and_buffers(
    global_shared_params: Dict[str, torch.Tensor],
    client_deltas: Dict[int, Dict[str, torch.Tensor]],
    client_buffers: Dict[int, Dict[str, torch.Tensor]],
    client_weights: Dict[int, int],
    param_mask: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Weighted FedAvg aggregation of parameter deltas and BN buffers."""
    total_w = float(sum(client_weights.values()))
    new_params = clone_tensor_dict(global_shared_params)
    for pname in new_params:
        agg_delta = torch.zeros_like(new_params[pname])
        for cid, delta in client_deltas.items():
            w = float(client_weights[cid]) / total_w
            agg_delta.add_(delta[pname], alpha=w)
        if param_mask is not None and pname in param_mask:
            agg_delta.mul_(param_mask[pname])
        new_params[pname].add_(agg_delta)

    first_buf = next(iter(client_buffers.values()))
    new_buffers: Dict[str, torch.Tensor] = {}
    for bname, b_template in first_buf.items():
        if b_template.dtype in (torch.float32, torch.float64, torch.float16):
            acc = torch.zeros_like(b_template)
            for cid, cbuf in client_buffers.items():
                w = float(client_weights[cid]) / total_w
                acc.add_(cbuf[bname].float(), alpha=w)
            new_buffers[bname] = acc.to(b_template.dtype)
        else:
            # e.g., num_batches_tracked (int64)
            new_buffers[bname] = b_template.clone()

    return new_params, new_buffers


def evaluate_validation_curve(
    work_model: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    eval_ids: Sequence[int],
    shared_params: Dict[str, torch.Tensor],
    shared_buffers: Dict[str, torch.Tensor],
    local_heads: Dict[int, Dict[str, torch.Tensor]],
    use_decouple: bool,
    device: str,
) -> Tuple[float, float]:
    """Compute mean validation loss and accuracy (%) across `eval_ids`."""
    client_map = {c.client_id: c for c in clients}
    ce = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_samples = 0
    client_accs: List[float] = []

    work_model.eval()
    dev_obj = torch.device(device)
    with torch.no_grad():
        for cid in eval_ids:
            ds = client_map[cid].val_dataset
            head = local_heads.get(cid) if use_decouple else None
            load_into_model(work_model, shared_params, shared_buffers, head)
            x_dev = {m: (t if t.device == dev_obj else t.to(dev_obj)) for m, t in ds.data.items()}
            y_dev = ds.labels if ds.labels.device == dev_obj else ds.labels.to(dev_obj)
            logits = work_model(x_dev)
            total_loss += float(ce(logits, y_dev).item())
            total_samples += int(y_dev.size(0))
            preds = logits.argmax(dim=-1)
            client_accs.append(float((preds == y_dev).float().mean().item()) * 100.0)

    mean_loss = total_loss / max(1, total_samples)
    mean_acc = float(np.mean(client_accs)) if client_accs else 0.0
    return mean_loss, mean_acc


def run_federated_training(
    clients: Sequence[ClientDatasetBundle],
    participating_ids: Sequence[int],
    modality_dims: Dict[str, int],
    num_classes: int,
    config: FLConfig,
    init_shared_params: Optional[Dict[str, torch.Tensor]] = None,
    init_shared_buffers: Optional[Dict[str, torch.Tensor]] = None,
    record_calib_history: bool = True,
    val_eval_ids: Optional[Sequence[int]] = None,
    model_template: Optional[nn.Module] = None,
    verbose: bool = True,
    tag: str = "FedPer",
    track_specdyn: bool = True,
    specdyn_gamma_max: float = 0.30,
    specdyn_secant_max: float = 0.15,
) -> Tuple[FLServerState, nn.Module]:
    """
    Execute standard federated training over `participating_ids`.
    Maintains `cum_delta[k]` (aggregation-weighted cumulative contribution) on the server.
    """
    t0 = time.perf_counter()
    if model_template is None:
        model_template = MultimodalDecoupledCNN(
            modality_dims=modality_dims,
            num_classes=num_classes,
        )
    else:
        model_template = copy.deepcopy(model_template).cpu()
    work_model = copy.deepcopy(model_template).to(config.device)

    if init_shared_params is not None:
        global_params = clone_tensor_dict(init_shared_params)
    else:
        global_params = extract_shared_params(model_template, use_decouple=config.use_decouple)

    if init_shared_buffers is not None:
        global_buffers = clone_tensor_dict(init_shared_buffers)
    else:
        global_buffers = extract_shared_buffers(model_template, use_decouple=config.use_decouple)

    local_heads: Dict[int, Dict[str, torch.Tensor]] = {}
    if config.use_decouple:
        base_head = extract_local_head(model_template)
        for cid in participating_ids:
            local_heads[cid] = clone_tensor_dict(base_head)

    dev = config.device
    global_params_dev = {k: v.to(dev) for k, v in global_params.items()}
    global_buffers_dev = {k: v.to(dev) for k, v in global_buffers.items()}
    local_heads_dev: Dict[int, Dict[str, torch.Tensor]] = {
        cid: {k: v.to(dev) for k, v in hd.items()} for cid, hd in local_heads.items()
    }
    cum_delta_dev: Dict[int, Dict[str, torch.Tensor]] = {
        cid: {k: torch.zeros_like(v) for k, v in global_params_dev.items()}
        for cid in participating_ids
    }
    param_keys = list(global_params_dev.keys())
    num_part = len(participating_ids)
    H_mat: Dict[str, torch.Tensor] = (
        {
            k: torch.zeros((global_params_dev[k].numel(), num_part), device=dev, dtype=torch.float32)
            for k in param_keys
        }
        if track_specdyn
        else {}
    )
    prev_bar_delta: Dict[str, Optional[torch.Tensor]] = {k: None for k in param_keys}
    last_buffers_dev: Dict[int, Dict[str, torch.Tensor]] = {}
    client_agg_weights: Dict[int, float] = {}

    calib_history = []
    comm_bytes = 0
    total_local_epochs = 0
    client_map = {c.client_id: c for c in clients}
    shared_payload_bytes = count_comm_bytes(global_params)

    for rnd in range(1, config.num_rounds + 1):
        round_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
        round_buffers: Dict[int, Dict[str, torch.Tensor]] = {}
        round_weights: Dict[int, int] = {}

        if record_calib_history and (rnd == 2 or rnd % config.calib_interval == 0):
            snap_params = {k: v.detach().cpu().clone() for k, v in global_params_dev.items()}
            snap_buffers = {k: v.detach().cpu().clone() for k, v in global_buffers_dev.items()}
        else:
            snap_params = None
            snap_buffers = None

        for cid in participating_ids:
            c_bundle = client_map[cid]
            comm_bytes += 2 * shared_payload_bytes
            delta_k, buf_k, head_k, n_k, _ = train_client_local(
                model_template=model_template,
                client=c_bundle,
                shared_params=global_params_dev,
                shared_buffers=global_buffers_dev,
                local_head=local_heads_dev.get(cid),
                epochs=config.local_epochs,
                batch_size=config.batch_size,
                lr=config.lr,
                weight_decay=config.weight_decay,
                use_decouple=config.use_decouple,
                device=dev,
                work_model=work_model,
                keep_on_device=True,
            )
            total_local_epochs += config.local_epochs
            round_deltas[cid] = delta_k
            round_buffers[cid] = buf_k
            round_weights[cid] = n_k
            last_buffers_dev[cid] = buf_k
            if config.use_decouple and head_k is not None:
                local_heads_dev[cid] = head_k

        total_w = float(sum(round_weights.values()))
        client_agg_weights = {cid: float(round_weights[cid]) / total_w for cid in participating_ids}
        for cid in participating_ids:
            agg_weight_k = client_agg_weights[cid]
            for pname in cum_delta_dev[cid]:
                cum_delta_dev[cid][pname].add_(round_deltas[cid][pname], alpha=agg_weight_k)

        if track_specdyn and num_part > 0:
            w_vec = torch.tensor(
                [client_agg_weights[cid] for cid in participating_ids],
                device=dev,
                dtype=torch.float32,
            )
            sqrt_w = torch.sqrt(w_vec)
            with torch.no_grad():
                for pname in param_keys:
                    D_p = torch.stack(
                        [round_deltas[cid][pname].reshape(-1) for cid in participating_ids],
                        dim=1,
                    )
                    bar_delta = D_p @ w_vec
                    M_p = D_p * sqrt_w.unsqueeze(0)
                    gram = M_p.T @ M_p
                    evals, evecs = torch.linalg.eigh(gram)
                    evals = evals.clamp(min=0.0)
                    pos = evals > 1e-12
                    H_cur = H_mat[pname]
                    if pos.any():
                        s2 = evals[pos]
                        U_p = (M_p @ evecs[:, pos]) / torch.sqrt(s2).unsqueeze(0)
                        tau = float(s2.mean().item()) + 1e-12
                        gamma_spec = specdyn_gamma_max * (s2 / (s2 + tau))
                        H_cur = H_cur - U_p @ (gamma_spec.unsqueeze(1) * (U_p.T @ H_cur))
                    if specdyn_secant_max > 0.0 and prev_bar_delta[pname] is not None:
                        s_prev = prev_bar_delta[pname]
                        y_sec = s_prev - bar_delta
                        ss = float(torch.dot(s_prev, s_prev).item())
                        sy = float(torch.dot(s_prev, y_sec).item())
                        if ss > 1e-12 and sy > 1e-12:
                            rho = min(specdyn_secant_max, sy / ss)
                            proj_row = (s_prev @ H_cur) / ss
                            H_cur = H_cur - rho * torch.outer(s_prev, proj_row)
                    H_mat[pname] = H_cur + D_p * w_vec.unsqueeze(0)
                    prev_bar_delta[pname] = bar_delta

        if snap_params is not None and snap_buffers is not None:
            calib_history.append(
                (snap_params, snap_buffers, {cid: {k: v.detach().cpu().clone() for k, v in d.items()} for cid, d in round_deltas.items()})
            )

        global_params_dev, global_buffers_dev = aggregate_deltas_and_buffers(
            global_shared_params=global_params_dev,
            client_deltas=round_deltas,
            client_buffers=round_buffers,
            client_weights=round_weights,
        )

        if verbose and (rnd == 1 or rnd % 5 == 0 or rnd == config.num_rounds):
            eval_subset = val_eval_ids if val_eval_ids is not None else participating_ids
            val_loss, val_acc = evaluate_validation_curve(
                work_model=work_model,
                clients=clients,
                eval_ids=eval_subset,
                shared_params=global_params_dev,
                shared_buffers=global_buffers_dev,
                local_heads=local_heads_dev,
                use_decouple=config.use_decouple,
                device=dev,
            )
            print(
                f"[{tag}] Round {rnd:02d}/{config.num_rounds:02d} | "
                f"Retain Val Loss={val_loss:.4f} | Retain Val Acc={val_acc:.2f}%"
            )

    global_params = {k: v.detach().cpu().clone() for k, v in global_params_dev.items()}
    global_buffers = {k: v.detach().cpu().clone() for k, v in global_buffers_dev.items()}
    local_heads = {
        cid: {k: v.detach().cpu().clone() for k, v in hd.items()}
        for cid, hd in local_heads_dev.items()
    }
    cum_delta = {
        cid: {k: v.detach().cpu().clone() for k, v in cd.items()}
        for cid, cd in cum_delta_dev.items()
    }
    h_states: Dict[int, Dict[str, torch.Tensor]] = {}
    if track_specdyn and num_part > 0:
        for idx, cid in enumerate(participating_ids):
            h_states[cid] = {
                pname: H_mat[pname][:, idx].view_as(global_params[pname]).detach().cpu().clone()
                for pname in param_keys
            }
    last_buffers = {
        cid: {k: v.detach().cpu().clone() for k, v in bd.items()}
        for cid, bd in last_buffers_dev.items()
    }

    wall_time = time.perf_counter() - t0
    state = FLServerState(
        global_shared_params=global_params,
        global_shared_buffers=global_buffers,
        local_heads=local_heads,
        cum_delta=cum_delta,
        calib_history=calib_history,
        h_states=h_states,
        last_buffers=last_buffers,
        client_agg_weights=client_agg_weights,
        comm_bytes=comm_bytes,
        wall_time=wall_time,
        total_local_epochs=total_local_epochs,
    )
    return state, model_template
