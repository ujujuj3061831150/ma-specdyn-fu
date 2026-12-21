"""
unlearning.py

Federated Unlearning Algorithms for MA-SpecDyn-FU and Published SOTA Baselines:
  - MA-SpecDyn-FU: Modality-Adaptive Spectral-Memory Dynamical Federated Unlearning
  - GA (Halimi et al., 2022): Bounded gradient ascent on target client data
  - FedEraser (Liu et al., IEEE/ACM IWQoS 2021): Historical checkpoint calibration
  - FedRecovery (Zhang et al., IEEE TIFS 2023): Static subtraction + isotropic noise
  - NoT / NoT-Full (Khalil et al., CVPR 2025): Weight negation + dense recovery
  - MoDe (Zhao et al., IEEE IoT-J 2024): Momentum degradation + memory guidance
  - FedHydra (Duan et al., IEEE TSC 2026): Frozen stems + fusion-only unlearning
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from data_loader import ClientDatasetBundle
from fl_core import (
    FLConfig,
    FLServerState,
    aggregate_deltas_and_buffers,
    clone_tensor_dict,
    copy_server_state,
    count_comm_bytes,
    train_client_local,
)
from models import MultimodalDecoupledCNN


@dataclass
class UnlearningResult:
    name: str
    state: FLServerState
    comm_bytes: int
    wall_time: float
    total_local_epochs: int
    mask_stats: Optional[Dict[str, Dict[str, float]]] = None



def run_ga_unlearning(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    fl_config: FLConfig,
    ga_epochs: int = 3,
    ga_lr: float = 1e-3,
    recover_rounds: int = 1,
    verbose: bool = True,
) -> UnlearningResult:
    """
    Gradient Ascent (GA) unlearning baseline.
    Note: Classical GA is data-dependent (requires target client's local training
    data for bounded gradient ascent before local head destruction), followed by
    minimal retain stabilization so shared representations do not collapse.
    """
    t0 = time.perf_counter()
    state = copy_server_state(fedper_state)
    client_map = {c.client_id: c for c in clients}
    target_bundle = client_map[target_client]

    # Run bounded gradient ascent on target client before removing local head
    delta_ga, _, _, _, _ = train_client_local(
        model_template=model_template,
        client=target_bundle,
        shared_params=state.global_shared_params,
        shared_buffers=state.global_shared_buffers,
        local_head=state.local_heads.get(target_client),
        epochs=ga_epochs,
        batch_size=fl_config.batch_size,
        lr=ga_lr,
        weight_decay=0.0,
        use_decouple=fl_config.use_decouple,
        device=fl_config.device,
        gradient_ascent=True,
        max_grad_norm=1.0,
    )
    total_local_epochs = ga_epochs

    # Apply GA update to global shared parameters and destroy target head
    with torch.no_grad():
        for pname in state.global_shared_params:
            state.global_shared_params[pname].add_(delta_ga[pname])
    state.local_heads.pop(target_client, None)

    dense_bytes = count_comm_bytes(state.global_shared_params)
    comm_bytes = 2 * dense_bytes  # target download + upload of GA update

    # Brief dense stabilization round on retain clients (matches GA+FT variants)
    retain_ids = [c.client_id for c in clients if c.client_id != target_client]
    for _ in range(recover_rounds):
        round_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
        round_buffers: Dict[int, Dict[str, torch.Tensor]] = {}
        round_weights: Dict[int, int] = {}
        for cid in retain_ids:
            comm_bytes += 2 * dense_bytes
            d_k, b_k, h_k, n_k, _ = train_client_local(
                model_template=model_template,
                client=client_map[cid],
                shared_params=state.global_shared_params,
                shared_buffers=state.global_shared_buffers,
                local_head=state.local_heads.get(cid),
                epochs=1,
                batch_size=fl_config.batch_size,
                lr=fl_config.lr,
                weight_decay=fl_config.weight_decay,
                use_decouple=fl_config.use_decouple,
                device=fl_config.device,
            )
            total_local_epochs += 1
            round_deltas[cid] = d_k
            round_buffers[cid] = b_k
            round_weights[cid] = n_k
            if fl_config.use_decouple and h_k is not None:
                state.local_heads[cid] = h_k
        state.global_shared_params, state.global_shared_buffers = aggregate_deltas_and_buffers(
            global_shared_params=state.global_shared_params,
            client_deltas=round_deltas,
            client_buffers=round_buffers,
            client_weights=round_weights,
        )

    wall_time = time.perf_counter() - t0
    if verbose:
        print(f"[GA] Done in {wall_time:.2f}s | Comm={comm_bytes/1e6:.3f} MB")

    return UnlearningResult(
        name="GA",
        state=state,
        comm_bytes=comm_bytes,
        wall_time=wall_time,
        total_local_epochs=total_local_epochs,
    )


def run_federaser_unlearning(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    fl_config: FLConfig,
    calib_local_epochs: int = 3,
    verbose: bool = True,
) -> UnlearningResult:
    """
    FedEraser (Liu et al., IWQoS 2021) baseline:
      Reconstructs the unlearned global model by iterating through stored historical
      checkpoints and calibrating retain clients' new local updates against stored
      historical update norms (||old_delta_k|| / ||new_delta_k||).
    """
    t0 = time.perf_counter()
    state = copy_server_state(fedper_state)
    state.local_heads.pop(target_client, None)

    calib_history = fedper_state.calib_history
    if not calib_history:
        raise ValueError("FedEraser requires `record_calib_history=True` during FedPer training.")

    retain_ids = [c.client_id for c in clients if c.client_id != target_client]
    client_map = {c.client_id: c for c in clients}

    # Initialize from the earliest recorded checkpoint on GPU for fast calibration
    dev = fl_config.device
    work_model = copy.deepcopy(model_template).to(dev)
    curr_params = {k: v.to(dev) for k, v in calib_history[0][0].items()}
    curr_buffers = {k: v.to(dev) for k, v in calib_history[0][1].items()}
    local_heads_dev = {
        cid: {k: v.to(dev) for k, v in hd.items()} for cid, hd in state.local_heads.items()
    }
    dense_bytes = count_comm_bytes(curr_params)
    comm_bytes = 0
    total_local_epochs = 0

    for _, _, old_deltas in calib_history:
        round_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
        round_buffers: Dict[int, Dict[str, torch.Tensor]] = {}
        round_weights: Dict[int, int] = {}

        for cid in retain_ids:
            comm_bytes += 2 * dense_bytes
            new_delta, b_k, h_k, n_k, _ = train_client_local(
                model_template=model_template,
                client=client_map[cid],
                shared_params=curr_params,
                shared_buffers=curr_buffers,
                local_head=local_heads_dev.get(cid),
                epochs=calib_local_epochs,
                batch_size=fl_config.batch_size,
                lr=fl_config.lr,
                weight_decay=fl_config.weight_decay,
                use_decouple=fl_config.use_decouple,
                device=dev,
                work_model=work_model,
                keep_on_device=True,
            )
            total_local_epochs += calib_local_epochs

            # Calibrate norm using stored historical client update from this round
            if cid in old_deltas:
                old_d = old_deltas[cid]
                old_norm = torch.sqrt(sum((v.to(dev).float() ** 2).sum() for v in old_d.values()) + 1e-12)
                new_norm = torch.sqrt(sum((v.float() ** 2).sum() for v in new_delta.values()) + 1e-12)
                scale = float((old_norm / (new_norm + 1e-8)).clamp(0.2, 5.0).item())
                calibrated = {k: v * scale for k, v in new_delta.items()}
            else:
                calibrated = new_delta

            round_deltas[cid] = calibrated
            round_buffers[cid] = b_k
            round_weights[cid] = n_k
            if fl_config.use_decouple and h_k is not None:
                local_heads_dev[cid] = h_k

        curr_params, curr_buffers = aggregate_deltas_and_buffers(
            global_shared_params=curr_params,
            client_deltas=round_deltas,
            client_buffers=round_buffers,
            client_weights=round_weights,
        )

    state.global_shared_params = {k: v.detach().cpu().clone() for k, v in curr_params.items()}
    state.global_shared_buffers = {k: v.detach().cpu().clone() for k, v in curr_buffers.items()}
    state.local_heads = {
        cid: {k: v.detach().cpu().clone() for k, v in hd.items()}
        for cid, hd in local_heads_dev.items()
    }

    wall_time = time.perf_counter() - t0
    if verbose:
        print(
            f"[FedEraser] Done in {wall_time:.2f}s | Calib steps={len(calib_history)} "
            f"| Comm={comm_bytes/1e6:.3f} MB"
        )

    return UnlearningResult(
        name="FedEraser",
        state=state,
        comm_bytes=comm_bytes,
        wall_time=wall_time,
        total_local_epochs=total_local_epochs,
    )



def run_fedrecovery_unlearning(
    fedper_state: FLServerState,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    alpha: float = 1.0,
    noise_scale: float = 0.15,
    seed: int = 42,
    name: str = "FedRecovery",
    verbose: bool = True,
) -> UnlearningResult:
    """
    FedRecovery (Zhang et al., IEEE TIFS 2023) baseline:
      Strictly offline zero-recovery unlearning (0 MB comm).
      Subtracts historical contribution residual of target client `u` and adds
      calibrated Gaussian smoothing noise scaled to each layer's residual RMS norm.
    """
    t0 = time.perf_counter()
    state = copy_server_state(fedper_state)
    state.local_heads.pop(target_client, None)

    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    u_cum = state.cum_delta[target_client]

    with torch.no_grad():
        for pname, p_tensor in state.global_shared_params.items():
            res = alpha * u_cum[pname]
            p_tensor.sub_(res)
            rms = float(torch.sqrt((res.float() ** 2).mean() + 1e-16).item())
            std = noise_scale * rms
            if std > 0.0:
                noise = torch.randn(p_tensor.shape, generator=gen, dtype=torch.float32) * std
                p_tensor.add_(noise)

    wall_time = time.perf_counter() - t0
    if verbose:
        print(f"[{name}] Done in {wall_time:.3f}s | Offline r=0 | Comm=0.000 MB")

    return UnlearningResult(
        name=name,
        state=state,
        comm_bytes=0,
        wall_time=wall_time,
        total_local_epochs=0,
    )


def run_not_unlearning(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    fl_config: FLConfig,
    recover_rounds: int = 2,
    recover_local_epochs: int = 2,
    use_decouple: bool = True,
    negate_scope: str = "fusion",
    name: str = "NoT",
    verbose: bool = True,
) -> UnlearningResult:
    """
    NoT (Khalil et al., CVPR 2025) baseline adapted to FL:
      Requires no per-client historical update storage.
      Negates weights of selected layers (`negate_scope="fusion"` or `"stem_conv1"`
      for faithful CVPR'25 first-layer weight negation) to disrupt inter-layer
      co-adaptation, then runs `recover_rounds` of dense recovery on retain clients.
    """
    t0 = time.perf_counter()
    dev = fl_config.device
    state = copy_server_state(fedper_state)
    state.local_heads.pop(target_client, None)

    with torch.no_grad():
        for pname, p_tensor in state.global_shared_params.items():
            if (".bn." in pname) or (not pname.endswith(".weight")):
                continue
            if negate_scope == "fusion" and pname.startswith("fusion."):
                p_tensor.neg_()
            elif negate_scope == "stem_conv1" and pname.startswith("stems.") and pname.endswith(".conv1.depthwise.weight"):
                # Negate strictly the first depthwise kernel (not both depthwise & pointwise, which would cancel (-1)*(-1)=+1)
                p_tensor.neg_()

    retain_ids = [c.client_id for c in clients if c.client_id != target_client]
    client_map = {c.client_id: c for c in clients}
    dense_bytes = count_comm_bytes(state.global_shared_params)
    comm_bytes = 0
    total_local_epochs = 0

    if recover_rounds > 0:
        work_model = copy.deepcopy(model_template).to(dev)
        curr_params = {k: v.to(dev) for k, v in state.global_shared_params.items()}
        curr_buffers = {k: v.to(dev) for k, v in state.global_shared_buffers.items()}
        local_heads_dev = {
            cid: {k: v.to(dev) for k, v in hd.items()} for cid, hd in state.local_heads.items()
        }

        for _ in range(recover_rounds):
            round_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
            round_buffers: Dict[int, Dict[str, torch.Tensor]] = {}
            round_weights: Dict[int, int] = {}

            for cid in retain_ids:
                comm_bytes += 2 * dense_bytes
                delta_k, buf_k, head_k, n_k, _ = train_client_local(
                    model_template=model_template,
                    client=client_map[cid],
                    shared_params=curr_params,
                    shared_buffers=curr_buffers,
                    local_head=local_heads_dev.get(cid) if use_decouple else None,
                    epochs=recover_local_epochs,
                    batch_size=fl_config.batch_size,
                    lr=fl_config.lr,
                    weight_decay=fl_config.weight_decay,
                    use_decouple=use_decouple,
                    device=dev,
                    work_model=work_model,
                    keep_on_device=True,
                )
                total_local_epochs += recover_local_epochs
                round_deltas[cid] = delta_k
                round_buffers[cid] = buf_k
                round_weights[cid] = n_k
                if use_decouple and head_k is not None:
                    local_heads_dev[cid] = head_k

            curr_params, curr_buffers = aggregate_deltas_and_buffers(
                global_shared_params=curr_params,
                client_deltas=round_deltas,
                client_buffers=round_buffers,
                client_weights=round_weights,
            )

        state.global_shared_params = {k: v.detach().cpu().clone() for k, v in curr_params.items()}
        state.global_shared_buffers = {k: v.detach().cpu().clone() for k, v in curr_buffers.items()}
        state.local_heads = {
            cid: {k: v.detach().cpu().clone() for k, v in hd.items()}
            for cid, hd in local_heads_dev.items()
        }

    wall_time = time.perf_counter() - t0
    if verbose:
        print(f"[{name}] Done in {wall_time:.2f}s | Recover={recover_rounds} | Comm={comm_bytes/1e6:.3f} MB")

    return UnlearningResult(
        name=name,
        state=state,
        comm_bytes=comm_bytes,
        wall_time=wall_time,
        total_local_epochs=total_local_epochs,
    )


def run_mode_unlearning(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    fl_config: FLConfig,
    degrade_rounds: int = 2,
    guide_rounds: int = 3,
    degrade_lambda: float = 0.70,
    local_epochs: int = 2,
    use_decouple: bool = True,
    seed: int = 42,
    name: str = "MoDe",
    verbose: bool = True,
) -> UnlearningResult:
    """
    MoDe (Zhao et al., IEEE IoT-J 2024): Federated Unlearning with Momentum Degradation.
    Strictly data-free & target-client-offline:
      Phase 1 (Knowledge Erasure via Momentum Degradation, `degrade_rounds`):
        Initializes a target-free random degradation model and iteratively degrades the
        global model via momentum interpolation toward the degradation trajectory while
        updating with retain client gradients.
      Phase 2 (Memory Guidance, `guide_rounds`):
        Runs dense retain fine-tuning to restore retained discriminative performance.
    """
    t0 = time.perf_counter()
    dev = fl_config.device
    state = copy_server_state(fedper_state)
    state.local_heads.pop(target_client, None)

    retain_ids = [c.client_id for c in clients if c.client_id != target_client]
    client_map = {c.client_id: c for c in clients}

    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed + 9999)
    deg_model = MultimodalDecoupledCNN(
        modality_dims=model_template.modality_dims,
        num_classes=model_template.num_classes,
    ).to(dev)
    torch.random.set_rng_state(gen_state)

    shared_names = set(state.global_shared_params.keys())
    deg_params = {
        n: p.detach().clone() for n, p in deg_model.named_parameters() if n in shared_names
    }

    work_model = copy.deepcopy(model_template).to(dev)
    curr_params = {k: v.to(dev) for k, v in state.global_shared_params.items()}
    curr_buffers = {k: v.to(dev) for k, v in state.global_shared_buffers.items()}
    local_heads_dev = {
        cid: {k: v.to(dev) for k, v in hd.items()} for cid, hd in state.local_heads.items()
    }

    dense_bytes = count_comm_bytes(curr_params)
    comm_bytes = 0
    total_local_epochs = 0

    for _ in range(degrade_rounds):
        with torch.no_grad():
            for k in curr_params:
                curr_params[k].mul_(degrade_lambda).add_(deg_params[k], alpha=1.0 - degrade_lambda)

        r_deltas, r_bufs, r_w = {}, {}, {}
        for cid in retain_ids:
            comm_bytes += 2 * dense_bytes
            d_k, b_k, h_k, n_k, _ = train_client_local(
                model_template=model_template,
                client=client_map[cid],
                shared_params=curr_params,
                shared_buffers=curr_buffers,
                local_head=local_heads_dev.get(cid) if use_decouple else None,
                epochs=local_epochs,
                batch_size=fl_config.batch_size,
                lr=fl_config.lr,
                weight_decay=fl_config.weight_decay,
                use_decouple=use_decouple,
                device=dev,
                work_model=work_model,
                keep_on_device=True,
            )
            total_local_epochs += local_epochs
            r_deltas[cid] = d_k
            r_bufs[cid] = b_k
            r_w[cid] = n_k
            if use_decouple and h_k is not None:
                local_heads_dev[cid] = h_k

        curr_params, curr_buffers = aggregate_deltas_and_buffers(
            global_shared_params=curr_params,
            client_deltas=r_deltas,
            client_buffers=r_bufs,
            client_weights=r_w,
        )
        with torch.no_grad():
            for k in deg_params:
                deg_params[k].mul_(0.5).add_(curr_params[k], alpha=0.5)

    for _ in range(guide_rounds):
        r_deltas, r_bufs, r_w = {}, {}, {}
        for cid in retain_ids:
            comm_bytes += 2 * dense_bytes
            d_k, b_k, h_k, n_k, _ = train_client_local(
                model_template=model_template,
                client=client_map[cid],
                shared_params=curr_params,
                shared_buffers=curr_buffers,
                local_head=local_heads_dev.get(cid) if use_decouple else None,
                epochs=local_epochs,
                batch_size=fl_config.batch_size,
                lr=fl_config.lr,
                weight_decay=fl_config.weight_decay,
                use_decouple=use_decouple,
                device=dev,
                work_model=work_model,
                keep_on_device=True,
            )
            total_local_epochs += local_epochs
            r_deltas[cid] = d_k
            r_bufs[cid] = b_k
            r_w[cid] = n_k
            if use_decouple and h_k is not None:
                local_heads_dev[cid] = h_k

        curr_params, curr_buffers = aggregate_deltas_and_buffers(
            global_shared_params=curr_params,
            client_deltas=r_deltas,
            client_buffers=r_bufs,
            client_weights=r_w,
        )

    state.global_shared_params = {k: v.detach().cpu().clone() for k, v in curr_params.items()}
    state.global_shared_buffers = {k: v.detach().cpu().clone() for k, v in curr_buffers.items()}
    state.local_heads = {
        cid: {k: v.detach().cpu().clone() for k, v in hd.items()}
        for cid, hd in local_heads_dev.items()
    }

    wall_time = time.perf_counter() - t0
    if verbose:
        print(
            f"[{name}] Done in {wall_time:.2f}s | Degrade={degrade_rounds}, Guide={guide_rounds} "
            f"| Comm={comm_bytes/1e6:.3f} MB"
        )

    return UnlearningResult(
        name=name,
        state=state,
        comm_bytes=comm_bytes,
        wall_time=wall_time,
        total_local_epochs=total_local_epochs,
    )


def run_fedhydra_unlearning(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    fl_config: FLConfig,
    alpha: float = 1.0,
    recover_rounds: int = 2,
    recover_local_epochs: int = 2,
    use_decouple: bool = True,
    name: str = "FedHydra",
    verbose: bool = True,
) -> UnlearningResult:
    """
    FedHydra (IEEE TSC 2026) baseline:
      Human-centric parameter-efficient anti-backdoor unlearning.
      Splits the shared backbone into frozen front-end modality stems (`stems.*`)
      and back-end decision/fusion layers (`fusion.*`): subtracts `cum_delta[u]`
      only on `fusion.*` and performs `recover_rounds` (r=2) fine-tuning &
      communication strictly on `fusion.*`.
    """
    t0 = time.perf_counter()
    dev = fl_config.device
    state = copy_server_state(fedper_state)
    state.local_heads.pop(target_client, None)

    u_cum = state.cum_delta[target_client]
    mask_dict: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for pname, p_tensor in state.global_shared_params.items():
            if pname.startswith("fusion."):
                mask_dict[pname] = torch.ones_like(p_tensor)
                p_tensor.sub_(alpha * u_cum[pname])
            else:
                mask_dict[pname] = torch.zeros_like(p_tensor)

    retain_ids = [c.client_id for c in clients if c.client_id != target_client]
    client_map = {c.client_id: c for c in clients}
    fusion_bytes = count_comm_bytes(state.global_shared_params, mask_dict=mask_dict)
    comm_bytes = 0
    total_local_epochs = 0

    if recover_rounds > 0:
        work_model = copy.deepcopy(model_template).to(dev)
        curr_params = {k: v.to(dev) for k, v in state.global_shared_params.items()}
        curr_buffers = {k: v.to(dev) for k, v in state.global_shared_buffers.items()}
        local_heads_dev = {
            cid: {k: v.to(dev) for k, v in hd.items()} for cid, hd in state.local_heads.items()
        }
        mask_dev = {k: v.to(dev) for k, v in mask_dict.items()}

        for _ in range(recover_rounds):
            round_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
            round_buffers: Dict[int, Dict[str, torch.Tensor]] = {}
            round_weights: Dict[int, int] = {}

            for cid in retain_ids:
                comm_bytes += 2 * fusion_bytes
                delta_k, buf_k, head_k, n_k, _ = train_client_local(
                    model_template=model_template,
                    client=client_map[cid],
                    shared_params=curr_params,
                    shared_buffers=curr_buffers,
                    local_head=local_heads_dev.get(cid) if use_decouple else None,
                    epochs=recover_local_epochs,
                    batch_size=fl_config.batch_size,
                    lr=fl_config.lr,
                    weight_decay=0.0,
                    use_decouple=use_decouple,
                    device=dev,
                    param_mask=mask_dev,
                    work_model=work_model,
                    keep_on_device=True,
                )
                total_local_epochs += recover_local_epochs
                round_deltas[cid] = delta_k
                round_buffers[cid] = buf_k
                round_weights[cid] = n_k
                if use_decouple and head_k is not None:
                    local_heads_dev[cid] = head_k

            curr_params, curr_buffers = aggregate_deltas_and_buffers(
                global_shared_params=curr_params,
                client_deltas=round_deltas,
                client_buffers=round_buffers,
                client_weights=round_weights,
                param_mask=mask_dev,
            )

        state.global_shared_params = {k: v.detach().cpu().clone() for k, v in curr_params.items()}
        state.global_shared_buffers = {k: v.detach().cpu().clone() for k, v in curr_buffers.items()}
        state.local_heads = {
            cid: {k: v.detach().cpu().clone() for k, v in hd.items()}
            for cid, hd in local_heads_dev.items()
        }

    wall_time = time.perf_counter() - t0
    if verbose:
        print(f"[{name}] Done in {wall_time:.2f}s | Fusion-only r={recover_rounds} | Comm={comm_bytes/1e6:.3f} MB")

    return UnlearningResult(
        name=name,
        state=state,
        comm_bytes=comm_bytes,
        wall_time=wall_time,
        total_local_epochs=total_local_epochs,
    )


def allocate_modality_power_budgets(
    mod_sizes: Dict[str, int],
    mod_scores: Dict[str, float],
    total_k_ratio: float = 0.25,
    power_gamma: float = 6.0,
    min_ratio: float = 0.05,
    max_ratio: float = 0.55,
) -> Dict[str, int]:
    """
    Project power-weighted per-modality unlearning quotas onto an exact global budget:
      k_m proportional to (rho_m / mean(rho))^power_gamma, clipped to [min_ratio, max_ratio].
    """
    mean_s = float(np.mean(list(mod_scores.values()))) + 1e-12
    raw_w = {m: max(1e-6, (mod_scores[m] / mean_s) ** power_gamma) for m in mod_sizes}
    total_elems = sum(mod_sizes.values())
    target_total = max(1, int(round(total_k_ratio * total_elems)))
    denom = sum(mod_sizes[m] * raw_w[m] for m in mod_sizes) + 1e-12

    alloc: Dict[str, int] = {}
    for m, sz in mod_sizes.items():
        r_m = float(np.clip(total_k_ratio * total_elems * raw_w[m] / denom, min_ratio, max_ratio))
        alloc[m] = max(1, min(sz, int(round(r_m * sz))))

    diff = target_total - sum(alloc.values())
    order = sorted(mod_sizes.keys(), key=lambda m: mod_scores[m], reverse=(diff > 0))
    while diff != 0:
        changed = False
        for m in order:
            lo = max(1, int(math.ceil(min_ratio * mod_sizes[m])))
            hi = min(mod_sizes[m], int(math.floor(max_ratio * mod_sizes[m])))
            if diff > 0 and alloc[m] < hi:
                step = min(diff, hi - alloc[m])
                alloc[m] += step
                diff -= step
                changed = True
            elif diff < 0 and alloc[m] > lo:
                step = min(-diff, alloc[m] - lo)
                alloc[m] -= step
                diff += step
                changed = True
            if diff == 0:
                break
        if not changed:
            break
    return alloc


def run_ma_specdyn_fu_unlearning(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    departing_clients: Sequence[int],
    fl_config: FLConfig,
    alpha: float = 1.0,
    base_lam: float = 0.08,
    k_ratio: float = 0.25,
    power_gamma: float = 6.0,
    lam_power: float = 4.0,
    use_loo_bn: bool = True,
    use_curv_prop: bool = True,
    recover_rounds: int = 2,
    recover_local_epochs: int = 2,
    edge_structured: bool = True,
    use_decouple: bool = True,
    allowed_param_prefixes: Optional[Tuple[str, ...]] = None,
    name: str = "MA-SpecDyn-FU",
    verbose: bool = True,
) -> Tuple[UnlearningResult, Dict[str, object]]:
    """
    MA-SpecDyn-FU: Modality-Adaptive Spectral-Memory Dynamical Federated Unlearning.
    100% target-agnostic during FL training, strictly data-free & target-offline at exit:
      1. Exact Leave-One-Out (LOO) shared BatchNorm buffer de-biasing (closed-form, 0 comm).
      2. Algebraic leave-one-out centered dynamical discrepancy recovery from O(P) state h_k^(T):
           z_U^(T) = sum_{u in U} h_u^(T) - (w_U / (1 - w_U)) * sum_{k in R} h_k^(T).
      3. Parameter-free continuous Wiener spectral projection onto retained basis U_R:
           w_i = sigma_i^2 / (sigma_i^2 + mean(sigma^2)), z_perp = z_U - U_R diag(w) U_R^T z_U.
      4. Blind per-modality orthogonal dominance rho_m = ||z_perp,m||_2 / rms_{k in R}(||h_k,m||_2)
         driving exact-budget power allocation across modality stems & fusion.
      5. Server-edge decoupled execution: element-wise Top-k_m orthogonal subtraction +
         modality-adaptive damping on server, paired with channel-structured (Edge-STRUCT)
         sparse recovery on retained edge clients.
    """
    t0 = time.perf_counter()
    dev = fl_config.device
    state = copy_server_state(fedper_state)
    depart_set = set(departing_clients)

    if use_decouple and allowed_param_prefixes is None:
        for uid in departing_clients:
            state.local_heads.pop(uid, None)

    all_ids = [c.client_id for c in clients]
    retain_ids = [cid for cid in all_ids if cid not in depart_set]
    client_map = {c.client_id: c for c in clients}
    keys = list(state.global_shared_params.keys())

    h_src = fedper_state.h_states if (use_curv_prop and fedper_state.h_states) else fedper_state.cum_delta
    if fedper_state.client_agg_weights:
        client_w = dict(fedper_state.client_agg_weights)
    else:
        tot_n = float(sum(len(client_map[cid].train_dataset) for cid in all_ids))
        client_w = {cid: float(len(client_map[cid].train_dataset)) / tot_n for cid in all_ids}

    # 1. Exact Leave-One-Out Shared BN De-biasing
    if use_loo_bn and fedper_state.last_buffers:
        tot_r_w = sum(client_w[cid] for cid in retain_ids)
        new_bufs: Dict[str, torch.Tensor] = {}
        for bname, b_tpl in state.global_shared_buffers.items():
            if b_tpl.dtype in (torch.float32, torch.float64, torch.float16):
                acc = torch.zeros_like(b_tpl, dtype=torch.float32)
                for cid in retain_ids:
                    acc.add_(fedper_state.last_buffers[cid][bname].float(), alpha=client_w[cid] / tot_r_w)
                new_bufs[bname] = acc.to(b_tpl.dtype)
            else:
                new_bufs[bname] = b_tpl.clone()
        state.global_shared_buffers = new_bufs

    w_u_total = sum(client_w[uid] for uid in departing_clients)
    denom_r = max(1e-8, 1.0 - w_u_total)

    mod_groups = model_template.shared_module_groups(use_decouple=use_decouple)
    if allowed_param_prefixes is not None:
        active_mod_groups = {
            g: [p for p in plist if p.startswith(allowed_param_prefixes)]
            for g, plist in mod_groups.items()
        }
        active_mod_groups = {g: pl for g, pl in active_mod_groups.items() if pl}
    else:
        active_mod_groups = dict(mod_groups)
    p_to_mod = {pn: g for g, plist in mod_groups.items() for pn in plist}

    sens_scores: Dict[str, torch.Tensor] = {}
    z_perp_dict: Dict[str, torch.Tensor] = {}
    mod_perp_sq = {g: 0.0 for g in mod_groups}
    mod_ret_sq = {g: 0.0 for g in mod_groups}
    mod_zu_sq = {g: 0.0 for g in mod_groups}
    wiener_ranks: List[float] = []

    with torch.no_grad():
        for pname in keys:
            M_R = torch.stack([h_src[cid][pname].to(dev).reshape(-1) for cid in retain_ids], dim=1)
            U, S, _ = torch.linalg.svd(M_R, full_matrices=False)
            s2 = S ** 2
            tot_s2 = s2.sum()

            h_U = sum(h_src[uid][pname].to(dev).reshape(-1) for uid in departing_clients)
            z_U = h_U - (w_u_total / denom_r) * M_R.sum(dim=1)

            if float(tot_s2.item()) > 1e-12:
                tau = float(s2.mean().item()) + 1e-12
                w_spec = s2 / (s2 + tau)
                z_proj = U @ (w_spec * (U.T @ z_U))
                wiener_ranks.append(float(w_spec.sum().item()))
            else:
                z_proj = torch.zeros_like(z_U)
                wiener_ranks.append(0.0)
            z_perp = z_U - z_proj

            sens_scores[pname] = (z_perp.abs() / (z_proj.abs() + 1e-8)).view_as(state.global_shared_params[pname]).cpu()
            z_perp_dict[pname] = z_perp.view_as(state.global_shared_params[pname]).cpu()

            g = p_to_mod[pname]
            mod_perp_sq[g] += float((z_perp ** 2).sum().item())
            mod_zu_sq[g] += float((z_U ** 2).sum().item())
            mod_ret_sq[g] += float((M_R ** 2).sum().item()) / float(len(retain_ids))

        mod_rho = {g: math.sqrt(mod_perp_sq[g] / (mod_ret_sq[g] + 1e-12)) for g in active_mod_groups}
        mean_rho = float(np.mean(list(mod_rho.values()))) + 1e-12
        mod_sizes = {g: sum(sens_scores[p].numel() for p in plist) for g, plist in active_mod_groups.items()}

        alloc_counts = allocate_modality_power_budgets(
            mod_sizes=mod_sizes,
            mod_scores=mod_rho,
            total_k_ratio=k_ratio,
            power_gamma=power_gamma,
            min_ratio=0.05,
            max_ratio=0.55,
        )

        srv_mask: Dict[str, torch.Tensor] = {k: torch.zeros_like(sens_scores[k]) for k in keys}
        for g, plist in active_mod_groups.items():
            rel = mod_rho[g] / mean_rho
            if lam_power > 0.0:
                lam_g = float(np.clip(base_lam * (rel ** lam_power), 0.01, 0.30))
                alpha_g = float(np.clip(alpha * (rel ** 2), 0.7, 1.8))
            else:
                lam_g = base_lam
                alpha_g = alpha

            mod_sc = torch.cat([sens_scores[p].reshape(-1) for p in plist])
            n_sel = alloc_counts[g]
            _, top_i = torch.topk(mod_sc, k=n_sel, largest=True, sorted=False)
            fm = torch.zeros_like(mod_sc)
            fm[top_i] = 1.0
            off = 0
            for p in plist:
                n = sens_scores[p].numel()
                m_t = fm[off : off + n].view_as(sens_scores[p]).clone()
                srv_mask[p] = m_t
                off += n
                upd = (1.0 - lam_g) * (state.global_shared_params[p] - alpha_g * z_perp_dict[p])
                state.global_shared_params[p].copy_(torch.where(m_t > 0.5, upd, state.global_shared_params[p]))

        if edge_structured:
            rec_mask: Dict[str, torch.Tensor] = {k: torch.zeros_like(sens_scores[k]) for k in keys}
            for g, plist in active_mod_groups.items():
                units: List[Tuple[str, int, float, int]] = []
                for p in plist:
                    mod_e = srv_mask[p] * (z_perp_dict[p].abs() + 1e-6)
                    if mod_e.ndim >= 2:
                        oc = mod_e.shape[0]
                        pc = mod_e.numel() // oc
                        csc = mod_e.reshape(oc, -1).mean(dim=1)
                        for ci in range(oc):
                            units.append((p, ci, float(csc[ci].item()), pc))
                    else:
                        units.append((p, -1, float(mod_e.mean().item()), int(mod_e.numel())))
                units.sort(key=lambda x: x[2], reverse=True)
                used = 0
                for p, ci, _, nel in units:
                    if used >= alloc_counts[g]:
                        break
                    if ci >= 0:
                        rec_mask[p][ci] = 1.0
                    else:
                        rec_mask[p].fill_(1.0)
                    used += nel
        else:
            rec_mask = srv_mask

    total_p = sum(t.numel() for t in state.global_shared_params.values())
    num_channels = sum(t.shape[0] if t.ndim >= 2 else 1 for t in state.global_shared_params.values())
    mask_overhead_bytes = (num_channels + 7) // 8 if edge_structured else (total_p + 7) // 8
    sparse_bytes = count_comm_bytes(state.global_shared_params, mask_dict=rec_mask)
    comm_bytes = len(retain_ids) * mask_overhead_bytes if recover_rounds > 0 else 0
    total_local_epochs = 0

    if recover_rounds > 0:
        work_model = copy.deepcopy(model_template).to(dev)
        curr_p = {k: v.to(dev) for k, v in state.global_shared_params.items()}
        curr_b = {k: v.to(dev) for k, v in state.global_shared_buffers.items()}
        heads_d = (
            {cid: {k: v.to(dev) for k, v in hd.items()} for cid, hd in state.local_heads.items()}
            if use_decouple
            else {}
        )
        mask_d = {k: v.to(dev) for k, v in rec_mask.items()}

        for _ in range(recover_rounds):
            r_deltas, r_bufs, r_w = {}, {}, {}
            for cid in retain_ids:
                comm_bytes += 2 * sparse_bytes
                d_k, b_k, h_k, n_k, _ = train_client_local(
                    model_template=model_template,
                    client=client_map[cid],
                    shared_params=curr_p,
                    shared_buffers=curr_b,
                    local_head=heads_d.get(cid) if use_decouple else None,
                    epochs=recover_local_epochs,
                    batch_size=fl_config.batch_size,
                    lr=fl_config.lr,
                    weight_decay=0.0,
                    use_decouple=use_decouple,
                    device=dev,
                    param_mask=mask_d,
                    work_model=work_model,
                    keep_on_device=True,
                )
                total_local_epochs += recover_local_epochs
                r_deltas[cid] = d_k
                r_bufs[cid] = b_k
                r_w[cid] = n_k
                if use_decouple and h_k is not None:
                    heads_d[cid] = h_k
            curr_p, curr_b = aggregate_deltas_and_buffers(curr_p, r_deltas, r_bufs, r_w, param_mask=mask_d)

        state.global_shared_params = {k: v.detach().cpu().clone() for k, v in curr_p.items()}
        state.global_shared_buffers = {k: v.detach().cpu().clone() for k, v in curr_b.items()}
        if use_decouple:
            state.local_heads = {
                cid: {k: v.detach().cpu().clone() for k, v in hd.items()}
                for cid, hd in heads_d.items()
            }

    wall_time = time.perf_counter() - t0
    diag: Dict[str, object] = {
        "mean_wiener_rank": float(np.mean(wiener_ranks)),
        "orth_energy_pct": 100.0 * sum(mod_perp_sq.values()) / (sum(mod_zu_sq.values()) + 1e-12),
        "mod_rel_rho": {g: mod_rho[g] / mean_rho for g in active_mod_groups},
        "mod_alloc_pct": {g: 100.0 * alloc_counts[g] / mod_sizes[g] for g in active_mod_groups},
        "actual_rec_sparse_pct": 100.0 * sum(float(m.sum().item()) for m in rec_mask.values()) / max(1, total_p),
    }
    if verbose:
        print(
            f"[{name}] Done in {wall_time:.2f}s | WienerRank={diag['mean_wiener_rank']:.2f} "
            f"| OrthE={diag['orth_energy_pct']:.2f}% | Recover={recover_rounds} "
            f"| Comm={comm_bytes/1e6:.3f} MB"
        )

    res = UnlearningResult(
        name=name,
        state=state,
        comm_bytes=comm_bytes,
        wall_time=wall_time,
        total_local_epochs=total_local_epochs,
    )
    return res, diag
