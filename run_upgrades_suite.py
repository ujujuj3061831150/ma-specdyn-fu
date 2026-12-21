"""
run_upgrades_suite.py

Standalone scientific upgrade suite for MA-SpecDyn-FU (zero modifications to
canonical workspace code or locked results/ma_specdyn_* tables):

  1. Extended Sibling Baselines (Task 1, canonical 5.5 Hz sine backdoor):
       - SFU (Li et al., TMLR 2026) [relaxed: target online 1-shot GA]
       - SSFU-adapted (Daluwatta et al., IoT-J 2026) [adapted: target risk mask + GA]
     Alongside FedPer, Retrain, MoDe, NoT-Full, FedHydra, MA-SpecDyn-FU (r=2, Edge-STRUCT).

  2. Multi-Threat Stress Matrix across WESAD, MHEALTH, PAMAP2 (3 seeds):
       - Task 2: Non-periodic localized DC pulse/spike trigger (0.35 s, amp=+2.5)
                 + checks blind modality dominance rel_rho ranking!
       - Task 3: Clean-signal label-flipping poisoning (40% non-target -> class 1, NO waveform!)
       - Task 4: Benign natural client exit (poison_ratio=0.0, pure GDPR deletion)

  3. Sequential Continual Multi-Client Exit (-1 -> -1 -> -1) vs Simultaneous (-3):
       - Directly tests FedSOUL-style sequential request stability across all 3 datasets.

Outputs saved to ./results/upgrades/
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_loader import (
    ClientDatasetBundle,
    MultimodalTimeSeriesDataset,
    load_mhealth,
    load_pamap2,
    load_wesad,
)
from fl_core import (
    FLConfig,
    FLServerState,
    aggregate_deltas_and_buffers,
    clone_tensor_dict,
    copy_server_state,
    count_comm_bytes,
    extract_shared_buffers,
    extract_shared_params,
    load_into_model,
    run_federated_training,
    set_seed,
    train_client_local,
)
from metrics_privacy import (
    compute_target_kl_jsd,
    evaluate_retain_utility,
    evaluate_target_mia_and_asr,
)
from models import MultimodalDecoupledCNN
from unlearning import (
    UnlearningResult,
    run_fedhydra_unlearning,
    run_ma_specdyn_fu_unlearning,
    run_mode_unlearning,
    run_not_unlearning,
)


DATASET_META = {
    "wesad": ("./data/WESAD", load_wesad, 320, 160, 32.0, ("ppg", "acc")),
    "mhealth": ("./data/MHEALTHDATASET", load_mhealth, 200, 100, 50.0, ("ecg", "chest_acc")),
    "pamap2": ("./data/PAMAP2_Dataset", load_pamap2, 200, 100, 50.0, ("hr_temp", "hand_imu")),
}


def load_base(mode: str, seed: int, poison_ratio: float = 0.20) -> Tuple[List[ClientDatasetBundle], Dict[str, int], int, int]:
    ddir, fn, seq_len, step_len, _fs, _ch = DATASET_META[mode]
    return fn(
        data_dir=ddir,
        seq_len=seq_len,
        step_len=step_len,
        target_client=0,
        poison_ratio=poison_ratio,
        backdoor_target_label=1,
        seed=seed,
    )


def _clone_ds_mods(ds: MultimodalTimeSeriesDataset) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    mods = {m: t.detach().cpu().numpy().copy() for m, t in ds.data.items()}
    y = ds.labels.detach().cpu().numpy().copy()
    return mods, y


def inject_square_dc_trigger_inplace(
    mods: Dict[str, np.ndarray],
    indices: np.ndarray,
    trigger_channels: Sequence[str],
    fs: float,
    amplitude: float = 2.2,
    freq_hz: float = 1.2,
) -> None:
    """
    Inject a non-sinusoidal, non-zero-mean unipolar square-wave pulse train
    (broadband odd harmonics + positive DC shift) across the window so GAP
    retains the trigger signal cleanly while breaking zero-mean sine symmetry.
    """
    if len(indices) == 0:
        return
    seq_len = next(iter(mods.values())).shape[-1]
    t = np.arange(seq_len, dtype=np.float32) / float(fs)
    sq = (np.sin(2.0 * np.pi * freq_hz * t) >= 0.0).astype(np.float32) * float(amplitude)
    for mod in trigger_channels:
        if mod in mods:
            mods[mod][indices, :, :] += sq[None, None, :]


def build_task_clients(mode: str, task: str, seed: int) -> Tuple[List[ClientDatasetBundle], Dict[str, int], int, int]:
    """
    task in {"sine", "pulse", "labelflip", "benign"}
    Always uses exact chronological splits & z-score stats from data_loader.
    """
    if task == "sine":
        return load_base(mode, seed, poison_ratio=0.20)

    clients, mod_dims, ncls, seq_len = load_base(mode, seed, poison_ratio=0.0)
    _ddir, _fn, _sl, _st, fs, trig_ch = DATASET_META[mode]
    c0 = clients[0]

    if task == "benign":
        c0.backdoor_test_dataset = None
        return clients, mod_dims, ncls, seq_len

    tr_mods, tr_y = _clone_ds_mods(c0.clean_train_dataset)
    te_mods, te_y = _clone_ds_mods(c0.test_dataset)
    rng = np.random.default_rng(seed + 2000)

    if task == "pulse":
        non_t_tr = np.where(tr_y != 1)[0]
        n_p = max(1, int(round(len(tr_y) * 0.20)))
        p_idx = rng.choice(non_t_tr, size=min(n_p, len(non_t_tr)), replace=False)
        inject_square_dc_trigger_inplace(tr_mods, p_idx, trig_ch, fs=fs, amplitude=2.2, freq_hz=1.2)
        tr_y_p = tr_y.copy()
        tr_y_p[p_idx] = 1
        c0.train_dataset = MultimodalTimeSeriesDataset(tr_mods, tr_y_p)

        non_t_te = np.where(te_y != 1)[0]
        if len(non_t_te) > 0:
            p_te = {m: arr[non_t_te].copy() for m, arr in te_mods.items()}
            inject_square_dc_trigger_inplace(p_te, np.arange(len(non_t_te)), trig_ch, fs=fs, amplitude=2.2, freq_hz=1.2)
            c0.backdoor_test_dataset = MultimodalTimeSeriesDataset(p_te, np.full(len(non_t_te), 1, dtype=np.int64))
        else:
            c0.backdoor_test_dataset = None
        return clients, mod_dims, ncls, seq_len

    if task == "labelflip":
        # Clean-signal label-flipping: NO waveform modification at all!
        non_t_tr = np.where(tr_y != 1)[0]
        n_p = max(1, int(round(len(tr_y) * 0.40)))
        p_idx = rng.choice(non_t_tr, size=min(n_p, len(non_t_tr)), replace=False)
        tr_y_p = tr_y.copy()
        tr_y_p[p_idx] = 1
        c0.train_dataset = MultimodalTimeSeriesDataset(tr_mods, tr_y_p)

        # Flip-ASR probe: clean non-target test windows of Client 0 checked for target class 1 prediction
        non_t_te = np.where(te_y != 1)[0]
        if len(non_t_te) > 0:
            p_te = {m: arr[non_t_te].copy() for m, arr in te_mods.items()}
            c0.backdoor_test_dataset = MultimodalTimeSeriesDataset(p_te, np.full(len(non_t_te), 1, dtype=np.int64))
        else:
            c0.backdoor_test_dataset = None
        return clients, mod_dims, ncls, seq_len

    raise ValueError(f"Unknown task: {task}")


def run_sfu_relaxed(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    fl_config: FLConfig,
    energy_thr: float = 0.90,
    ga_epochs: int = 3,
    ga_lr: float = 2e-3,
    recover_rounds: int = 1,
) -> UnlearningResult:
    """
    SFU (Li et al., TMLR 2026) faithful subspace-complement adaptation [RELAXED: target-online]:
      - Remaining clients upload 1-epoch gradient descent updates forming subspace basis U_R via SVD.
      - Departing target client (online) computes gradient ascent delta_ga on its own data.
      - Server projects delta_ga onto orthogonal complement of U_R:
          delta_perp = delta_ga - U_R (U_R^T delta_ga)
        updates theta += delta_perp, discards target head, and runs brief retain stabilization.
    """
    t0 = time.perf_counter()
    state = copy_server_state(fedper_state)
    client_map = {c.client_id: c for c in clients}
    retain_ids = [c.client_id for c in clients if c.client_id != target_client]
    dense_bytes = count_comm_bytes(state.global_shared_params)
    comm_bytes = 0
    tot_epochs = 0

    # 1. Retained client gradient subspace (1 local epoch on remaining clients)
    ret_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    for cid in retain_ids:
        comm_bytes += 2 * dense_bytes
        d_k, _b_k, _h_k, _n_k, _ = train_client_local(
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
        ret_deltas[cid] = d_k
        tot_epochs += 1

    # 2. Target client online gradient ascent update (relaxed assumption!)
    comm_bytes += 2 * dense_bytes
    d_ga, _, _, _, _ = train_client_local(
        model_template=model_template,
        client=client_map[target_client],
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
    tot_epochs += ga_epochs

    # 3. Project delta_ga onto orthogonal complement of retained subspace per tensor
    with torch.no_grad():
        for pname, pval in state.global_shared_params.items():
            mat = torch.stack([ret_deltas[cid][pname].float().reshape(-1) for cid in retain_ids], dim=1)
            g_vec = d_ga[pname].float().reshape(-1)
            if mat.norm().item() > 1e-12:
                U, S, _ = torch.linalg.svd(mat, full_matrices=False)
                e = S.pow(2)
                tot_e = e.sum().clamp_min(1e-12)
                cum_e = torch.cumsum(e, dim=0) / tot_e
                r = int((cum_e < energy_thr).sum().item()) + 1
                r = min(r, U.shape[1])
                Ur = U[:, :r]
                g_perp = g_vec - Ur @ (Ur.T @ g_vec)
            else:
                g_perp = g_vec
            state.global_shared_params[pname] = (pval.float() + g_perp.view_as(pval)).to(pval.dtype)
    state.local_heads.pop(target_client, None)

    # 4. Brief retain stabilization
    for _ in range(recover_rounds):
        rd, rb, rw = {}, {}, {}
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
            rd[cid], rb[cid], rw[cid] = d_k, b_k, n_k
            tot_epochs += 1
            if fl_config.use_decouple and h_k is not None:
                state.local_heads[cid] = h_k
        state.global_shared_params, state.global_shared_buffers = aggregate_deltas_and_buffers(
            state.global_shared_params, rd, rb, rw
        )

    return UnlearningResult(
        name="SFU (TMLR'26*)",
        state=state,
        comm_bytes=comm_bytes,
        wall_time=time.perf_counter() - t0,
        total_local_epochs=tot_epochs,
    )


def run_ssfu_adapted(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    target_client: int,
    fl_config: FLConfig,
    risk_ratio: float = 0.25,
    ga_epochs: int = 3,
    ga_lr: float = 2e-3,
    recover_rounds: int = 2,
) -> UnlearningResult:
    """
    SSFU-adapted (Daluwatta et al., IoT-J 2026) semantic risk-masked ascent [ADAPTED]:
      - Scores parameter sensitivity using target-vs-retain cumulative update ratio
        (approximating semantic risk localization without proprietary risk ensemble).
      - Applies gradient ascent (target online) masked to top `risk_ratio` coordinates,
        discards target head, then runs `recover_rounds` retain fine-tuning rounds.
    """
    t0 = time.perf_counter()
    state = copy_server_state(fedper_state)
    client_map = {c.client_id: c for c in clients}
    retain_ids = [c.client_id for c in clients if c.client_id != target_client]
    dense_bytes = count_comm_bytes(state.global_shared_params)
    comm_bytes = 2 * dense_bytes
    tot_epochs = ga_epochs

    # 1. Target semantic risk mask from relative parameter drift magnitude
    scores_all = []
    score_map = {}
    for pname in state.global_shared_params:
        u_abs = fedper_state.cum_delta[target_client][pname].float().abs()
        r_abs = torch.stack([fedper_state.cum_delta[cid][pname].float().abs() for cid in retain_ids], dim=0).mean(dim=0)
        sc = u_abs / (r_abs + 1e-8)
        score_map[pname] = sc
        scores_all.append(sc.reshape(-1))
    flat_sc = torch.cat(scores_all)
    k = max(1, int(round(risk_ratio * flat_sc.numel())))
    thr = torch.topk(flat_sc, k).values[-1].item()
    masks = {pname: (sc >= thr).float() for pname, sc in score_map.items()}

    # 2. Target-client gradient ascent restricted to high-risk semantic mask
    d_ga, _, _, _, _ = train_client_local(
        model_template=model_template,
        client=client_map[target_client],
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
    with torch.no_grad():
        for pname, pval in state.global_shared_params.items():
            state.global_shared_params[pname] = (pval.float() + masks[pname] * d_ga[pname].float()).to(pval.dtype)
    state.local_heads.pop(target_client, None)

    # 3. Retain fine-tuning recovery rounds
    for _ in range(recover_rounds):
        rd, rb, rw = {}, {}, {}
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
            rd[cid], rb[cid], rw[cid] = d_k, b_k, n_k
            tot_epochs += 1
            if fl_config.use_decouple and h_k is not None:
                state.local_heads[cid] = h_k
        state.global_shared_params, state.global_shared_buffers = aggregate_deltas_and_buffers(
            state.global_shared_params, rd, rb, rw
        )

    return UnlearningResult(
        name="SSFU (IoT-J'26*)",
        state=state,
        comm_bytes=comm_bytes,
        wall_time=time.perf_counter() - t0,
        total_local_epochs=tot_epochs,
    )


def eval_row(
    name: str,
    st: FLServerState,
    tmpl: MultimodalDecoupledCNN,
    rt_m: MultimodalDecoupledCNN,
    clients: Sequence[ClientDatasetBundle],
    cached_head: Dict[str, torch.Tensor],
    clean_loader: DataLoader,
    dev: str,
    seed: int,
    comm_mb: float,
    wall_time: float,
    rt_time: float,
    target_ids: Sequence[int] = (0,),
) -> Dict[str, float]:
    # Support multi-client retain eval by passing departed list via clients filter
    depart_set = set(target_ids)
    if len(depart_set) == 1:
        ret_acc, ret_f1, worst_acc = evaluate_retain_utility(tmpl, st, clients, 0, True, dev)
    else:
        rem_clients = [c for c in clients if c.client_id not in depart_set]
        # evaluate_retain_utility skips target_client; pass -1 so all rem_clients are included
        ret_acc, ret_f1, worst_acc = evaluate_retain_utility(tmpl, st, rem_clients, -1, True, dev)

    head_ovr = None if name == "Retrain (Upper)" else cached_head
    if clients[0].backdoor_test_dataset is not None:
        mia_acc, _, asr = evaluate_target_mia_and_asr(
            tmpl, st, clients, 0, True, dev, audit_head_override=head_ovr, seed=seed
        )
    else:
        mia_acc, _, asr = evaluate_target_mia_and_asr(
            tmpl, st, clients, 0, True, dev, audit_head_override=head_ovr, seed=seed
        )
        asr = float("nan")

    u_m = copy.deepcopy(tmpl).to(dev)
    load_into_model(u_m, st.global_shared_params, st.global_shared_buffers, cached_head)
    kl, jsd = compute_target_kl_jsd(u_m, rt_m, clean_loader, dev, eps=1e-7)
    return {
        "retain_acc": ret_acc,
        "macro_f1": ret_f1,
        "worst_acc": worst_acc,
        "mia_gap": abs(mia_acc - 50.0),
        "asr": asr,
        "kl": kl,
        "jsd": jsd,
        "comm_mb": comm_mb,
        "speedup": rt_time / max(wall_time, 1e-6) if wall_time > 0 else 0.0,
    }


def agg_stats(rows: List[Dict[str, float]], keys: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if not np.isnan(r[k])]
        if not vals:
            out[k] = (float("nan"), float("nan"))
        else:
            out[k] = (float(np.mean(vals)), float(np.std(vals)))
    return out


def save_csv_and_md(path_prefix: str, title: str, data: Dict[str, List[Dict[str, float]]], order: Sequence[str]) -> None:
    keys = ["retain_acc", "macro_f1", "worst_acc", "mia_gap", "asr", "kl", "jsd", "comm_mb", "speedup"]
    with open(path_prefix + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")])
        for name in order:
            st = agg_stats(data[name], keys)
            w.writerow([name] + [f"{st[k][0]:.4f}" if s == 0 else f"{st[k][1]:.4f}" for k in keys for s in (0, 1)])

    lines = [
        f"### {title}",
        "| Method | Retain Acc (%) | Macro-F1 (%) | Worst-Client (%) | MIA Gap (%) | ASR/Flip (%) | KL vs RT (nats) | JSD (nats) | Comm (MB) | Speedup |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in order:
        st = agg_stats(data[name], keys)
        asr_s = "-" if np.isnan(st["asr"][0]) else f"{st['asr'][0]:.2f} ± {st['asr'][1]:.2f}"
        spd_s = "-" if name == "FedPer (Before)" else f"{st['speedup'][0]:.2f} ± {st['speedup'][1]:.2f}x"
        lines.append(
            f"| {name} | {st['retain_acc'][0]:.2f} ± {st['retain_acc'][1]:.2f} | "
            f"{st['macro_f1'][0]:.2f} ± {st['macro_f1'][1]:.2f} | "
            f"{st['worst_acc'][0]:.2f} ± {st['worst_acc'][1]:.2f} | "
            f"{st['mia_gap'][0]:.2f} ± {st['mia_gap'][1]:.2f} | "
            f"{asr_s} | {st['kl'][0]:.4f} ± {st['kl'][1]:.4f} | "
            f"{st['jsd'][0]:.4f} ± {st['jsd'][1]:.4f} | {st['comm_mb'][0]:.3f} | {spd_s} |"
        )
    with open(path_prefix + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_task(task: str, datasets: Sequence[str], seeds: Sequence[int], out_dir: str) -> None:
    print(f"\n==================== TASK: {task.upper()} ====================", flush=True)
    macro_recs: Dict[str, List[Dict[str, float]]] = {}
    order_ref: List[str] = []
    pulse_rho_hits = []

    for mode in datasets:
        recs: Dict[str, List[Dict[str, float]]] = {}
        order: List[str] = []
        for seed in seeds:
            set_seed(seed)
            clients, mod_dims, ncls, _ = build_task_clients(mode, task, seed)
            cfg = FLConfig(num_rounds=30, local_epochs=2, batch_size=128, lr=5e-3, use_decouple=True)
            dev = cfg.device
            for c in clients:
                c.to(dev)
            all_ids = [c.client_id for c in clients]
            retain_ids = [cid for cid in all_ids if cid != 0]

            set_seed(seed)
            init_m = MultimodalDecoupledCNN(mod_dims, ncls)
            init_p = extract_shared_params(init_m, True)
            init_b = extract_shared_buffers(init_m, True)

            set_seed(seed)
            fp_st, tmpl = run_federated_training(
                clients, all_ids, mod_dims, ncls, cfg, init_p, init_b,
                record_calib_history=False, verbose=False, track_specdyn=True,
            )
            cached_head = clone_tensor_dict(fp_st.local_heads[0])

            set_seed(seed)
            rt_st, _ = run_federated_training(
                clients, retain_ids, mod_dims, ncls, cfg, init_p, init_b,
                record_calib_history=False, verbose=False, track_specdyn=False,
            )
            rt_m = copy.deepcopy(tmpl).to(dev)
            load_into_model(rt_m, rt_st.global_shared_params, rt_st.global_shared_buffers, cached_head)
            clean_loader = DataLoader(clients[0].clean_train_dataset, batch_size=256, shuffle=False, num_workers=0)

            items = [
                ("FedPer (Before)", fp_st, 0.0, 0.0),
                ("Retrain (Upper)", rt_st, rt_st.comm_bytes / 1e6, rt_st.wall_time),
            ]

            set_seed(seed)
            sfu_r = run_sfu_relaxed(fp_st, tmpl, clients, 0, cfg)
            items.append(("SFU (TMLR'26*)", sfu_r.state, sfu_r.comm_bytes / 1e6, sfu_r.wall_time))

            set_seed(seed)
            ssfu_r = run_ssfu_adapted(fp_st, tmpl, clients, 0, cfg)
            items.append(("SSFU (IoT-J'26*)", ssfu_r.state, ssfu_r.comm_bytes / 1e6, ssfu_r.wall_time))

            if task != "sine":
                set_seed(seed)
                ntf_r = run_not_unlearning(fp_st, tmpl, clients, 0, cfg, recover_rounds=5, negate_scope="stem_conv1", verbose=False)
                items.append(("NoT-Full (Stem-L1, r=5)", ntf_r.state, ntf_r.comm_bytes / 1e6, ntf_r.wall_time))
                set_seed(seed)
                md_r = run_mode_unlearning(fp_st, tmpl, clients, 0, cfg, degrade_rounds=2, guide_rounds=3, degrade_lambda=0.70, verbose=False)
                items.append(("MoDe (IoT-J'24)", md_r.state, md_r.comm_bytes / 1e6, md_r.wall_time))
                set_seed(seed)
                hy_r = run_fedhydra_unlearning(fp_st, tmpl, clients, 0, cfg, alpha=1.0, recover_rounds=2, verbose=False)
                items.append(("FedHydra (TSC'26)", hy_r.state, hy_r.comm_bytes / 1e6, hy_r.wall_time))

            set_seed(seed)
            ms0_r, _ = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0], cfg, recover_rounds=0, edge_structured=True, verbose=False)
            items.append(("MA-SpecDyn-FU (r=0)", ms0_r.state, 0.0, ms0_r.wall_time))

            set_seed(seed)
            ms2_r, diag = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0], cfg, recover_rounds=2, edge_structured=True, verbose=False)
            items.append(("MA-SpecDyn-FU (r=2, Edge-STRUCT)", ms2_r.state, ms2_r.comm_bytes / 1e6, ms2_r.wall_time))

            if task == "pulse" and isinstance(diag, dict):
                rel_rho = diag.get("rel_rho") or diag.get("mod_rel_rho") or {}
                if not rel_rho:
                    for k_d, v_d in diag.items():
                        if isinstance(v_d, dict) and any("stem" in str(kk) for kk in v_d.keys()):
                            rel_rho = v_d
                            break
                if rel_rho:
                    stem_items = sorted(
                        [(k_s, float(v_s)) for k_s, v_s in rel_rho.items() if "stem" in k_s],
                        key=lambda kv: -kv[1],
                    )
                    top2 = {kv[0].replace("stem_", "").replace("stems.", "") for kv in stem_items[:2]}
                    truth = set(DATASET_META[mode][5])
                    hits = len(top2 & truth)
                    pulse_rho_hits.append((mode, seed, hits, stem_items))
                    print(f"  [PULSE BLIND RHO] {mode} seed={seed}: hits={hits}/2 top2={sorted(top2)} truth={sorted(truth)}", flush=True)

            for name, st_obj, cm, wt in items:
                if name not in recs:
                    recs[name] = []
                    order.append(name)
                if name not in macro_recs:
                    macro_recs[name] = []
                    order_ref.append(name)
                row = eval_row(name, st_obj, tmpl, rt_m, clients, cached_head, clean_loader, dev, seed, cm, wt, rt_st.wall_time)
                recs[name].append(row)
                macro_recs[name].append(row)

            print(f"  Done {task} | {mode} | seed={seed}", flush=True)

        save_csv_and_md(
            os.path.join(out_dir, f"task_{task}_{mode}"),
            f"Task [{task.upper()}] — {mode.upper()} ({len(seeds)}-Seed Mean ± Std)",
            recs,
            order,
        )

    save_csv_and_md(
        os.path.join(out_dir, f"task_{task}_macro"),
        f"Task [{task.upper()}] — Macro Average Across {','.join(d.upper() for d in datasets)}",
        macro_recs,
        order_ref,
    )
    if pulse_rho_hits:
        tot_hits = sum(x[2] for x in pulse_rho_hits)
        tot_possible = 2 * len(pulse_rho_hits)
        with open(os.path.join(out_dir, "task_pulse_blind_rho.md"), "w", encoding="utf-8") as f:
            f.write(f"### Pulse Trigger Blind Modality Localization: {tot_hits}/{tot_possible}\n")
            for mode, seed, hits, items in pulse_rho_hits:
                s_str = ", ".join(f"{k}={v:.3f}" for k, v in items)
                f.write(f"- `{mode}` seed={seed}: hits={hits}/2 | {s_str}\n")
        print(f"  >>> PULSE BLIND LOCALIZATION TOTAL: {tot_hits}/{tot_possible}", flush=True)


def run_sequential_exit(datasets: Sequence[str], seeds: Sequence[int], out_dir: str) -> None:
    print("\n==================== TASK: SEQUENTIAL EXIT (-1 -> -1 -> -1) ====================", flush=True)
    lines = [
        f"### Sequential Continual Exit (-1 -> -1 -> -1) vs Simultaneous (-3) ({len(seeds)}-Seed Mean ± Std)",
        "| Dataset | Mode | Remain Acc (%) | Worst-Client (%) | Client-0 ASR (%) | Client-0 KL vs RT (nats) | Total Comm (MB) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    csv_rows = []
    for mode in datasets:
        seq_rows = []
        sim_rows = []
        rt_rows = []
        for seed in seeds:
            set_seed(seed)
            clients, mod_dims, ncls, _ = load_base(mode, seed, poison_ratio=0.20)
            cfg = FLConfig(num_rounds=30, local_epochs=2, batch_size=128, lr=5e-3, use_decouple=True)
            dev = cfg.device
            for c in clients:
                c.to(dev)
            all_ids = [c.client_id for c in clients]
            rem_ids = [cid for cid in all_ids if cid not in {0, 1, 2}]

            set_seed(seed)
            init_m = MultimodalDecoupledCNN(mod_dims, ncls)
            init_p = extract_shared_params(init_m, True)
            init_b = extract_shared_buffers(init_m, True)

            set_seed(seed)
            fp_st, tmpl = run_federated_training(
                clients, all_ids, mod_dims, ncls, cfg, init_p, init_b,
                record_calib_history=False, verbose=False, track_specdyn=True,
            )
            cached_head = clone_tensor_dict(fp_st.local_heads[0])

            set_seed(seed)
            rt_st, _ = run_federated_training(
                clients, rem_ids, mod_dims, ncls, cfg, init_p, init_b,
                record_calib_history=False, verbose=False, track_specdyn=False,
            )
            rt_m = copy.deepcopy(tmpl).to(dev)
            load_into_model(rt_m, rt_st.global_shared_params, rt_st.global_shared_buffers, cached_head)
            clean_loader = DataLoader(clients[0].clean_train_dataset, batch_size=256, shuffle=False, num_workers=0)

            # Simultaneous (-3)
            set_seed(seed)
            sim_r, _ = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0, 1, 2], cfg, recover_rounds=2, edge_structured=True, verbose=False)
            sim_rows.append(eval_row("MA-SpecDyn-FU (Sim -3)", sim_r.state, tmpl, rt_m, clients, cached_head, clean_loader, dev, seed, sim_r.comm_bytes / 1e6, sim_r.wall_time, rt_st.wall_time, target_ids=(0, 1, 2)))

            # Sequential (-1 -> -1 -> -1)
            cur_st = copy_server_state(fp_st)
            cur_clients = list(clients)
            tot_comm = 0.0
            tot_wt = 0.0
            for dep in [0, 1, 2]:
                set_seed(seed + 100 + dep)
                sr, _ = run_ma_specdyn_fu_unlearning(cur_st, tmpl, cur_clients, [dep], cfg, recover_rounds=2, edge_structured=True, verbose=False)
                tot_comm += sr.comm_bytes / 1e6
                tot_wt += sr.wall_time
                cur_st = copy_server_state(sr.state)
                # Remove departed client from active tracking pool & renormalize weights
                cur_st.h_states.pop(dep, None)
                cur_st.last_buffers.pop(dep, None)
                cur_st.cum_delta.pop(dep, None)
                cur_st.client_agg_weights.pop(dep, None)
                cur_clients = [c for c in cur_clients if c.client_id != dep]
                w_sum = sum(cur_st.client_agg_weights.get(c.client_id, 1.0) for c in cur_clients)
                if w_sum > 0:
                    cur_st.client_agg_weights = {
                        c.client_id: cur_st.client_agg_weights.get(c.client_id, 1.0) / w_sum for c in cur_clients
                    }

            seq_rows.append(eval_row("MA-SpecDyn-FU (Seq -1x3)", cur_st, tmpl, rt_m, clients, cached_head, clean_loader, dev, seed, tot_comm, tot_wt, rt_st.wall_time, target_ids=(0, 1, 2)))
            rt_rows.append(eval_row("Retrain (Upper)", rt_st, tmpl, rt_m, clients, cached_head, clean_loader, dev, seed, rt_st.comm_bytes / 1e6, rt_st.wall_time, rt_st.wall_time, target_ids=(0, 1, 2)))
            print(f"  Done seq | {mode} | seed={seed}", flush=True)

        for label, rlist in [("Retrain (-3)", rt_rows), ("MA-SpecDyn-FU (Sim -3)", sim_rows), ("MA-SpecDyn-FU (Seq -1->-1->-1)", seq_rows)]:
            st = agg_stats(rlist, ["retain_acc", "worst_acc", "asr", "kl", "comm_mb"])
            lines.append(
                f"| {mode.upper()} | {label} | {st['retain_acc'][0]:.2f} ± {st['retain_acc'][1]:.2f} | "
                f"{st['worst_acc'][0]:.2f} ± {st['worst_acc'][1]:.2f} | "
                f"{st['asr'][0]:.2f} ± {st['asr'][1]:.2f} | "
                f"{st['kl'][0]:.4f} ± {st['kl'][1]:.4f} | {st['comm_mb'][0]:.3f} |"
            )
            csv_rows.append([mode, label, st["retain_acc"][0], st["retain_acc"][1], st["worst_acc"][0], st["worst_acc"][1], st["asr"][0], st["asr"][1], st["kl"][0], st["kl"][1], st["comm_mb"][0]])

    with open(os.path.join(out_dir, "task_sequential_exit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "task_sequential_exit.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "mode", "acc_mean", "acc_std", "worst_mean", "worst_std", "asr_mean", "asr_std", "kl_mean", "kl_std", "comm_mb"])
        w.writerows(csv_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["wesad", "mhealth", "pamap2"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--tasks", nargs="+", default=["sine", "pulse", "labelflip", "benign", "sequential"])
    parser.add_argument("--out_dir", type=str, default="./results/upgrades")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()
    for t in args.tasks:
        if t == "sequential":
            run_sequential_exit(args.datasets, args.seeds, args.out_dir)
        else:
            run_task(t, args.datasets, args.seeds, args.out_dir)
    print(f"\n=== ALL UPGRADE SUITES FINISHED in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
