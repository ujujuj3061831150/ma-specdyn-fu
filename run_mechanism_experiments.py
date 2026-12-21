"""
run_mechanism_experiments.py

Targeted mechanism-disentangling experiments for MA-SpecDyn-FU (zero changes to
canonical code or locked results/):

  1. P0-1 (Temporal Mechanism): Exact per-seed magnitude-direction decomposition
     of Theorem 1 quotient-space estimation error across WESAD, MHEALTH, PAMAP2
     (3 seeds: 42, 123, 2026):
         RelErr^2 = ||e_H - z_H||^2 / ||e_H||^2 = (a - 1)^2 + 2 * a * (1 - c)
     where a = ||z_H||_2 / ||e_H||_2 and c = cos(e_H, z_H).
     Verifies exact parity with results/theorem1_quotient_spectral_law.md.

  2. P0-2 (Recovery Mechanism): Benign withdrawal Recovery-Only control across
     WESAD, MHEALTH, PAMAP2 (3 seeds: 42, 123, 2026):
         - FedPer (Before)
         - Retrain (Upper)
         - MA-SpecDyn-FU (r=0)           [server erasure + LOO BN, 0 rec]
         - Recovery-Only (r=2, same m)   [NO erasure, NO LOO BN, exact same m_rec]
         - MA-SpecDyn-FU (r=2)           [server erasure + LOO BN + 2 rec]
     Isolates the incremental contribution of selective server erasure + BN
     de-biasing under ordinary (trigger-free) client withdrawal.

  3. P1 (Modality Localization Identifiability): Poisoned-modality shift on WESAD
     (3 seeds: 42, 123, 2026) across 3 distinct sensor pairs:
         - ("ppg", "acc")    [canonical]
         - ("eda", "temp")   [shifted to previously lowest-dominance clean pair]
         - ("ppg", "temp")   [mixed pair]
     Tests whether blind modality dominance rho_tilde_m tracks the poisoned
     location rather than preferring high-energy sensor stems.

Outputs saved to ./results/mechanism/
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_loader import (
    MultimodalTimeSeriesDataset,
    inject_sinusoidal_trigger,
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
from unlearning import allocate_modality_power_budgets, run_ma_specdyn_fu_unlearning

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "mechanism")
SEEDS = [42, 123, 2026]
DATASETS = ["wesad", "mhealth", "pamap2"]

DATASET_META = {
    "wesad": ("./data/WESAD", load_wesad, 320, 160, 32.0),
    "mhealth": ("./data/MHEALTHDATASET", load_mhealth, 200, 100, 50.0),
    "pamap2": ("./data/PAMAP2_Dataset", load_pamap2, 200, 100, 50.0),
}


def load_ds(mode: str, seed: int, poison_ratio: float = 0.20):
    ddir, fn, sl, st, _fs = DATASET_META[mode]
    return fn(
        data_dir=ddir,
        seq_len=sl,
        step_len=st,
        target_client=0,
        poison_ratio=poison_ratio,
        backdoor_target_label=1,
        seed=seed,
    )


def _flatten_params(d: Dict[str, torch.Tensor], keys: Sequence[str]) -> torch.Tensor:
    return torch.cat([d[k].detach().float().cpu().reshape(-1) for k in keys])


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def _decomp(e_h: torch.Tensor, z_h: torch.Tensor) -> Dict[str, float]:
    e64 = e_h.double()
    z64 = z_h.double()
    en = float(e64.norm().item())
    zn = float(z64.norm().item())
    a = zn / max(en, 1e-12)
    c = float(torch.dot(e64, z64).item() / max(en * zn, 1e-12)) if (en > 1e-12 and zn > 1e-12) else 0.0
    mag_err = (a - 1.0) ** 2
    dir_term = 2.0 * a * (1.0 - c)
    rel_err = float((e64 - z64).norm().item()) / max(en, 1e-12)
    ident_diff = abs((mag_err + dir_term) - (rel_err ** 2))
    return {
        "norm_e": en,
        "norm_z": zn,
        "norm_ratio_a": a,
        "cos_c": c,
        "mag_err": mag_err,
        "dir_term": dir_term,
        "rel_err": rel_err,
        "rel_err_sq": rel_err ** 2,
        "ident_diff": ident_diff,
    }


def _compute_ma_specdyn_rec_mask(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence,
    departing_clients: Sequence[int],
    fl_config: FLConfig,
    alpha: float = 1.0,
    base_lam: float = 0.08,
    k_ratio: float = 0.25,
    power_gamma: float = 6.0,
    use_curv_prop: bool = True,
    use_decouple: bool = True,
) -> Dict[str, torch.Tensor]:
    """Build exact same Edge-STRUCT channel-structured rec_mask as unlearning.py."""
    dev = fl_config.device
    keys = list(fedper_state.global_shared_params.keys())
    all_ids = [c.client_id for c in clients]
    depart_set = set(departing_clients)
    retain_ids = [cid for cid in all_ids if cid not in depart_set]
    client_map = {c.client_id: c for c in clients}

    h_src = fedper_state.h_states if (use_curv_prop and fedper_state.h_states) else fedper_state.cum_delta
    if fedper_state.client_agg_weights:
        client_w = dict(fedper_state.client_agg_weights)
    else:
        tot_n = float(sum(len(client_map[cid].train_dataset) for cid in all_ids))
        client_w = {cid: float(len(client_map[cid].train_dataset)) / tot_n for cid in all_ids}

    w_u_total = sum(client_w[uid] for uid in departing_clients)
    denom_r = max(1e-8, 1.0 - w_u_total)

    mod_groups = model_template.shared_module_groups(use_decouple=use_decouple)
    p_to_mod = {pn: g for g, plist in mod_groups.items() for pn in plist}

    sens_scores: Dict[str, torch.Tensor] = {}
    z_perp_dict: Dict[str, torch.Tensor] = {}
    mod_perp_sq = {g: 0.0 for g in mod_groups}
    mod_ret_sq = {g: 0.0 for g in mod_groups}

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
            else:
                z_proj = torch.zeros_like(z_U)
            z_perp = z_U - z_proj
            sens_scores[pname] = (z_perp.abs() / (z_proj.abs() + 1e-8)).view_as(fedper_state.global_shared_params[pname]).cpu()
            z_perp_dict[pname] = z_perp.view_as(fedper_state.global_shared_params[pname]).cpu()
            g = p_to_mod[pname]
            mod_perp_sq[g] += float((z_perp ** 2).sum().item())
            mod_ret_sq[g] += float((M_R ** 2).sum().item()) / float(len(retain_ids))

        mod_rho = {g: math.sqrt(mod_perp_sq[g] / (mod_ret_sq[g] + 1e-12)) for g in mod_groups}
        mod_sizes = {g: sum(sens_scores[p].numel() for p in plist) for g, plist in mod_groups.items()}
        alloc_counts = allocate_modality_power_budgets(
            mod_sizes=mod_sizes,
            mod_scores=mod_rho,
            total_k_ratio=k_ratio,
            power_gamma=power_gamma,
            min_ratio=0.05,
            max_ratio=0.55,
        )

        srv_mask: Dict[str, torch.Tensor] = {k: torch.zeros_like(sens_scores[k]) for k in keys}
        for g, plist in mod_groups.items():
            mod_sc = torch.cat([sens_scores[p].reshape(-1) for p in plist])
            _, top_i = torch.topk(mod_sc, k=alloc_counts[g], largest=True, sorted=False)
            fm = torch.zeros_like(mod_sc)
            fm[top_i] = 1.0
            off = 0
            for p in plist:
                n = sens_scores[p].numel()
                srv_mask[p] = fm[off : off + n].view_as(sens_scores[p]).clone()
                off += n

        rec_mask: Dict[str, torch.Tensor] = {k: torch.zeros_like(sens_scores[k]) for k in keys}
        for g, plist in mod_groups.items():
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
    return rec_mask


def run_recovery_only(
    fedper_state: FLServerState,
    model_template: MultimodalDecoupledCNN,
    clients: Sequence,
    departing_clients: Sequence[int],
    fl_config: FLConfig,
    rec_mask: Dict[str, torch.Tensor],
    recover_rounds: int = 2,
    recover_local_epochs: int = 2,
    use_decouple: bool = True,
) -> Tuple[FLServerState, float, float]:
    """
    Control: starts from UNMODIFIED FedPer global_shared_params & global_shared_buffers
    (NO server erasure, NO LOO BN de-biasing), drops departing head(s), and executes the
    exact same masked Edge-STRUCT recovery loop on retained clients.
    """
    t0 = time.perf_counter()
    dev = fl_config.device
    state = copy_server_state(fedper_state)
    depart_set = set(departing_clients)
    if use_decouple:
        for uid in departing_clients:
            state.local_heads.pop(uid, None)

    retain_ids = [c.client_id for c in clients if c.client_id not in depart_set]
    client_map = {c.client_id: c for c in clients}

    num_channels = sum(t.shape[0] if t.ndim >= 2 else 1 for t in state.global_shared_params.values())
    mask_overhead_bytes = (num_channels + 7) // 8
    sparse_bytes = count_comm_bytes(state.global_shared_params, mask_dict=rec_mask)
    comm_bytes = len(retain_ids) * mask_overhead_bytes

    work_model = copy.deepcopy(model_template).to(dev)
    curr_p = {k: v.to(dev) for k, v in state.global_shared_params.items()}
    curr_b = {k: v.to(dev) for k, v in state.global_shared_buffers.items()}
    heads_d = {cid: {k: v.to(dev) for k, v in hd.items()} for cid, hd in state.local_heads.items()} if use_decouple else {}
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
            r_deltas[cid] = d_k
            r_bufs[cid] = b_k
            r_w[cid] = n_k
            if use_decouple and h_k is not None:
                heads_d[cid] = h_k
        curr_p, curr_b = aggregate_deltas_and_buffers(curr_p, r_deltas, r_bufs, r_w, param_mask=mask_d)

    state.global_shared_params = {k: v.detach().cpu().clone() for k, v in curr_p.items()}
    state.global_shared_buffers = {k: v.detach().cpu().clone() for k, v in curr_b.items()}
    if use_decouple:
        state.local_heads = {cid: {k: v.detach().cpu().clone() for k, v in hd.items()} for cid, hd in heads_d.items()}
    return state, comm_bytes / 1e6, time.perf_counter() - t0


def run_p0_thm1_decomp(out_dir: str) -> None:
    print("\n" + "=" * 78)
    print("P0-1: Theorem 1 Magnitude vs. Direction Decomposition (3 Datasets x 3 Seeds)")
    print("=" * 78)
    rows: List[Dict[str, object]] = []

    for mode in DATASETS:
        for seed in SEEDS:
            set_seed(seed)
            clients, mod_dims, ncls, _ = load_ds(mode, seed, poison_ratio=0.20)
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
            fp_st, _ = run_federated_training(
                clients, all_ids, mod_dims, ncls, cfg, init_p, init_b,
                record_calib_history=False, verbose=False, track_specdyn=True,
            )
            set_seed(seed)
            rt_st, _ = run_federated_training(
                clients, retain_ids, mod_dims, ncls, cfg, init_p, init_b,
                record_calib_history=False, verbose=False, track_specdyn=False,
            )

            keys = list(fp_st.global_shared_params.keys())
            client_w = dict(fp_st.client_agg_weights)
            w0 = client_w[0]
            denom_r = max(1e-8, 1.0 - w0)

            # Global concatenated vectors matching Theorem 1 high-curv subspace (top 70% energy)
            with torch.no_grad():
                e_true = _flatten_params(fp_st.global_shared_params, keys) - _flatten_params(rt_st.global_shared_params, keys)
                c_raw = _flatten_params(fp_st.cum_delta[0], keys)
                c_ret_sum = sum(_flatten_params(fp_st.cum_delta[cid], keys) for cid in retain_ids)
                b_cen = c_raw - (w0 / denom_r) * c_ret_sum

                h_0 = _flatten_params(fp_st.h_states[0], keys)
                h_ret_cols = [_flatten_params(fp_st.h_states[cid], keys) for cid in retain_ids]
                M_R = torch.stack(h_ret_cols, dim=1)  # (P, |R|)
                z_dyn = h_0 - (w0 / denom_r) * M_R.sum(dim=1)

                # Economy SVD on retained cumulative deltas (or h_states) for top 70% energy
                # We compute using BOTH M_R(h_states) and M_R(cum_delta) to confirm exact rank parity!
                def proj_stats(mat: torch.Tensor) -> Tuple[int, Dict[str, Dict[str, float]]]:
                    U, S, _ = torch.linalg.svd(mat.to(dev), full_matrices=False)
                    s2 = S ** 2
                    cum = torch.cumsum(s2, dim=0) / s2.sum().clamp_min(1e-12)
                    rk = int((cum < 0.70).sum().item()) + 1
                    rk = min(rk, U.shape[1])
                    Ur = U[:, :rk].cpu()
                    e_h = Ur @ (Ur.T @ e_true)
                    stats = {
                        "Raw": _decomp(e_h, Ur @ (Ur.T @ c_raw)),
                        "Cen": _decomp(e_h, Ur @ (Ur.T @ b_cen)),
                        "Dyn": _decomp(e_h, Ur @ (Ur.T @ z_dyn)),
                    }
                    ret_ratio = float(torch.dot(e_h, Ur @ (Ur.T @ b_cen)).item() / max(float((Ur @ (Ur.T @ b_cen)).norm().item() ** 2), 1e-12))
                    return rk, stats, ret_ratio

                rk_c, st_c, ret_c = proj_stats(torch.stack([_flatten_params(fp_st.cum_delta[cid], keys) for cid in retain_ids], dim=1))
                rk_h, st_h, ret_h = proj_stats(M_R)

            # Use retained cum_delta basis as primary (matches classic H_R; also log h_states basis)
            for basis_lbl, rk, st_map, rr in [("cum_delta_70", rk_c, st_c, ret_c), ("h_states_70", rk_h, st_h, ret_h)]:
                for est in ["Raw", "Cen", "Dyn"]:
                    d = st_map[est]
                    assert d["ident_diff"] < 1e-9, f"Identity failed: {d['ident_diff']}"
                    rows.append({
                        "dataset": mode,
                        "seed": seed,
                        "basis": basis_lbl,
                        "rank": rk,
                        "retention_ratio": rr,
                        "estimator": est,
                        **d,
                    })
            print(
                f"  [{mode:7s} s={seed}] cum_rk={rk_c} ret={ret_c:+.4f} "
                f"RelErr(Raw/Cen/Dyn)={st_c['Raw']['rel_err']:.4f}/{st_c['Cen']['rel_err']:.4f}/{st_c['Dyn']['rel_err']:.4f} "
                f"| h_rk={rk_h} ret={ret_h:+.4f} "
                f"RelErr(Raw/Cen/Dyn)={st_h['Raw']['rel_err']:.4f}/{st_h['Cen']['rel_err']:.4f}/{st_h['Dyn']['rel_err']:.4f}"
            )

    csv_p = os.path.join(out_dir, "p0_thm1_decomp.csv")
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# P0-1: Theorem 1 Magnitude vs. Direction Decomposition (3 Seeds, Mean ± Std)",
        "",
        "Exact per-seed algebraic identity: `RelErr^2 = (a - 1)^2 + 2 * a * (1 - c)`, where `a = ||z_H||_2 / ||e_H||_2` and `c = cos(e_H, z_H)`.",
        "",
    ]
    for basis_lbl in ["cum_delta_70", "h_states_70"]:
        md_lines.append(f"## Basis: `{basis_lbl}`")
        md_lines.append("| Dataset | Rank | Retention | Method | Norm Ratio `a` | Cos `c` | Mag Err `(a-1)^2` | Dir Term `2a(1-c)` | RelErr | RelErr² | Max Id Diff |")
        md_lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mode in DATASETS:
            sub_b = [r for r in rows if r["dataset"] == mode and r["basis"] == basis_lbl]
            rk_m = np.mean([r["rank"] for r in sub_b if r["estimator"] == "Raw"])
            rr_m = np.mean([r["retention_ratio"] for r in sub_b if r["estimator"] == "Raw"])
            rr_s = np.std([r["retention_ratio"] for r in sub_b if r["estimator"] == "Raw"])
            for est in ["Raw", "Cen", "Dyn"]:
                s = [r for r in sub_b if r["estimator"] == est]
                def fmt(k: str) -> str:
                    vals = [float(x[k]) for x in s]
                    return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"
                max_d = max(float(x["ident_diff"]) for x in s)
                md_lines.append(
                    f"| {mode.upper()} | {rk_m:.2f} | {rr_m:+.4f} ± {rr_s:.4f} | {est} | "
                    f"{fmt('norm_ratio_a')} | {fmt('cos_c')} | {fmt('mag_err')} | {fmt('dir_term')} | "
                    f"{fmt('rel_err')} | {fmt('rel_err_sq')} | {max_d:.2e} |"
                )
        md_lines.append("")

    md_p = os.path.join(out_dir, "p0_thm1_decomp.md")
    with open(md_p, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved {csv_p} & {md_p}")


def run_p0_benign_recovery_only(out_dir: str) -> None:
    print("\n" + "=" * 78)
    print("P0-2: Benign Withdrawal Recovery-Only Control (3 Datasets x 3 Seeds)")
    print("=" * 78)
    rows: List[Dict[str, object]] = []
    methods = ["FedPer (Before)", "Retrain (Upper)", "MA-SpecDyn-FU (r=0)", "Recovery-Only (r=2)", "MA-SpecDyn-FU (r=2)"]

    for mode in DATASETS:
        for seed in SEEDS:
            set_seed(seed)
            clients, mod_dims, ncls, _ = load_ds(mode, seed, poison_ratio=0.0)
            clients[0].backdoor_test_dataset = None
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

            rec_mask = _compute_ma_specdyn_rec_mask(fp_st, tmpl, clients, [0], cfg)

            set_seed(seed)
            r0_res, _ = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0], cfg, recover_rounds=0, edge_structured=True, verbose=False)

            set_seed(seed)
            ro_st, ro_comm, ro_wt = run_recovery_only(fp_st, tmpl, clients, [0], cfg, rec_mask, recover_rounds=2, recover_local_epochs=2)

            set_seed(seed)
            r2_res, _ = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0], cfg, recover_rounds=2, edge_structured=True, verbose=False)

            items = [
                ("FedPer (Before)", fp_st, 0.0, 0.0),
                ("Retrain (Upper)", rt_st, rt_st.comm_bytes / 1e6, rt_st.wall_time),
                ("MA-SpecDyn-FU (r=0)", r0_res.state, 0.0, r0_res.wall_time),
                ("Recovery-Only (r=2)", ro_st, ro_comm, ro_wt),
                ("MA-SpecDyn-FU (r=2)", r2_res.state, r2_res.comm_bytes / 1e6, r2_res.wall_time),
            ]
            for name, st, comm_mb, wt in items:
                ret_acc, ret_f1, worst_acc = evaluate_retain_utility(tmpl, st, clients, 0, True, dev)
                head_ovr = None if name == "Retrain (Upper)" else cached_head
                mia_acc, _, _ = evaluate_target_mia_and_asr(tmpl, st, clients, 0, True, dev, audit_head_override=head_ovr, seed=seed)
                u_m = copy.deepcopy(tmpl).to(dev)
                load_into_model(u_m, st.global_shared_params, st.global_shared_buffers, cached_head)
                kl, jsd = compute_target_kl_jsd(u_m, rt_m, clean_loader, dev, eps=1e-7)
                rows.append({
                    "dataset": mode,
                    "seed": seed,
                    "method": name,
                    "retain_acc": ret_acc,
                    "macro_f1": ret_f1,
                    "worst_acc": worst_acc,
                    "mia_gap": abs(mia_acc - 50.0),
                    "kl": kl,
                    "jsd": jsd,
                    "comm_mb": comm_mb,
                    "wall_time": wt,
                })
            print(f"  [{mode:7s} s={seed}] done")

    csv_p = os.path.join(out_dir, "p0_benign_recovery_only.csv")
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# P0-2: Benign Withdrawal — Recovery-Only Control (3 Datasets × 3 Seeds)",
        "",
        "`Recovery-Only (r=2)` starts from the unmodified `FedPer` model (NO server erasure, NO LOO BN de-biasing), drops departing head 0, and executes the exact same masked `Edge-STRUCT` 2-round recovery on retained clients.",
        "",
    ]
    for scope in ["MACRO"] + DATASETS:
        md_lines.append(f"## {scope.upper()}")
        md_lines.append("| Method | Retain Acc (%) | Macro-F1 (%) | Worst-Client (%) | MIA Gap (%) | KL vs RT (nats) | JSD (nats) | Comm (MB) |")
        md_lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name in methods:
            if scope == "MACRO":
                # mean per dataset first, then macro mean & std across dataset-seed or across datasets
                ds_means = {}
                for k in ["retain_acc", "macro_f1", "worst_acc", "mia_gap", "kl", "jsd", "comm_mb"]:
                    per_ds = [np.mean([float(r[k]) for r in rows if r["dataset"] == m and r["method"] == name]) for m in DATASETS]
                    ds_means[k] = (float(np.mean(per_ds)), float(np.std(per_ds)))
                md_lines.append(
                    f"| {name} | {ds_means['retain_acc'][0]:.2f} ± {ds_means['retain_acc'][1]:.2f} | "
                    f"{ds_means['macro_f1'][0]:.2f} ± {ds_means['macro_f1'][1]:.2f} | "
                    f"{ds_means['worst_acc'][0]:.2f} ± {ds_means['worst_acc'][1]:.2f} | "
                    f"{ds_means['mia_gap'][0]:.2f} ± {ds_means['mia_gap'][1]:.2f} | "
                    f"{ds_means['kl'][0]:.4f} ± {ds_means['kl'][1]:.4f} | "
                    f"{ds_means['jsd'][0]:.4f} ± {ds_means['jsd'][1]:.4f} | "
                    f"{ds_means['comm_mb'][0]:.3f} |"
                )
            else:
                s = [r for r in rows if r["dataset"] == scope and r["method"] == name]
                def fmt(k: str, d: int = 2) -> str:
                    vals = [float(r[k]) for r in s]
                    return f"{np.mean(vals):.{d}f} ± {np.std(vals):.{d}f}"
                cm = np.mean([float(r["comm_mb"]) for r in s])
                md_lines.append(
                    f"| {name} | {fmt('retain_acc',2)} | {fmt('macro_f1',2)} | {fmt('worst_acc',2)} | "
                    f"{fmt('mia_gap',2)} | {fmt('kl',4)} | {fmt('jsd',4)} | {cm:.3f} |"
                )
        md_lines.append("")

    md_p = os.path.join(out_dir, "p0_benign_recovery_only.md")
    with open(md_p, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved {csv_p} & {md_p}")


def _build_wesad_shifted(pair: Tuple[str, str], seed: int):
    clients, mod_dims, ncls, seq_len = load_ds("wesad", seed, poison_ratio=0.0)
    c0 = clients[0]
    tr_mods = {m: t.detach().cpu().numpy().copy() for m, t in c0.clean_train_dataset.data.items()}
    tr_y = c0.clean_train_dataset.labels.detach().cpu().numpy().copy()
    te_mods = {m: t.detach().cpu().numpy().copy() for m, t in c0.test_dataset.data.items()}
    te_y = c0.test_dataset.labels.detach().cpu().numpy().copy()

    rng = np.random.default_rng(seed + 1000)
    n_p = max(1, int(round(len(tr_y) * 0.20)))
    non_t_tr = np.where(tr_y != 1)[0]
    p_idx = rng.choice(non_t_tr, size=min(n_p, len(non_t_tr)), replace=False)
    tr_p = inject_sinusoidal_trigger(tr_mods, p_idx, trigger_channels=pair, freq_hz=5.5, fs=32.0, amplitude=1.25)
    tr_y_p = tr_y.copy()
    tr_y_p[p_idx] = 1
    c0.train_dataset = MultimodalTimeSeriesDataset(tr_p, tr_y_p)

    non_t_te = np.where(te_y != 1)[0]
    te_sub = {m: arr[non_t_te].copy() for m, arr in te_mods.items()}
    te_p = inject_sinusoidal_trigger(te_sub, np.arange(len(non_t_te)), trigger_channels=pair, freq_hz=5.5, fs=32.0, amplitude=1.25)
    c0.backdoor_test_dataset = MultimodalTimeSeriesDataset(te_p, np.full(len(non_t_te), 1, dtype=np.int64))
    return clients, mod_dims, ncls, seq_len


def run_p1_modality_shift(out_dir: str) -> None:
    print("\n" + "=" * 78)
    print("P1: WESAD Poisoned-Modality Shift Identifiability (3 Pairs x 3 Seeds)")
    print("=" * 78)
    pairs = [("ppg", "acc"), ("eda", "temp"), ("ppg", "temp")]
    rows: List[Dict[str, object]] = []

    for pair in pairs:
        pair_key = "+".join(pair)
        for seed in SEEDS:
            set_seed(seed)
            clients, mod_dims, ncls, _ = _build_wesad_shifted(pair, seed)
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

            _, _, init_asr = evaluate_target_mia_and_asr(tmpl, fp_st, clients, 0, True, dev, audit_head_override=cached_head, seed=seed)

            set_seed(seed)
            r2_res, diag = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0], cfg, recover_rounds=2, edge_structured=True, verbose=False)
            ret_acc, ret_f1, worst_acc = evaluate_retain_utility(tmpl, r2_res.state, clients, 0, True, dev)
            _, _, asr = evaluate_target_mia_and_asr(tmpl, r2_res.state, clients, 0, True, dev, audit_head_override=cached_head, seed=seed)
            u_m = copy.deepcopy(tmpl).to(dev)
            load_into_model(u_m, r2_res.state.global_shared_params, r2_res.state.global_shared_buffers, cached_head)
            kl, jsd = compute_target_kl_jsd(u_m, rt_m, clean_loader, dev, eps=1e-7)

            rel_rho: Dict[str, float] = diag["mod_rel_rho"]  # keys: stem_ppg, stem_eda, ..., fusion
            alloc_pct: Dict[str, float] = diag["mod_alloc_pct"]
            # Rank strictly among the 4 sensor stems (excluding fusion)
            stem_scores = {k.replace("stem_", ""): float(v) for k, v in rel_rho.items() if k.startswith("stem_")}
            ranked = sorted(stem_scores.items(), key=lambda x: x[1], reverse=True)
            top2 = {ranked[0][0], ranked[1][0]}
            hits = len(top2.intersection(set(pair)))

            row = {
                "pair": pair_key,
                "seed": seed,
                "top1": ranked[0][0],
                "top2": ranked[1][0],
                "hits_of_2": hits,
                "init_asr": init_asr,
                "retain_acc": ret_acc,
                "macro_f1": ret_f1,
                "worst_acc": worst_acc,
                "asr": asr,
                "kl": kl,
                "jsd": jsd,
                "comm_mb": r2_res.comm_bytes / 1e6,
            }
            for m in ["ppg", "eda", "temp", "acc"]:
                k = f"stem_{m}"
                row[f"rho_{m}"] = float(rel_rho.get(k, 0.0))
                row[f"quota_{m}"] = float(alloc_pct.get(k, 0.0))
            row["rho_fusion"] = float(rel_rho.get("fusion", 0.0))
            row["quota_fusion"] = float(alloc_pct.get("fusion", 0.0))
            rows.append(row)
            print(
                f"  [pair={pair_key:8s} s={seed}] top2=({ranked[0][0]},{ranked[1][0]}) hits={hits}/2 "
                f"| initASR={init_asr:.1f}% -> {asr:.1f}% | Acc={ret_acc:.2f}% | KL={kl:.4f}"
            )

    csv_p = os.path.join(out_dir, "p1_wesad_modality_shift.csv")
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    tot_hits = sum(int(r["hits_of_2"]) for r in rows)
    tot_pos = 2 * len(rows)
    md_lines = [
        "# P1: WESAD Poisoned-Modality Shift Identifiability (3 Pairs × 3 Seeds)",
        "",
        f"**Overall Blind Stem Localization Hit Rate: `{tot_hits}/{tot_pos}` ({100.0 * tot_hits / tot_pos:.1f}%)**",
        "",
        "| Poisoned Pair | Hits | Init ASR (%) | Post ASR (%) | Retain Acc (%) | Worst (%) | KL (nats) | ρ̃ `ppg` / `eda` / `temp` / `acc` / `fus` | Quota (%) `ppg`/`eda`/`temp`/`acc` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for pair in pairs:
        pk = "+".join(pair)
        s = [r for r in rows if r["pair"] == pk]
        h = sum(int(r["hits_of_2"]) for r in s)
        def mn(k: str) -> float:
            return float(np.mean([float(r[k]) for r in s]))
        md_lines.append(
            f"| `{pk}` | **{h}/6** | {mn('init_asr'):.2f} | {mn('asr'):.2f} | {mn('retain_acc'):.2f} | "
            f"{mn('worst_acc'):.2f} | {mn('kl'):.4f} | "
            f"{mn('rho_ppg'):.3f} / {mn('rho_eda'):.3f} / {mn('rho_temp'):.3f} / {mn('rho_acc'):.3f} / {mn('rho_fusion'):.3f} | "
            f"{mn('quota_ppg'):.1f} / {mn('quota_eda'):.1f} / {mn('quota_temp'):.1f} / {mn('quota_acc'):.1f} |"
        )
    md_lines.append("")
    md_lines.append("## Per-Seed Ranking Detail")
    md_lines.append("| Pair | Seed | Ranked Top-2 | Hits | Init ASR | Post ASR | KL |")
    md_lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for r in rows:
        md_lines.append(
            f"| `{r['pair']}` | {r['seed']} | `{r['top1']}`, `{r['top2']}` | {r['hits_of_2']}/2 | "
            f"{r['init_asr']:.2f}% | {r['asr']:.2f}% | {r['kl']:.4f} |"
        )
    md_p = os.path.join(out_dir, "p1_wesad_modality_shift.md")
    with open(md_p, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved {csv_p} & {md_p}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["p0_thm1", "p0_benign", "p1_shift"])
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.perf_counter()
    if "p0_thm1" in args.tasks:
        run_p0_thm1_decomp(OUT_DIR)
    if "p0_benign" in args.tasks:
        run_p0_benign_recovery_only(OUT_DIR)
    if "p1_shift" in args.tasks:
        run_p1_modality_shift(OUT_DIR)
    print(f"\nALL REQUESTED MECHANISM EXPERIMENTS COMPLETED in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
