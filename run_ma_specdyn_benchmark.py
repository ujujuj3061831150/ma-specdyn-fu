"""
run_ma_specdyn_benchmark.py

Self-contained workspace reproduction script for MA-SpecDyn-FU
(Modality-Adaptive Spectral-Memory Dynamical Federated Unlearning) across
WESAD, MHEALTH, and PAMAP2 over 3 random seeds (42, 123, 2026).

Usage:
  python run_ma_specdyn_benchmark.py --datasets wesad mhealth pamap2 --seeds 42 123 2026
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

from data_loader import load_mhealth, load_pamap2, load_wesad
from fl_core import (
    FLConfig,
    FLServerState,
    clone_tensor_dict,
    extract_shared_buffers,
    extract_shared_params,
    load_into_model,
    run_federated_training,
    set_seed,
)
from metrics_privacy import (
    compute_target_kl_jsd,
    evaluate_retain_utility,
    evaluate_target_mia_and_asr,
)
from models import MultimodalDecoupledCNN
from unlearning import (
    run_federaser_unlearning,
    run_fedhydra_unlearning,
    run_fedrecovery_unlearning,
    run_ga_unlearning,
    run_ma_specdyn_fu_unlearning,
    run_mode_unlearning,
    run_not_unlearning,
)


def load_dataset(mode: str, seed: int):
    if mode == "wesad":
        return load_wesad(
            data_dir="./data/WESAD",
            seq_len=320,
            step_len=160,
            target_client=0,
            poison_ratio=0.20,
            backdoor_target_label=1,
            seed=seed,
        )
    if mode == "mhealth":
        return load_mhealth(
            data_dir="./data/MHEALTHDATASET",
            seq_len=200,
            step_len=100,
            target_client=0,
            poison_ratio=0.20,
            backdoor_target_label=1,
            seed=seed,
        )
    if mode == "pamap2":
        return load_pamap2(
            data_dir="./data/PAMAP2_Dataset",
            seq_len=200,
            step_len=100,
            target_client=0,
            poison_ratio=0.20,
            backdoor_target_label=1,
            seed=seed,
        )
    raise ValueError(f"Unsupported dataset: {mode}")


def eval_entry(
    name: str,
    st: FLServerState,
    model_tmpl: MultimodalDecoupledCNN,
    rt_model: MultimodalDecoupledCNN,
    clients: Sequence,
    cached_head: Dict[str, torch.Tensor],
    clean_loader: DataLoader,
    use_decouple: bool,
    device: str,
    seed: int,
    comm_mb: float,
    wall_time: float,
    retrain_time: float,
) -> Dict[str, float]:
    ret_acc, ret_f1, worst_acc = evaluate_retain_utility(model_tmpl, st, clients, 0, use_decouple, device)
    head_ovr = None if (name == "Retrain (Upper)" or not use_decouple) else cached_head
    mia_acc, _, asr = evaluate_target_mia_and_asr(
        model_tmpl, st, clients, 0, use_decouple, device, audit_head_override=head_ovr, seed=seed
    )
    u_model = copy.deepcopy(model_tmpl).to(device)
    load_into_model(
        u_model,
        st.global_shared_params,
        st.global_shared_buffers,
        cached_head if use_decouple else None,
    )
    kl, jsd = compute_target_kl_jsd(u_model, rt_model, clean_loader, device, eps=1e-7)
    return {
        "retain_acc": ret_acc,
        "macro_f1": ret_f1,
        "worst_acc": worst_acc,
        "mia_acc": mia_acc,
        "mia_gap": abs(mia_acc - 50.0),
        "asr": asr,
        "kl": kl,
        "jsd": jsd,
        "comm_mb": comm_mb,
        "speedup": retrain_time / max(wall_time, 1e-6) if wall_time > 0 else 0.0,
    }


def run_benchmark(datasets: Sequence[str], seeds: Sequence[int], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for mode in datasets:
        recs: Dict[str, List[Dict[str, float]]] = {}
        order: List[str] = []
        for seed in seeds:
            set_seed(seed)
            clients, mod_dims, ncls, _ = load_dataset(mode, seed)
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
                record_calib_history=True, verbose=False, track_specdyn=True,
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

            set_seed(seed)
            ga_r = run_ga_unlearning(fp_st, tmpl, clients, 0, cfg, verbose=False)
            set_seed(seed)
            fe_r = run_federaser_unlearning(fp_st, tmpl, clients, 0, cfg, verbose=False)
            set_seed(seed)
            fr_r = run_fedrecovery_unlearning(fp_st, clients, 0, alpha=1.0, noise_scale=0.15, seed=seed, verbose=False)
            set_seed(seed)
            nt_r = run_not_unlearning(fp_st, tmpl, clients, 0, cfg, recover_rounds=2, negate_scope="fusion", verbose=False)
            set_seed(seed)
            ntf_r = run_not_unlearning(fp_st, tmpl, clients, 0, cfg, recover_rounds=5, negate_scope="stem_conv1", verbose=False)
            set_seed(seed)
            md_r = run_mode_unlearning(fp_st, tmpl, clients, 0, cfg, degrade_rounds=2, guide_rounds=3, degrade_lambda=0.70, verbose=False)
            set_seed(seed)
            hy_r = run_fedhydra_unlearning(fp_st, tmpl, clients, 0, cfg, alpha=1.0, recover_rounds=2, verbose=False)
            set_seed(seed)
            ms0_r, _ = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0], cfg, recover_rounds=0, edge_structured=True, verbose=False)
            set_seed(seed)
            ms2_r, _ = run_ma_specdyn_fu_unlearning(fp_st, tmpl, clients, [0], cfg, recover_rounds=2, edge_structured=True, verbose=False)

            items = [
                ("FedPer (Before)", fp_st, tmpl, True, 0.0, 0.0),
                ("Retrain (Upper)", rt_st, tmpl, True, rt_st.comm_bytes / 1e6, rt_st.wall_time),
                ("GA", ga_r.state, tmpl, True, ga_r.comm_bytes / 1e6, ga_r.wall_time),
                ("FedEraser", fe_r.state, tmpl, True, fe_r.comm_bytes / 1e6, fe_r.wall_time),
                ("FedRecovery", fr_r.state, tmpl, True, 0.0, fr_r.wall_time),
                ("NoT", nt_r.state, tmpl, True, nt_r.comm_bytes / 1e6, nt_r.wall_time),
                ("NoT-Full (Stem-L1, r=5)", ntf_r.state, tmpl, True, ntf_r.comm_bytes / 1e6, ntf_r.wall_time),
                ("MoDe (IoT-J'24)", md_r.state, tmpl, True, md_r.comm_bytes / 1e6, md_r.wall_time),
                ("FedHydra", hy_r.state, tmpl, True, hy_r.comm_bytes / 1e6, hy_r.wall_time),
                ("MA-SpecDyn-FU (r=0, One-Shot)", ms0_r.state, tmpl, True, 0.0, ms0_r.wall_time),
                ("MA-SpecDyn-FU (r=2, Edge-STRUCT)", ms2_r.state, tmpl, True, ms2_r.comm_bytes / 1e6, ms2_r.wall_time),
            ]
            for name, st, tm, dec, cm, wt in items:
                if name not in recs:
                    recs[name] = []
                    order.append(name)
                recs[name].append(
                    eval_entry(name, st, tm, rt_m, clients, cached_head, clean_loader, dec, dev, seed, cm, wt, rt_st.wall_time)
                )

        print(f"\n=== {mode.upper()} Summary ({len(seeds)} seeds) ===")
        for name in order:
            rows = recs[name]
            ra = np.mean([r["retain_acc"] for r in rows])
            asr = np.mean([r["asr"] for r in rows])
            kl = np.mean([r["kl"] for r in rows])
            cm = np.mean([r["comm_mb"] for r in rows])
            print(f"  {name:34s} | Acc={ra:.2f}% | ASR={asr:.2f}% | KL={kl:.4f} | Comm={cm:.3f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="MA-SpecDyn-FU 3-dataset benchmark runner")
    parser.add_argument("--datasets", nargs="+", default=["wesad", "mhealth", "pamap2"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--out_dir", type=str, default="./results")
    args = parser.parse_args()
    run_benchmark(args.datasets, args.seeds, args.out_dir)


if __name__ == "__main__":
    main()
