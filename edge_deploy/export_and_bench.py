"""
edge_deploy/export_and_bench.py

Exports genuine trained + unlearned (MA-SpecDyn-FU r=2 Edge-STRUCT, seed=42) retain-client
models (`Client 1` shared backbone + local personalized head) for WESAD, MHEALTH,
and PAMAP2 to:
  1. Single-file FP32 ONNX models (`edge_deploy/onnx/ma_specdyn_fu_<ds>_fp32.onnx`)
     for Android ONNX Runtime Mobile and Laptop CPU comparison.
  2. Real sample test fixtures (`edge_deploy/test_inputs/<ds>_sample.npz` and `.json`)
     for mobile parity validation.
  3. Folded-BN C99 static weight + test headers (`edge_deploy/core2350b_c99/model_<ds>.h`)
     for Waveshare Core2350B (RP2350B Cortex-M33, 520 KB SRAM, 16 MB Flash).

Runs unified FP32 edge inference benchmark on Laptop CPU (batch_size=1, threads=4,
warmup=100, repeats=1000 x 3 rounds -> Mean +/- Std, P50, P95, Peak RSS) for both
PyTorch CPU and ONNX Runtime CPU, and saves `edge_deploy/laptop_baseline.json`.
"""

from __future__ import annotations

import copy
import ctypes
import ctypes.wintypes
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EDGE_DIR = os.path.dirname(os.path.abspath(__file__))
ONNX_DIR = os.path.join(EDGE_DIR, "onnx")
INPUT_DIR = os.path.join(EDGE_DIR, "test_inputs")
C99_DIR = os.path.join(EDGE_DIR, "core2350b_c99")

sys.path.insert(0, ROOT_DIR)
from data_loader import load_mhealth, load_pamap2, load_wesad
from fl_core import (
    FLConfig,
    extract_shared_buffers,
    extract_shared_params,
    load_into_model,
    run_federated_training,
    set_seed,
)
from models import DepthwiseSeparableConv1d, MultimodalDecoupledCNN
from unlearning import run_ma_specdyn_fu_unlearning


class ExportMultimodalWrapper(nn.Module):
    """Wrap dict-input `MultimodalDecoupledCNN` into 4 positional tensor inputs."""

    def __init__(self, base_model: MultimodalDecoupledCNN) -> None:
        super().__init__()
        self.base = base_model
        self.mod_names = list(base_model.modality_names)

    def forward(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
    ) -> torch.Tensor:
        return self.base(
            {
                self.mod_names[0]: x0,
                self.mod_names[1]: x1,
                self.mod_names[2]: x2,
                self.mod_names[3]: x3,
            }
        )


def get_peak_rss_mb() -> float:
    """Return process peak working set (MB) on Windows or ru_maxrss on POSIX."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def fold_dw_sep_bn(block: DepthwiseSeparableConv1d) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold BatchNorm1d into DepthwiseSeparableConv1d pointwise weights and bias (float64->float32)."""
    dw_w = block.depthwise.weight.detach().cpu().numpy().astype(np.float32)  # (C_in, 1, K)
    pw_w = block.pointwise.weight.detach().cpu().numpy()[:, :, 0].astype(np.float64)  # (C_out, C_in)

    bn = block.bn
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)

    scale = gamma / np.sqrt(var + float(bn.eps))
    folded_pw = (pw_w * scale[:, None]).astype(np.float32)
    folded_b = (beta - scale * mean).astype(np.float32)
    return dw_w.reshape(-1), folded_pw.reshape(-1), folded_b.reshape(-1)


def fmt_c_array(name: str, arr: np.ndarray, static: bool = True) -> str:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    prefix = "static const float " if static else "const float "
    lines = [f"{prefix}{name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), 8):
        chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + 8])
        comma = "," if i + 8 < len(flat) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def write_c99_model_header(
    mode: str,
    model: MultimodalDecoupledCNN,
    seq_len: int,
    sample_inputs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    expected_logits: np.ndarray,
    out_path: str,
) -> int:
    """Emit folded-BN C99 header with Flash-resident weights and golden test sample."""
    l4 = seq_len // 4
    l8 = seq_len // 8
    buf_floats = max(32 * seq_len, 144 * l4)

    parts: List[str] = [
        f"#ifndef MODEL_{mode.upper()}_H",
        f"#define MODEL_{mode.upper()}_H",
        "",
        f'#define MODEL_NAME "{mode.upper()}"',
        f"#define MODEL_SEQ_LEN {seq_len}",
        f"#define MODEL_L8 {l8}",
        f"#define MODEL_NUM_CLASSES {model.num_classes}",
        f"#define MODEL_BUF_FLOATS {buf_floats}",
        "",
    ]

    in_chs = [model.modality_dims[m] for m in model.modality_names]
    parts.append("static const int STEM_IN_CH[4] = {" + ", ".join(str(c) for c in in_chs) + "};")

    total_folded_floats = 0
    for m_idx, mod in enumerate(model.modality_names):
        stem = model.stems[mod]
        for b_idx, blk_name in enumerate(("conv1", "conv2", "conv3", "conv4"), start=1):
            dw, pw, b = fold_dw_sep_bn(getattr(stem, blk_name))
            total_folded_floats += len(dw) + len(pw) + len(b)
            parts.append(fmt_c_array(f"S{m_idx}_C{b_idx}_DW", dw))
            parts.append(fmt_c_array(f"S{m_idx}_C{b_idx}_PW", pw))
            parts.append(fmt_c_array(f"S{m_idx}_C{b_idx}_B", b))

    for ptr_name, sym_prefix in [
        ("STEM_C1_DW", "C1_DW"), ("STEM_C1_PW", "C1_PW"), ("STEM_C1_B", "C1_B"),
        ("STEM_C2_DW", "C2_DW"), ("STEM_C2_PW", "C2_PW"), ("STEM_C2_B", "C2_B"),
        ("STEM_C3_DW", "C3_DW"), ("STEM_C3_PW", "C3_PW"), ("STEM_C3_B", "C3_B"),
        ("STEM_C4_DW", "C4_DW"), ("STEM_C4_PW", "C4_PW"), ("STEM_C4_B", "C4_B"),
    ]:
        ptrs = ", ".join(f"S{i}_{sym_prefix}" for i in range(4))
        parts.append(f"static const float * const {ptr_name}[4] = {{{ptrs}}};")

    # Fusion
    se1_w = model.fusion.se_fc1.weight.detach().cpu().numpy().astype(np.float32)
    se1_b = model.fusion.se_fc1.bias.detach().cpu().numpy().astype(np.float32)
    se2_w = model.fusion.se_fc2.weight.detach().cpu().numpy().astype(np.float32)
    se2_b = model.fusion.se_fc2.bias.detach().cpu().numpy().astype(np.float32)
    p1_dw, p1_pw, p1_b = fold_dw_sep_bn(model.fusion.proj1)
    p2_dw, p2_pw, p2_b = fold_dw_sep_bn(model.fusion.proj2)
    for arr_name, arr in [
        ("W_SE_FC1", se1_w), ("B_SE_FC1", se1_b),
        ("W_SE_FC2", se2_w), ("B_SE_FC2", se2_b),
        ("W_PROJ1_DW", p1_dw), ("W_PROJ1_PW", p1_pw), ("B_PROJ1_BN", p1_b),
        ("W_PROJ2_DW", p2_dw), ("W_PROJ2_PW", p2_pw), ("B_PROJ2_BN", p2_b),
    ]:
        total_folded_floats += int(arr.size)
        parts.append(fmt_c_array(arr_name, arr))

    # Local head
    h0_w = model.head.net[0].weight.detach().cpu().numpy().astype(np.float32)
    h0_b = model.head.net[0].bias.detach().cpu().numpy().astype(np.float32)
    h3_w = model.head.net[3].weight.detach().cpu().numpy().astype(np.float32)
    h3_b = model.head.net[3].bias.detach().cpu().numpy().astype(np.float32)
    for arr_name, arr in [
        ("W_HEAD_0", h0_w), ("B_HEAD_0", h0_b),
        ("W_HEAD_3", h3_w), ("B_HEAD_3", h3_b),
    ]:
        total_folded_floats += int(arr.size)
        parts.append(fmt_c_array(arr_name, arr))

    # Golden test sample & logits
    for m_idx, x_arr in enumerate(sample_inputs):
        parts.append(fmt_c_array(f"TEST_X_{m_idx}", x_arr))
    parts.append(fmt_c_array("EXPECTED_LOGITS", expected_logits))
    parts.append(f"#define EXPECTED_PRED {int(np.argmax(expected_logits))}")
    parts.append(f"#define TOTAL_FOLDED_FLOATS {total_folded_floats}")
    parts.append("")
    parts.append("#endif")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")
    return total_folded_floats


def benchmark_laptop_cpu(
    torch_wrapper: ExportMultimodalWrapper,
    onnx_path: str,
    sample_inputs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    threads: int = 4,
    warmup: int = 100,
    repeats: int = 1000,
    rounds: int = 3,
) -> Dict[str, object]:
    """Run unified protocol (bs=1, threads=4, 100 warmup + 1000 repeats x 3) on PyTorch & ORT."""
    # PyTorch CPU benchmark
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    cpu_model = copy.deepcopy(torch_wrapper).to("cpu").eval()
    t_inputs = [torch.from_numpy(a.copy()) for a in sample_inputs]

    pt_round_means: List[float] = []
    pt_all: List[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = cpu_model(*t_inputs)
        for _ in range(rounds):
            lat_ms: List[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                _ = cpu_model(*t_inputs)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
            pt_round_means.append(float(np.mean(lat_ms)))
            pt_all.extend(lat_ms)
    torch.set_num_threads(prev_threads)

    # Run ONNX Runtime CPU benchmark in an isolated subprocess (no PyTorch/CUDA memory pollution)
    ort_sub_code = r'''
import ctypes, ctypes.wintypes, json, sys, time
import numpy as np
import onnxruntime as ort

onnx_path, npz_path, threads, warmup, repeats, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
npz = np.load(npz_path)
opts = ort.SessionOptions()
opts.intra_op_num_threads = threads
opts.inter_op_num_threads = 1
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
feed = {inp.name: npz[inp.name] for inp in sess.get_inputs()}

for _ in range(warmup):
    sess.run(None, feed)
round_means, all_ms = [], []
for _ in range(rounds):
    lats = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(None, feed)
        lats.append((time.perf_counter() - t0) * 1000.0)
    round_means.append(float(np.mean(lats)))
    all_ms.extend(lats)

class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
k32.K32GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]
k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
peak_mb = float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
print(json.dumps({
    "round_means_ms": [round(v, 4) for v in round_means],
    "mean_ms": round(float(np.mean(round_means)), 4),
    "std_ms": round(float(np.std(round_means, ddof=0)), 4),
    "p50_ms": round(float(np.percentile(all_ms, 50)), 4),
    "p95_ms": round(float(np.percentile(all_ms, 95)), 4),
    "ort_peak_rss_mb": round(peak_mb, 2),
}))
'''
    npz_path = os.path.join(INPUT_DIR, f"{os.path.basename(onnx_path).split('_')[-2]}_sample.npz")
    ort_out = subprocess.check_output(
        [sys.executable, "-c", ort_sub_code, onnx_path, npz_path, str(threads), str(warmup), str(repeats), str(rounds)],
        text=True,
    ).strip()
    ort_res = json.loads(ort_out)

    return {
        "pytorch_cpu_4t": {
            "round_means_ms": [round(v, 4) for v in pt_round_means],
            "mean_ms": round(float(np.mean(pt_round_means)), 4),
            "std_ms": round(float(np.std(pt_round_means, ddof=0)), 4),
            "p50_ms": round(float(np.percentile(pt_all, 50)), 4),
            "p95_ms": round(float(np.percentile(pt_all, 95)), 4),
        },
        "onnxruntime_cpu_4t": ort_res,
        "ort_peak_rss_mb": ort_res["ort_peak_rss_mb"],
    }


def export_dataset(mode: str, seed: int = 42) -> Dict[str, object]:
    os.makedirs(ONNX_DIR, exist_ok=True)
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(C99_DIR, exist_ok=True)

    set_seed(seed)
    if mode == "wesad":
        clients, mod_dims, ncls, seq_len = load_wesad("./data/WESAD", 320, 160, target_client=0, seed=seed)
    elif mode == "mhealth":
        clients, mod_dims, ncls, seq_len = load_mhealth("./data/MHEALTHDATASET", 200, 100, target_client=0, seed=seed)
    else:
        clients, mod_dims, ncls, seq_len = load_pamap2("./data/PAMAP2_Dataset", 200, 100, target_client=0, seed=seed)

    cfg = FLConfig(num_rounds=30, local_epochs=2, batch_size=128, lr=5e-3, use_decouple=True)
    for c in clients:
        c.to(cfg.device)

    all_ids = [c.client_id for c in clients]
    retain_ids = [cid for cid in all_ids if cid != 0]

    set_seed(seed)
    init_m = MultimodalDecoupledCNN(mod_dims, ncls)
    fedper_state, tmpl = run_federated_training(
        clients, all_ids, mod_dims, ncls, cfg,
        extract_shared_params(init_m, True),
        extract_shared_buffers(init_m, True),
        record_calib_history=False,
        val_eval_ids=retain_ids,
        verbose=False,
        tag=f"{mode}-FedPer",
    )
    set_seed(seed)
    ms_res, ms_diag = run_ma_specdyn_fu_unlearning(
        fedper_state=fedper_state,
        model_template=tmpl,
        clients=clients,
        departing_clients=[0],
        fl_config=cfg,
        alpha=1.0,
        base_lam=0.08,
        k_ratio=0.25,
        power_gamma=6.0,
        lam_power=4.0,
        use_loo_bn=True,
        recover_rounds=2,
        edge_structured=True,
        use_decouple=True,
        name=f"{mode}-MA-SpecDyn-FU",
        verbose=False,
    )

    # Deploy client 1's personalized unlearned model (shared backbone + client 1 head)
    deploy_model = copy.deepcopy(tmpl).to("cpu")
    load_into_model(
        deploy_model,
        ms_res.state.global_shared_params,
        ms_res.state.global_shared_buffers,
        ms_res.state.local_heads[1],
    )
    deploy_model.eval()
    wrapper = ExportMultimodalWrapper(deploy_model).eval()

    # Extract a real test window from client 1
    c1_test = clients[1].test_dataset
    sample_tuple = tuple(
        c1_test.data[m][0:1].detach().cpu().numpy().astype(np.float32)
        for m in deploy_model.modality_names
    )
    torch_tuple = tuple(torch.from_numpy(a) for a in sample_tuple)
    with torch.no_grad():
        torch_logits = wrapper(*torch_tuple).numpy().astype(np.float32)

    # Export single-file FP32 ONNX (legacy/standard exporter for inline weights, no .data sidecar)
    onnx_path = os.path.join(ONNX_DIR, f"ma_specdyn_fu_{mode}_fp32.onnx")
    in_names = [f"x_{m}" for m in deploy_model.modality_names]
    torch.onnx.export(
        wrapper,
        torch_tuple,
        onnx_path,
        input_names=in_names,
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx_path)
    onnx_bytes = os.path.getsize(onnx_path)

    # Verify PyTorch vs ONNX Runtime output parity (< 1e-5) on real + random inputs
    ort_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_logits_real = ort_sess.run(None, dict(zip(in_names, sample_tuple)))[0]
    max_diff_real = float(np.max(np.abs(torch_logits - ort_logits_real)))

    rng = np.random.default_rng(1234)
    rand_tuple = tuple(rng.standard_normal(a.shape).astype(np.float32) for a in sample_tuple)
    with torch.no_grad():
        torch_logits_rand = wrapper(*(torch.from_numpy(a) for a in rand_tuple)).numpy()
    ort_logits_rand = ort_sess.run(None, dict(zip(in_names, rand_tuple)))[0]
    max_diff_rand = float(np.max(np.abs(torch_logits_rand - ort_logits_rand)))
    assert max_diff_real < 1e-5 and max_diff_rand < 1e-5, (
        f"ONNX parity failed: real={max_diff_real}, rand={max_diff_rand}"
    )

    # Save sample test fixture (.npz + .json for Android/mobile testing)
    npz_path = os.path.join(INPUT_DIR, f"{mode}_sample.npz")
    np.savez(npz_path, **dict(zip(in_names, sample_tuple)), expected_logits=torch_logits)
    json_path = os.path.join(INPUT_DIR, f"{mode}_sample.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": mode,
                "modality_names": deploy_model.modality_names,
                "shapes": {k: list(v.shape) for k, v in zip(in_names, sample_tuple)},
                "inputs": {k: v.reshape(-1).tolist() for k, v in zip(in_names, sample_tuple)},
                "expected_logits": torch_logits.reshape(-1).tolist(),
                "expected_pred": int(np.argmax(torch_logits)),
            },
            f,
        )

    # Export bare-metal C99 header + compile & verify on PC gcc
    c99_hdr = os.path.join(C99_DIR, f"model_{mode}.h")
    folded_floats = write_c99_model_header(
        mode=mode,
        model=deploy_model,
        seq_len=seq_len,
        sample_inputs=sample_tuple,
        expected_logits=torch_logits.reshape(-1),
        out_path=c99_hdr,
    )
    exe_path = os.path.join(C99_DIR, f"verify_{mode}.exe")
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-std=c99",
            f'-DMODEL_HEADER="model_{mode}.h"',
            os.path.join(C99_DIR, "main_pc_verify.c"),
            "-lm",
            "-o",
            exe_path,
        ],
        check=True,
    )
    c99_out = subprocess.check_output([exe_path], text=True).strip()

    # Laptop CPU benchmark
    bench = benchmark_laptop_cpu(wrapper, onnx_path, sample_tuple)
    param_cnt = deploy_model.count_parameters(True)["total"]
    shared_cnt = deploy_model.count_parameters(True)["shared"]
    num_channels = sum(
        t.shape[0] if t.ndim >= 2 else 1 for t in ms_res.state.global_shared_params.values()
    )

    return {
        "dataset": mode,
        "method": "MA-SpecDyn-FU (r=2, Edge-STRUCT)",
        "params": param_cnt,
        "shared_params": shared_cnt,
        "folded_floats": folded_floats,
        "edge_struct_mask_bytes": (num_channels + 7) // 8,
        "unstruct_mask_bytes": (shared_cnt + 7) // 8,
        "edge_struct_comm_mb": round(ms_res.comm_bytes / 1e6, 4),
        "actual_rec_sparse_pct": round(float(ms_diag["actual_rec_sparse_pct"]), 2),
        "onnx_file_mb": round(onnx_bytes / (1024.0 * 1024.0), 4),
        "onnx_file_kb": round(onnx_bytes / 1024.0, 2),
        "max_abs_diff_real": max_diff_real,
        "max_abs_diff_rand": max_diff_rand,
        "c99_pc_verify": c99_out,
        "laptop_bench": bench,
    }


def main() -> None:
    os.chdir(ROOT_DIR)
    summary = {}
    for mode in ("wesad", "mhealth", "pamap2"):
        print("=" * 78)
        print(f"Exporting & Benchmarking {mode.upper()} (seed=42, MA-SpecDyn-FU r=2 Edge-STRUCT)")
        print("=" * 78)
        info = export_dataset(mode, seed=42)
        summary[mode] = info
        pt = info["laptop_bench"]["pytorch_cpu_4t"]
        ot = info["laptop_bench"]["onnxruntime_cpu_4t"]
        print(
            f"[{mode.upper()}] ONNX={info['onnx_file_kb']:.2f} KB | "
            f"Diff(real)={info['max_abs_diff_real']:.2e}, Diff(rand)={info['max_abs_diff_rand']:.2e}"
        )
        print(f"  C99 PC Verify : {info['c99_pc_verify']}")
        print(
            f"  Laptop PyTorch (4T): {pt['mean_ms']:.3f} ± {pt['std_ms']:.3f} ms "
            f"(P50={pt['p50_ms']:.3f}, P95={pt['p95_ms']:.3f})"
        )
        print(
            f"  Laptop ORT CPU (4T): {ot['mean_ms']:.3f} ± {ot['std_ms']:.3f} ms "
            f"(P50={ot['p50_ms']:.3f}, P95={ot['p95_ms']:.3f}) | ORT PeakRSS={info['laptop_bench']['ort_peak_rss_mb']} MB"
        )

    out_json = os.path.join(EDGE_DIR, "laptop_baseline.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved laptop baseline & export manifest -> {out_json}")


if __name__ == "__main__":
    main()
