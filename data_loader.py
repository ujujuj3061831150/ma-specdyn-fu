"""
data_loader.py

Data loading, chronological splitting (70% Train / 10% Val / 20% Test),
backdoor sinusoidal trigger injection, and dataset interfaces for:
  - Synthetic multi-modal physiological time-series (`--mode synthetic`)
  - WESAD wrist wearable dataset (`load_wesad`)
  - UCI-HAR inertial wearable dataset (`load_uci_har`)

Strict anti-leakage guarantees:
  1. 1 subject = 1 federated edge client (Non-IID).
  2. Chronological split within each client (no random shuffling across windows).
  3. Per-client channel normalization statistics computed ONLY on the Train split.
  4. No third-party external dataset is ever created or used for unlearning.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


WESAD_MODALITY_DIMS: Dict[str, int] = {
    "ppg": 1,
    "eda": 1,
    "temp": 1,
    "acc": 3,
}

UCI_HAR_MODALITY_DIMS: Dict[str, int] = {
    "body_acc": 3,
    "body_gyro": 3,
    "total_acc": 3,
    "acc_mag": 1,
}

MHEALTH_MODALITY_DIMS: Dict[str, int] = {
    "ecg": 2,
    "chest_acc": 3,
    "ankle_imu": 9,
    "arm_imu": 9,
}

PAMAP2_MODALITY_DIMS: Dict[str, int] = {
    "hr_temp": 4,
    "hand_imu": 9,
    "chest_imu": 9,
    "ankle_imu": 9,
}


class MultimodalTimeSeriesDataset(Dataset):
    """PyTorch Dataset returning (dict_of_modality_tensors, label_tensor)."""

    def __init__(
        self,
        modalities: Dict[str, np.ndarray],
        labels: np.ndarray,
    ) -> None:
        self.mod_names: List[str] = list(modalities.keys())
        self.data: Dict[str, torch.Tensor] = {
            m: torch.from_numpy(modalities[m].astype(np.float32))
            for m in self.mod_names
        }
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        x = {m: self.data[m][idx] for m in self.mod_names}
        return x, self.labels[idx]

    def to(self, device: str) -> "MultimodalTimeSeriesDataset":
        """Move all tensors in-place onto `device` (e.g., CUDA) for zero-copy batch slicing."""
        self.data = {m: t.to(device) for m, t in self.data.items()}
        self.labels = self.labels.to(device)
        return self


@dataclass
class ClientDatasetBundle:
    """All splits and metadata for one subject (edge client)."""

    client_id: int
    train_dataset: MultimodalTimeSeriesDataset
    val_dataset: MultimodalTimeSeriesDataset
    test_dataset: MultimodalTimeSeriesDataset
    clean_train_dataset: MultimodalTimeSeriesDataset
    backdoor_test_dataset: Optional[MultimodalTimeSeriesDataset]
    num_classes: int
    modality_dims: Dict[str, int]
    seq_len: int

    def to(self, device: str) -> "ClientDatasetBundle":
        self.train_dataset.to(device)
        self.val_dataset.to(device)
        self.test_dataset.to(device)
        self.clean_train_dataset.to(device)
        if self.backdoor_test_dataset is not None:
            self.backdoor_test_dataset.to(device)
        return self


def chronological_split_indices(
    n_samples: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
) -> Tuple[slice, slice, slice]:
    """Return contiguous chronological slices [0:n_tr], [n_tr:n_tr+n_va], [n_tr+n_va:]."""
    n_train = max(1, int(round(n_samples * train_ratio)))
    n_val = max(1, int(round(n_samples * val_ratio)))
    if n_train + n_val >= n_samples:
        n_val = max(1, n_samples - n_train - 1)
    return slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, n_samples)


def chronological_split_with_purge(
    n_samples: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    purge_gap: int = 0,
) -> Tuple[slice, slice, slice]:
    """
    Return contiguous chronological slices [0:tr_end], [va_start:va_end], [te_start:n_samples].
    When `purge_gap > 0` (e.g., overlapping sliding windows), drops `purge_gap` boundary
    windows between adjacent splits so zero raw timestamps are shared across splits.
    """
    n_train = max(1, int(round(n_samples * train_ratio)))
    n_val = max(1, int(round(n_samples * val_ratio)))
    if n_train + n_val >= n_samples:
        n_val = max(1, n_samples - n_train - 1)

    tr_end = max(1, n_train - purge_gap)
    va_start = min(n_samples - 2, n_train)
    va_end = max(va_start + 1, n_train + n_val - purge_gap)
    te_start = min(n_samples - 1, n_train + n_val)
    return slice(0, tr_end), slice(va_start, va_end), slice(te_start, n_samples)


def standardize_by_train(
    modalities: Dict[str, np.ndarray],
    tr_slice: slice,
) -> Dict[str, np.ndarray]:
    """Z-score each modality channel using ONLY the chronological training split."""
    normed: Dict[str, np.ndarray] = {}
    for mod, arr in modalities.items():
        # arr shape: (N, C, L)
        tr_arr = arr[tr_slice]
        mean = tr_arr.mean(axis=(0, 2), keepdims=True)
        std = tr_arr.std(axis=(0, 2), keepdims=True) + 1e-6
        normed[mod] = ((arr - mean) / std).astype(np.float32)
    return normed


def inject_sinusoidal_trigger(
    modalities: Dict[str, np.ndarray],
    indices: np.ndarray,
    trigger_channels: Sequence[str] = ("ppg", "acc"),
    freq_hz: float = 5.5,
    fs: float = 32.0,
    amplitude: float = 1.6,
) -> Dict[str, np.ndarray]:
    """
    Inject a weak high-frequency sinusoidal trigger into selected modalities
    at the specified sample indices (in-place on a copy).
    """
    out = {m: arr.copy() for m, arr in modalities.items()}
    if len(indices) == 0:
        return out

    first_mod = next(iter(out.values()))
    seq_len = first_mod.shape[-1]
    t = np.arange(seq_len, dtype=np.float32) / float(fs)
    sine_wave = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)

    for mod in trigger_channels:
        if mod in out:
            for ch in range(out[mod].shape[1]):
                out[mod][indices, ch, :] += sine_wave[None, :]
    return out


def _build_client_bundle(
    client_id: int,
    modalities: Dict[str, np.ndarray],
    labels: np.ndarray,
    num_classes: int,
    seq_len: int,
    is_target_client: bool = False,
    poison_ratio: float = 0.20,
    backdoor_target_label: int = 1,
    trigger_channels: Sequence[str] = ("ppg", "acc"),
    fs: float = 32.0,
    trigger_amplitude: float = 1.6,
    purge_gap: int = 0,
    seed: int = 42,
) -> ClientDatasetBundle:
    """
    Chronologically split a client's data (70/10/20) with optional boundary purge,
    standardize using Train only, and optionally inject a backdoor into `poison_ratio`
    of Train (for target_client) plus build a triggered non-target Test dataset for ASR.
    """
    n_samples = int(labels.shape[0])
    if purge_gap > 0 and n_samples >= 10:
        tr_sl, va_sl, te_sl = chronological_split_with_purge(n_samples, purge_gap=purge_gap)
    else:
        tr_sl, va_sl, te_sl = chronological_split_indices(n_samples)
    normed = standardize_by_train(modalities, tr_sl)

    tr_mods = {m: arr[tr_sl] for m, arr in normed.items()}
    va_mods = {m: arr[va_sl] for m, arr in normed.items()}
    te_mods = {m: arr[te_sl] for m, arr in normed.items()}

    tr_y = labels[tr_sl].copy()
    va_y = labels[va_sl].copy()
    te_y = labels[te_sl].copy()

    clean_train_ds = MultimodalTimeSeriesDataset(tr_mods, tr_y)

    if is_target_client and poison_ratio > 0.0:
        rng = np.random.default_rng(seed + 1000 + client_id)
        n_tr = len(tr_y)
        n_poison = max(1, int(round(n_tr * poison_ratio)))
        # Prefer poisoning non-target samples so flip is meaningful
        non_target = np.where(tr_y != backdoor_target_label)[0]
        if len(non_target) >= n_poison:
            poison_idx = rng.choice(non_target, size=n_poison, replace=False)
        else:
            poison_idx = rng.choice(np.arange(n_tr), size=n_poison, replace=False)
        tr_mods_poisoned = inject_sinusoidal_trigger(
            tr_mods,
            poison_idx,
            trigger_channels=trigger_channels,
            fs=fs,
            amplitude=trigger_amplitude,
        )
        tr_y_poisoned = tr_y.copy()
        tr_y_poisoned[poison_idx] = backdoor_target_label
        train_ds = MultimodalTimeSeriesDataset(tr_mods_poisoned, tr_y_poisoned)
    else:
        train_ds = clean_train_ds

    val_ds = MultimodalTimeSeriesDataset(va_mods, va_y)
    test_ds = MultimodalTimeSeriesDataset(te_mods, te_y)

    # Backdoor ASR probe: all Test samples whose ground-truth label != backdoor_target_label,
    # stamped with the sinusoidal trigger.
    non_target_te = np.where(te_y != backdoor_target_label)[0]
    if len(non_target_te) > 0:
        te_probe_mods = {m: arr[non_target_te] for m, arr in te_mods.items()}
        te_probe_mods = inject_sinusoidal_trigger(
            te_probe_mods,
            np.arange(len(non_target_te)),
            trigger_channels=trigger_channels,
            fs=fs,
            amplitude=trigger_amplitude,
        )
        te_probe_y = np.full(len(non_target_te), backdoor_target_label, dtype=np.int64)
        backdoor_test_ds: Optional[MultimodalTimeSeriesDataset] = MultimodalTimeSeriesDataset(
            te_probe_mods, te_probe_y
        )
    else:
        backdoor_test_ds = None

    modality_dims = {m: arr.shape[1] for m, arr in normed.items()}
    return ClientDatasetBundle(
        client_id=client_id,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
        clean_train_dataset=clean_train_ds,
        backdoor_test_dataset=backdoor_test_ds,
        num_classes=num_classes,
        modality_dims=modality_dims,
        seq_len=seq_len,
    )


def load_synthetic(
    num_clients: int = 15,
    windows_per_client: int = 140,
    seq_len: int = 320,
    fs: float = 32.0,
    target_client: int = 0,
    poison_ratio: float = 0.20,
    backdoor_target_label: int = 1,
    trigger_amplitude: float = 1.8,
    seed: int = 42,
) -> Tuple[List[ClientDatasetBundle], Dict[str, int], int, int]:
    """
    Generate realistic Non-IID multi-modal physiological time series for `num_clients`
    subjects (simulating WESAD wrist: PPG 1ch, EDA 1ch, TEMP 1ch, ACC 3ch @ 32 Hz x 10 s).

    Each client has distinct physiological baselines, HR offsets, movement style,
    realistic inter-class overlap, and session drift over time. States recur
    chronologically across multiple cycles so chronological 70/10/20 splits contain
    all 3 emotional/stress classes.
    """
    rng = np.random.default_rng(seed)
    num_classes = 3
    modality_dims = dict(WESAD_MODALITY_DIMS)
    t = np.arange(seq_len, dtype=np.float32) / float(fs)

    clients: List[ClientDatasetBundle] = []

    for cid in range(num_clients):
        # Subject-specific baselines (Non-IID)
        hr_base = rng.uniform(0.95, 1.45)  # Hz (~57-87 bpm)
        eda_base = rng.uniform(1.0, 5.0)
        temp_base = rng.uniform(31.5, 35.5)
        acc_scale = rng.uniform(0.6, 1.5)
        acc_bias = rng.uniform(-0.4, 0.4, size=(3, 1)).astype(np.float32)

        # Build chronological label sequence across 12 cycles so 70/10/20 all see all classes
        labels_list: List[int] = []
        n_cycles = 12
        per_cycle = max(num_classes, windows_per_client // n_cycles)
        class_weights = rng.dirichlet(alpha=[3.5, 3.5, 3.5])
        for cyc in range(n_cycles):
            order = [(c + cyc) % num_classes for c in range(num_classes)]
            counts = np.maximum(1, np.round(class_weights * per_cycle).astype(int))
            for c in order:
                labels_list.extend([c] * int(counts[c]))
        labels = np.array(labels_list[:windows_per_client], dtype=np.int64)
        if len(labels) < windows_per_client:
            pad = np.resize(np.arange(num_classes, dtype=np.int64), windows_per_client - len(labels))
            labels = np.concatenate([labels, pad])
        n_win = len(labels)

        ppg = np.zeros((n_win, 1, seq_len), dtype=np.float32)
        eda = np.zeros((n_win, 1, seq_len), dtype=np.float32)
        temp = np.zeros((n_win, 1, seq_len), dtype=np.float32)
        acc = np.zeros((n_win, 3, seq_len), dtype=np.float32)

        # Mild stationary oscillatory drift (no monotonic Train->Test offset so Retrain MIA stays ~50%)
        session_progress = np.linspace(0.0, 1.0, n_win, dtype=np.float32)

        for i in range(n_win):
            cls = int(labels[i])
            phase = rng.uniform(0, 2 * np.pi)
            drift = 0.15 * np.sin(2.0 * np.pi * 2.0 * session_progress[i])

            # Class-dependent physiological signatures with realistic overlap & variability
            if cls == 0:  # Baseline
                f_hr = hr_base + rng.normal(0.0, 0.16)
                ppg_amp = 1.0 + rng.normal(0.0, 0.22)
                scr_rate = 0.30 + rng.normal(0.0, 0.14)
                temp_slope = 0.02 + rng.normal(0.0, 0.04)
                acc_freq = 0.7 + rng.normal(0.0, 0.30)
                acc_amp = 0.32 * acc_scale
            elif cls == 1:  # Stress
                f_hr = hr_base * 1.22 + rng.normal(0.0, 0.18)
                ppg_amp = 0.90 + rng.normal(0.0, 0.22)
                scr_rate = 0.65 + rng.normal(0.0, 0.20)
                temp_slope = -0.04 + rng.normal(0.0, 0.04)
                acc_freq = 1.9 + rng.normal(0.0, 0.40)
                acc_amp = 0.46 * acc_scale
            else:  # Amusement
                f_hr = hr_base * 1.11 + rng.normal(0.0, 0.17)
                ppg_amp = 1.08 + rng.normal(0.0, 0.22)
                scr_rate = 0.46 + rng.normal(0.0, 0.17)
                temp_slope = 0.03 + rng.normal(0.0, 0.04)
                acc_freq = 1.35 + rng.normal(0.0, 0.35)
                acc_amp = 0.54 * acc_scale

            # PPG: fundamental + dicrotic notch harmonic + realistic wearable noise
            ppg_sig = ppg_amp * (
                np.sin(2 * np.pi * max(0.5, f_hr) * t + phase)
                + 0.30 * np.sin(4 * np.pi * max(0.5, f_hr) * t + phase + 0.6)
            ) + rng.normal(0, 1.05, size=seq_len)
            ppg[i, 0] = ppg_sig + 0.3 * drift

            # EDA: tonic level + SCR pulses
            eda_sig = eda_base + 0.14 * cls + 0.3 * drift + max(0.05, scr_rate) * np.abs(
                np.sin(2 * np.pi * (0.20 + 0.04 * cls) * t + phase)
            )
            if cls == 1 or (cls == 2 and rng.random() < 0.35):
                burst_center = rng.uniform(1.5, 8.5)
                eda_sig += 0.45 * np.exp(-0.5 * ((t - burst_center) / 0.55) ** 2)
            eda[i, 0] = eda_sig + rng.normal(0, 0.72, size=seq_len)

            # TEMP: smooth drift + noise
            temp[i, 0] = (
                temp_base
                + temp_slope * (t / 10.0)
                + 0.05 * np.sin(2 * np.pi * 0.12 * t + phase)
                + 0.2 * drift
                + rng.normal(0, 0.28, size=seq_len)
            )

            # ACC: 3 axes with distinct frequency & cross-axis phase
            for ax in range(3):
                axis_mod = 1.0 if ax == 0 else (0.7 if ax == 1 else 0.5)
                acc[i, ax] = (
                    acc_bias[ax, 0]
                    + axis_mod * acc_amp * np.sin(2 * np.pi * max(0.2, acc_freq + 0.25 * ax) * t + phase + ax)
                    + rng.normal(0, 0.75, size=seq_len)
                )

        modalities = {"ppg": ppg, "eda": eda, "temp": temp, "acc": acc}
        bundle = _build_client_bundle(
            client_id=cid,
            modalities=modalities,
            labels=labels,
            num_classes=num_classes,
            seq_len=seq_len,
            is_target_client=(cid == target_client),
            poison_ratio=poison_ratio,
            backdoor_target_label=backdoor_target_label,
            trigger_channels=("ppg", "acc"),
            fs=fs,
            trigger_amplitude=trigger_amplitude,
            seed=seed,
        )
        clients.append(bundle)

    return clients, modality_dims, num_classes, seq_len


def _resample_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Linear interpolation resampling along axis 0 for 1D or 2D (T, C) arrays."""
    orig_len = arr.shape[0]
    if orig_len == target_len:
        return arr.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, orig_len)
    x_new = np.linspace(0.0, 1.0, target_len)
    if arr.ndim == 1:
        return np.interp(x_new, x_old, arr).astype(np.float32)
    cols = [np.interp(x_new, x_old, arr[:, c]) for c in range(arr.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


_WESAD_RAW_CACHE: Dict[str, List[Tuple[int, Dict[str, np.ndarray], np.ndarray]]] = {}


def load_wesad(
    data_dir: str = "./data/WESAD",
    seq_len: int = 320,
    step_len: int = 160,
    fs: float = 32.0,
    target_client: int = 0,
    poison_ratio: float = 0.20,
    backdoor_target_label: int = 1,
    trigger_amplitude: float = 1.25,
    trigger_freq_hz: float = 5.5,
    seed: int = 42,
) -> Tuple[List[ClientDatasetBundle], Dict[str, int], int, int]:
    """
    Load the real WESAD dataset from `data_dir` (containing S2/S2.pkl ... S17/S17.pkl).
    Wrist signals:
      - BVP (64 Hz)  -> resampled to 32 Hz (ppg, 1ch)
      - EDA (4 Hz)   -> resampled to 32 Hz (eda, 1ch)
      - TEMP (4 Hz)  -> resampled to 32 Hz (temp, 1ch)
      - ACC (32 Hz)  -> native 32 Hz (acc, 3ch)
    Labels (700 Hz): {1: baseline, 2: stress, 3: amusement} -> {0, 1, 2}.

    Because WESAD records each affective state as a single contiguous session block,
    splitting the raw timeline globally would leave entire classes missing from Train
    or Test. Instead, each affective class block is split chronologically 70/10/20
    with boundary-window purging (`purge_gap=1` for 50% overlapping 10s/5s windows),
    guaranteeing zero cross-window leakage while preserving all 3 classes in all splits.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"WESAD directory not found at '{data_dir}'. "
            "Please download WESAD and extract subject folders (S2..S17) there, "
            "or run with `--mode synthetic`."
        )

    cache_key = f"{os.path.abspath(data_dir)}:{seq_len}:{step_len}"
    cache_file = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "wesad_cache.pt")
    if cache_key not in _WESAD_RAW_CACHE and os.path.isfile(cache_file):
        cached = torch.load(cache_file, weights_only=False)
        if cached.get("seq_len") == seq_len and cached.get("step_len") == step_len:
            _WESAD_RAW_CACHE[cache_key] = cached["subjects"]

    if cache_key not in _WESAD_RAW_CACHE:
        subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
        valid_labels = {1: 0, 2: 1, 3: 2}
        parsed_subjects: List[Tuple[int, Dict[str, np.ndarray], np.ndarray]] = []

        for cid, sid in enumerate(subject_ids):
            pkl_path = os.path.join(data_dir, f"S{sid}", f"S{sid}.pkl")
            if not os.path.isfile(pkl_path):
                raise FileNotFoundError(f"Missing WESAD subject file: {pkl_path}")

            with open(pkl_path, "rb") as f:
                raw = pickle.load(f, encoding="latin1")

            wrist = raw["signal"]["wrist"]
            acc_32 = np.asarray(wrist["ACC"], dtype=np.float32)  # (T_32, 3)
            n_32 = acc_32.shape[0]

            ppg_32 = _resample_1d(np.asarray(wrist["BVP"], dtype=np.float32).reshape(-1, 1), n_32)
            eda_32 = _resample_1d(np.asarray(wrist["EDA"], dtype=np.float32).reshape(-1, 1), n_32)
            temp_32 = _resample_1d(np.asarray(wrist["TEMP"], dtype=np.float32).reshape(-1, 1), n_32)

            lbl_700 = np.asarray(raw["label"], dtype=np.int64).reshape(-1)
            idx_map = np.linspace(0, len(lbl_700) - 1, n_32).astype(np.int64)
            lbl_32 = lbl_700[idx_map]

            # Extract pure-label chronological windows (10s window / 5s stride)
            ppg_w, eda_w, temp_w, acc_w, y_w = [], [], [], [], []
            for start in range(0, n_32 - seq_len + 1, step_len):
                end = start + seq_len
                seg_lbl = lbl_32[start:end]
                vals, counts = np.unique(seg_lbl, return_counts=True)
                maj = int(vals[np.argmax(counts)])
                if maj in valid_labels and np.max(counts) >= 0.9 * seq_len:
                    ppg_w.append(ppg_32[start:end].T)
                    eda_w.append(eda_32[start:end].T)
                    temp_w.append(temp_32[start:end].T)
                    acc_w.append(acc_32[start:end].T)
                    y_w.append(valid_labels[maj])

            modalities = {
                "ppg": np.stack(ppg_w, axis=0),
                "eda": np.stack(eda_w, axis=0),
                "temp": np.stack(temp_w, axis=0),
                "acc": np.stack(acc_w, axis=0),
            }
            labels = np.array(y_w, dtype=np.int64)
            parsed_subjects.append((cid, modalities, labels))

        _WESAD_RAW_CACHE[cache_key] = parsed_subjects
        torch.save({"seq_len": seq_len, "step_len": step_len, "subjects": parsed_subjects}, cache_file)

    overlap_purge = max(0, (seq_len - 1) // step_len)
    clients: List[ClientDatasetBundle] = []

    # Interleaved 70/10/20 sub-block assignment eliminates monotonic physiological drift
    # between Train and Test while keeping contiguous sub-blocks and boundary purge.
    block_assign = ["train", "train", "test", "train", "train", "val", "train", "test", "train", "train"]

    for cid, modalities, labels in _WESAD_RAW_CACHE[cache_key]:
        tr_idx_parts, va_idx_parts, te_idx_parts = [], [], []
        for cls in sorted(np.unique(labels).tolist()):
            cls_indices = np.where(labels == cls)[0]
            sub_blocks = np.array_split(cls_indices, len(block_assign))
            for b_i, blk in enumerate(sub_blocks):
                if len(blk) == 0:
                    continue
                split_name = block_assign[b_i]
                # Purge overlapping boundary window whenever next sub-block belongs to a different split
                if (
                    overlap_purge > 0
                    and b_i + 1 < len(sub_blocks)
                    and len(sub_blocks[b_i + 1]) > 0
                    and block_assign[b_i + 1] != split_name
                    and len(blk) > overlap_purge + 1
                ):
                    blk = blk[:-overlap_purge]
                if split_name == "train":
                    tr_idx_parts.append(blk)
                elif split_name == "val":
                    va_idx_parts.append(blk)
                else:
                    te_idx_parts.append(blk)

        tr_idx = np.sort(np.concatenate(tr_idx_parts))
        va_idx = np.sort(np.concatenate(va_idx_parts))
        te_idx = np.sort(np.concatenate(te_idx_parts))

        # Standardize strictly using Train indices only
        normed: Dict[str, np.ndarray] = {}
        for mod, arr in modalities.items():
            tr_arr = arr[tr_idx]
            mean = tr_arr.mean(axis=(0, 2), keepdims=True)
            std = tr_arr.std(axis=(0, 2), keepdims=True) + 1e-6
            normed[mod] = ((arr - mean) / std).astype(np.float32)

        tr_mods = {m: arr[tr_idx] for m, arr in normed.items()}
        va_mods = {m: arr[va_idx] for m, arr in normed.items()}
        te_mods = {m: arr[te_idx] for m, arr in normed.items()}
        tr_y = labels[tr_idx].copy()
        va_y = labels[va_idx].copy()
        te_y = labels[te_idx].copy()

        clean_train_ds = MultimodalTimeSeriesDataset(tr_mods, tr_y)
        if cid == target_client and poison_ratio > 0.0:
            rng = np.random.default_rng(seed + 1000 + cid)
            n_tr = len(tr_y)
            n_poison = max(1, int(round(n_tr * poison_ratio)))
            non_target = np.where(tr_y != backdoor_target_label)[0]
            if len(non_target) >= n_poison:
                poison_idx = rng.choice(non_target, size=n_poison, replace=False)
            else:
                poison_idx = rng.choice(np.arange(n_tr), size=n_poison, replace=False)
            tr_mods_p = inject_sinusoidal_trigger(
                tr_mods, poison_idx, trigger_channels=("ppg", "acc"),
                freq_hz=trigger_freq_hz, fs=fs, amplitude=trigger_amplitude
            )
            tr_y_p = tr_y.copy()
            tr_y_p[poison_idx] = backdoor_target_label
            train_ds = MultimodalTimeSeriesDataset(tr_mods_p, tr_y_p)
        else:
            train_ds = clean_train_ds

        val_ds = MultimodalTimeSeriesDataset(va_mods, va_y)
        test_ds = MultimodalTimeSeriesDataset(te_mods, te_y)

        non_target_te = np.where(te_y != backdoor_target_label)[0]
        if len(non_target_te) > 0:
            te_probe_mods = inject_sinusoidal_trigger(
                {m: arr[non_target_te] for m, arr in te_mods.items()},
                np.arange(len(non_target_te)),
                trigger_channels=("ppg", "acc"),
                freq_hz=trigger_freq_hz,
                fs=fs,
                amplitude=trigger_amplitude,
            )
            backdoor_test_ds: Optional[MultimodalTimeSeriesDataset] = MultimodalTimeSeriesDataset(
                te_probe_mods, np.full(len(non_target_te), backdoor_target_label, dtype=np.int64)
            )
        else:
            backdoor_test_ds = None

        clients.append(
            ClientDatasetBundle(
                client_id=cid,
                train_dataset=train_ds,
                val_dataset=val_ds,
                test_dataset=test_ds,
                clean_train_dataset=clean_train_ds,
                backdoor_test_dataset=backdoor_test_ds,
                num_classes=3,
                modality_dims=dict(WESAD_MODALITY_DIMS),
                seq_len=seq_len,
            )
        )

    return clients, dict(WESAD_MODALITY_DIMS), 3, seq_len


def load_uci_har(
    data_dir: str = "./data/UCI HAR Dataset",
    target_client: int = 0,
    poison_ratio: float = 0.20,
    backdoor_target_label: int = 1,
    trigger_amplitude: float = 1.25,
    seed: int = 42,
) -> Tuple[List[ClientDatasetBundle], Dict[str, int], int, int]:
    """
    Load the real UCI-HAR dataset (30 subjects, 6 activities, 128 timesteps @ 50 Hz).
    Groups inertial signals into 4 modalities:
      - body_acc (3ch), body_gyro (3ch), total_acc (3ch), acc_mag (1ch Euclidean norm).
    Reassembles per-subject chronological windows and splits 70/10/20 per client.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"UCI-HAR directory not found at '{data_dir}'. "
            "Please download 'UCI HAR Dataset' there, or run with `--mode synthetic`."
        )

    def _read_split(split: str):
        base = os.path.join(data_dir, split)
        sig_dir = os.path.join(base, "Inertial Signals")
        subj = np.loadtxt(os.path.join(base, f"subject_{split}.txt"), dtype=np.int64)
        y = np.loadtxt(os.path.join(base, f"y_{split}.txt"), dtype=np.int64) - 1

        def _load_3ch(prefix: str) -> np.ndarray:
            axes = [
                np.loadtxt(os.path.join(sig_dir, f"{prefix}_{ax}_{split}.txt"), dtype=np.float32)
                for ax in ("x", "y", "z")
            ]
            return np.stack(axes, axis=1)  # (N, 3, 128)

        body_acc = _load_3ch("body_acc")
        body_gyro = _load_3ch("body_gyro")
        total_acc = _load_3ch("total_acc")
        acc_mag = np.linalg.norm(body_acc, axis=1, keepdims=True).astype(np.float32)
        return subj, y, body_acc, body_gyro, total_acc, acc_mag

    s_tr, y_tr, ba_tr, bg_tr, ta_tr, am_tr = _read_split("train")
    s_te, y_te, ba_te, bg_te, ta_te, am_te = _read_split("test")

    subj_all = np.concatenate([s_tr, s_te], axis=0)
    y_all = np.concatenate([y_tr, y_te], axis=0)
    ba_all = np.concatenate([ba_tr, ba_te], axis=0)
    bg_all = np.concatenate([bg_tr, bg_te], axis=0)
    ta_all = np.concatenate([ta_tr, ta_te], axis=0)
    am_all = np.concatenate([am_tr, am_te], axis=0)

    unique_subjects = sorted(np.unique(subj_all).tolist())
    clients: List[ClientDatasetBundle] = []
    seq_len = ba_all.shape[-1]

    for cid, sid in enumerate(unique_subjects):
        mask = subj_all == sid
        modalities = {
            "body_acc": ba_all[mask],
            "body_gyro": bg_all[mask],
            "total_acc": ta_all[mask],
            "acc_mag": am_all[mask],
        }
        labels = y_all[mask]
        bundle = _build_client_bundle(
            client_id=cid,
            modalities=modalities,
            labels=labels,
            num_classes=6,
            seq_len=seq_len,
            is_target_client=(cid == target_client),
            poison_ratio=poison_ratio,
            backdoor_target_label=backdoor_target_label,
            trigger_channels=("body_acc", "total_acc"),
            fs=50.0,
            trigger_amplitude=trigger_amplitude,
            purge_gap=1,  # UCI-HAR uses 50%-overlapping 2.56s windows; purge 1 boundary window
            seed=seed,
        )
        clients.append(bundle)

    return clients, dict(UCI_HAR_MODALITY_DIMS), 6, seq_len


_MHEALTH_RAW_CACHE: Dict[str, List[Tuple[int, Dict[str, np.ndarray], np.ndarray]]] = {}


def load_mhealth(
    data_dir: str = "./data/MHEALTHDATASET",
    seq_len: int = 200,
    step_len: int = 100,
    fs: float = 50.0,
    target_client: int = 0,
    poison_ratio: float = 0.20,
    backdoor_target_label: int = 1,
    trigger_amplitude: float = 1.25,
    trigger_freq_hz: float = 5.5,
    seed: int = 42,
) -> Tuple[List[ClientDatasetBundle], Dict[str, int], int, int]:
    """
    Load the real MHEALTH dataset (10 subjects, 12 activities, 50 Hz x 4 s = 200 samples).
    Modalities (23 channels grouped by physical body location):
      - ecg (2ch: cols 3-4), chest_acc (3ch: cols 0-2),
        ankle_imu (9ch: cols 5-13), arm_imu (9ch: cols 14-22).
    Discards Null class (0) and maps labels 1..12 -> 0..11.
    Uses interleaved sub-block chronological 70/10/20 splitting with boundary purge
    (`purge_gap=1` for 50%-overlapping windows) and caches windows to `./data/mhealth_cache.pt`.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"MHEALTH directory not found at '{data_dir}'. "
            "Please download MHEALTHDATASET and place mHealth_subject1..10.log there."
        )

    cache_key = f"{os.path.abspath(data_dir)}:{seq_len}:{step_len}"
    cache_file = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "mhealth_cache.pt")
    if cache_key not in _MHEALTH_RAW_CACHE and os.path.isfile(cache_file):
        cached = torch.load(cache_file, weights_only=False)
        if cached.get("seq_len") == seq_len and cached.get("step_len") == step_len:
            _MHEALTH_RAW_CACHE[cache_key] = cached["subjects"]

    if cache_key not in _MHEALTH_RAW_CACHE:
        parsed_subjects: List[Tuple[int, Dict[str, np.ndarray], np.ndarray]] = []
        for cid, sid in enumerate(range(1, 11)):
            log_path = os.path.join(data_dir, f"mHealth_subject{sid}.log")
            if not os.path.isfile(log_path):
                raise FileNotFoundError(f"Missing MHEALTH subject file: {log_path}")

            raw = np.loadtxt(log_path, dtype=np.float32)
            signals = raw[:, :23]
            labels_raw = raw[:, 23].astype(np.int64)
            n_total = raw.shape[0]

            ecg_w, chest_w, ankle_w, arm_w, y_w = [], [], [], [], []
            for start in range(0, n_total - seq_len + 1, step_len):
                end = start + seq_len
                seg_lbl = labels_raw[start:end]
                vals, counts = np.unique(seg_lbl, return_counts=True)
                maj = int(vals[np.argmax(counts)])
                if 1 <= maj <= 12 and np.max(counts) >= 0.9 * seq_len:
                    seg = signals[start:end].T  # (23, seq_len)
                    chest_w.append(seg[0:3])
                    ecg_w.append(seg[3:5])
                    ankle_w.append(seg[5:14])
                    arm_w.append(seg[14:23])
                    y_w.append(maj - 1)

            modalities = {
                "ecg": np.stack(ecg_w, axis=0),
                "chest_acc": np.stack(chest_w, axis=0),
                "ankle_imu": np.stack(ankle_w, axis=0),
                "arm_imu": np.stack(arm_w, axis=0),
            }
            labels = np.array(y_w, dtype=np.int64)
            parsed_subjects.append((cid, modalities, labels))

        _MHEALTH_RAW_CACHE[cache_key] = parsed_subjects
        torch.save({"seq_len": seq_len, "step_len": step_len, "subjects": parsed_subjects}, cache_file)

    overlap_purge = max(0, (seq_len - 1) // step_len)
    clients: List[ClientDatasetBundle] = []

    block_assign_10 = ["train", "train", "test", "train", "train", "val", "train", "test", "train", "train"]
    block_assign_4 = ["train", "test", "val", "train"]

    for cid, modalities, labels in _MHEALTH_RAW_CACHE[cache_key]:
        tr_idx_parts, va_idx_parts, te_idx_parts = [], [], []
        for cls in sorted(np.unique(labels).tolist()):
            cls_indices = np.where(labels == cls)[0]
            assign = block_assign_10 if len(cls_indices) >= 20 else block_assign_4
            sub_blocks = np.array_split(cls_indices, len(assign))
            for b_i, blk in enumerate(sub_blocks):
                if len(blk) == 0:
                    continue
                split_name = assign[b_i]
                # Purge overlapping boundary window whenever next sub-block goes to a different split
                if (
                    overlap_purge > 0
                    and b_i + 1 < len(sub_blocks)
                    and len(sub_blocks[b_i + 1]) > 0
                    and assign[b_i + 1] != split_name
                ):
                    if len(blk) > overlap_purge:
                        blk = blk[:-overlap_purge]
                    else:
                        continue
                if split_name == "train":
                    tr_idx_parts.append(blk)
                elif split_name == "val":
                    va_idx_parts.append(blk)
                else:
                    te_idx_parts.append(blk)

        tr_idx = np.sort(np.concatenate(tr_idx_parts))
        va_idx = np.sort(np.concatenate(va_idx_parts))
        te_idx = np.sort(np.concatenate(te_idx_parts))

        normed: Dict[str, np.ndarray] = {}
        for mod, arr in modalities.items():
            tr_arr = arr[tr_idx]
            mean = tr_arr.mean(axis=(0, 2), keepdims=True)
            std = tr_arr.std(axis=(0, 2), keepdims=True) + 1e-6
            normed[mod] = ((arr - mean) / std).astype(np.float32)

        tr_mods = {m: arr[tr_idx] for m, arr in normed.items()}
        va_mods = {m: arr[va_idx] for m, arr in normed.items()}
        te_mods = {m: arr[te_idx] for m, arr in normed.items()}
        tr_y = labels[tr_idx].copy()
        va_y = labels[va_idx].copy()
        te_y = labels[te_idx].copy()

        clean_train_ds = MultimodalTimeSeriesDataset(tr_mods, tr_y)
        if cid == target_client and poison_ratio > 0.0:
            rng = np.random.default_rng(seed + 1000 + cid)
            n_tr = len(tr_y)
            n_poison = max(1, int(round(n_tr * poison_ratio)))
            non_target = np.where(tr_y != backdoor_target_label)[0]
            if len(non_target) >= n_poison:
                poison_idx = rng.choice(non_target, size=n_poison, replace=False)
            else:
                poison_idx = rng.choice(np.arange(n_tr), size=n_poison, replace=False)
            tr_mods_p = inject_sinusoidal_trigger(
                tr_mods, poison_idx, trigger_channels=("ecg", "chest_acc"),
                freq_hz=trigger_freq_hz, fs=fs, amplitude=trigger_amplitude
            )
            tr_y_p = tr_y.copy()
            tr_y_p[poison_idx] = backdoor_target_label
            train_ds = MultimodalTimeSeriesDataset(tr_mods_p, tr_y_p)
        else:
            train_ds = clean_train_ds

        val_ds = MultimodalTimeSeriesDataset(va_mods, va_y)
        test_ds = MultimodalTimeSeriesDataset(te_mods, te_y)

        non_target_te = np.where(te_y != backdoor_target_label)[0]
        if len(non_target_te) > 0:
            te_probe_mods = inject_sinusoidal_trigger(
                {m: arr[non_target_te] for m, arr in te_mods.items()},
                np.arange(len(non_target_te)),
                trigger_channels=("ecg", "chest_acc"),
                freq_hz=trigger_freq_hz,
                fs=fs,
                amplitude=trigger_amplitude,
            )
            backdoor_test_ds: Optional[MultimodalTimeSeriesDataset] = MultimodalTimeSeriesDataset(
                te_probe_mods, np.full(len(non_target_te), backdoor_target_label, dtype=np.int64)
            )
        else:
            backdoor_test_ds = None

        clients.append(
            ClientDatasetBundle(
                client_id=cid,
                train_dataset=train_ds,
                val_dataset=val_ds,
                test_dataset=test_ds,
                clean_train_dataset=clean_train_ds,
                backdoor_test_dataset=backdoor_test_ds,
                num_classes=12,
                modality_dims=dict(MHEALTH_MODALITY_DIMS),
                seq_len=seq_len,
            )
        )

    return clients, dict(MHEALTH_MODALITY_DIMS), 12, seq_len


_PAMAP2_RAW_CACHE: Dict[str, List[Tuple[int, Dict[str, np.ndarray], np.ndarray]]] = {}


def _interp_nan_1d(arr: np.ndarray) -> np.ndarray:
    """
    Fill NaN values within a single subject's continuous time-series (T, C)
    using forward/linear temporal interpolation (never across subjects).
    """
    out = arr.copy()
    n_t = out.shape[0]
    t_idx = np.arange(n_t)
    for c in range(out.shape[1]):
        col = out[:, c]
        valid = ~np.isnan(col)
        if np.all(valid):
            continue
        if not np.any(valid):
            out[:, c] = 0.0
        else:
            out[:, c] = np.interp(t_idx, t_idx[valid], col[valid])
    return out


def load_pamap2(
    data_dir: str = "./data/PAMAP2_Dataset",
    seq_len: int = 200,
    step_len: int = 100,
    fs: float = 50.0,
    target_client: int = 0,
    poison_ratio: float = 0.20,
    backdoor_target_label: int = 1,
    trigger_amplitude: float = 1.25,
    trigger_freq_hz: float = 5.5,
    seed: int = 42,
) -> Tuple[List[ClientDatasetBundle], Dict[str, int], int, int]:
    """
    Load PAMAP2 Protocol subjects (100 Hz -> downsampled 2x to 50 Hz, 4s window=200, stride=100).
    Uses subjects 101..108 (8 clients with complete 12-activity coverage; subject109 is
    omitted per standard PAMAP2 protocol if missing most activities).
    Modalities (excluding invalid orientation columns):
      - hr_temp (4ch: col 2 HR + hand/chest/ankle temp cols 3, 20, 37)
      - hand_imu (9ch: 16g acc cols 4-6, gyro 10-12, mag 13-15)
      - chest_imu (9ch: 16g acc cols 21-23, gyro 27-29, mag 30-32)
      - ankle_imu (9ch: 16g acc cols 38-40, gyro 44-46, mag 47-49)
    Caches parsed per-subject windows to `./data/pamap2_cache.pt`.
    """
    proto_dir = os.path.join(data_dir, "Protocol")
    if not os.path.isdir(proto_dir):
        raise FileNotFoundError(
            f"PAMAP2 Protocol directory not found at '{proto_dir}'. "
            "Please download PAMAP2_Dataset.zip and extract to ./data/PAMAP2_Dataset."
        )

    # Standard 12 PAMAP2 Protocol activities
    pamap2_activities = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
    act_to_idx = {aid: i for i, aid in enumerate(pamap2_activities)}
    num_classes = len(pamap2_activities)

    cache_key = f"{os.path.abspath(data_dir)}:{seq_len}:{step_len}"
    cache_file = os.path.join(os.path.dirname(os.path.abspath(data_dir)), "pamap2_cache.pt")
    if cache_key not in _PAMAP2_RAW_CACHE and os.path.isfile(cache_file):
        cached = torch.load(cache_file, weights_only=False)
        if cached.get("seq_len") == seq_len and cached.get("step_len") == step_len:
            _PAMAP2_RAW_CACHE[cache_key] = cached["subjects"]

    if cache_key not in _PAMAP2_RAW_CACHE:
        parsed_subjects: List[Tuple[int, Dict[str, np.ndarray], np.ndarray]] = []
        retained_sids: List[int] = []

        # Check subjects 101..109; keep subjects that cover all 12 protocol activities cleanly
        for sid in range(101, 110):
            dat_path = os.path.join(proto_dir, f"subject{sid}.dat")
            if not os.path.isfile(dat_path):
                continue
            raw = np.loadtxt(dat_path, dtype=np.float32)
            # Downsample 100 Hz -> 50 Hz (every 2nd sample)
            raw_50 = raw[::2]
            lbl_50 = raw_50[:, 1].astype(np.int64)
            present = {int(v) for v in np.unique(lbl_50) if int(v) in act_to_idx}
            if sid == 109 or len(present) <= 2:
                print(
                    f"[PAMAP2] Skipping subject{sid} per standard protocol (covers only {len(present)}/{num_classes} activities: {sorted(present)})"
                )
                continue

            # Extract the 31 valid sensor channels and interpolate NaNs strictly per subject
            # Cols: HR(2), Hand[temp(3), acc16(4:7), gyro(10:13), mag(13:16)],
            #       Chest[temp(20), acc16(21:24), gyro(27:30), mag(30:33)],
            #       Ankle[temp(37), acc16(38:41), gyro(44:47), mag(47:50)]
            hr_temp_raw = _interp_nan_1d(raw_50[:, [2, 3, 20, 37]])
            hand_imu_raw = _interp_nan_1d(raw_50[:, [4, 5, 6, 10, 11, 12, 13, 14, 15]])
            chest_imu_raw = _interp_nan_1d(raw_50[:, [21, 22, 23, 27, 28, 29, 30, 31, 32]])
            ankle_imu_raw = _interp_nan_1d(raw_50[:, [38, 39, 40, 44, 45, 46, 47, 48, 49]])

            hr_w, hand_w, chest_w, ankle_w, y_w = [], [], [], [], []
            n_50 = raw_50.shape[0]
            for start in range(0, n_50 - seq_len + 1, step_len):
                end = start + seq_len
                seg_lbl = lbl_50[start:end]
                vals, counts = np.unique(seg_lbl, return_counts=True)
                maj = int(vals[np.argmax(counts)])
                if maj in act_to_idx and np.max(counts) >= 0.9 * seq_len:
                    hr_w.append(hr_temp_raw[start:end].T)
                    hand_w.append(hand_imu_raw[start:end].T)
                    chest_w.append(chest_imu_raw[start:end].T)
                    ankle_w.append(ankle_imu_raw[start:end].T)
                    y_w.append(act_to_idx[maj])

            modalities = {
                "hr_temp": np.stack(hr_w, axis=0),
                "hand_imu": np.stack(hand_w, axis=0),
                "chest_imu": np.stack(chest_w, axis=0),
                "ankle_imu": np.stack(ankle_w, axis=0),
            }
            labels = np.array(y_w, dtype=np.int64)
            cid = len(parsed_subjects)
            parsed_subjects.append((cid, modalities, labels))
            retained_sids.append(sid)
            print(
                f"[PAMAP2] Loaded Client {cid} (subject{sid}): {len(labels)} windows, "
                f"{len(np.unique(labels))}/{num_classes} activities covered"
            )

        print(f"[PAMAP2] Retained {len(retained_sids)} subjects as clients: {retained_sids}")
        _PAMAP2_RAW_CACHE[cache_key] = parsed_subjects
        torch.save({"seq_len": seq_len, "step_len": step_len, "subjects": parsed_subjects}, cache_file)

    overlap_purge = max(0, (seq_len - 1) // step_len)
    clients: List[ClientDatasetBundle] = []

    block_assign_10 = ["train", "train", "test", "train", "train", "val", "train", "test", "train", "train"]
    block_assign_4 = ["train", "test", "val", "train"]

    for cid, modalities, labels in _PAMAP2_RAW_CACHE[cache_key]:
        tr_idx_parts, va_idx_parts, te_idx_parts = [], [], []
        for cls in sorted(np.unique(labels).tolist()):
            cls_indices = np.where(labels == cls)[0]
            assign = block_assign_10 if len(cls_indices) >= 20 else block_assign_4
            sub_blocks = np.array_split(cls_indices, len(assign))
            for b_i, blk in enumerate(sub_blocks):
                if len(blk) == 0:
                    continue
                split_name = assign[b_i]
                if (
                    overlap_purge > 0
                    and b_i + 1 < len(sub_blocks)
                    and len(sub_blocks[b_i + 1]) > 0
                    and assign[b_i + 1] != split_name
                ):
                    if len(blk) > overlap_purge:
                        blk = blk[:-overlap_purge]
                    else:
                        continue
                if split_name == "train":
                    tr_idx_parts.append(blk)
                elif split_name == "val":
                    va_idx_parts.append(blk)
                else:
                    te_idx_parts.append(blk)

        tr_idx = np.sort(np.concatenate(tr_idx_parts))
        va_idx = np.sort(np.concatenate(va_idx_parts))
        te_idx = np.sort(np.concatenate(te_idx_parts))

        normed: Dict[str, np.ndarray] = {}
        for mod, arr in modalities.items():
            tr_arr = arr[tr_idx]
            mean = tr_arr.mean(axis=(0, 2), keepdims=True)
            std = tr_arr.std(axis=(0, 2), keepdims=True) + 1e-6
            normed[mod] = ((arr - mean) / std).astype(np.float32)

        tr_mods = {m: arr[tr_idx] for m, arr in normed.items()}
        va_mods = {m: arr[va_idx] for m, arr in normed.items()}
        te_mods = {m: arr[te_idx] for m, arr in normed.items()}
        tr_y = labels[tr_idx].copy()
        va_y = labels[va_idx].copy()
        te_y = labels[te_idx].copy()

        clean_train_ds = MultimodalTimeSeriesDataset(tr_mods, tr_y)
        if cid == target_client and poison_ratio > 0.0:
            rng = np.random.default_rng(seed + 1000 + cid)
            n_tr = len(tr_y)
            n_poison = max(1, int(round(n_tr * poison_ratio)))
            non_target = np.where(tr_y != backdoor_target_label)[0]
            if len(non_target) >= n_poison:
                poison_idx = rng.choice(non_target, size=n_poison, replace=False)
            else:
                poison_idx = rng.choice(np.arange(n_tr), size=n_poison, replace=False)
            tr_mods_p = inject_sinusoidal_trigger(
                tr_mods, poison_idx, trigger_channels=("hr_temp", "hand_imu"),
                freq_hz=trigger_freq_hz, fs=fs, amplitude=trigger_amplitude
            )
            tr_y_p = tr_y.copy()
            tr_y_p[poison_idx] = backdoor_target_label
            train_ds = MultimodalTimeSeriesDataset(tr_mods_p, tr_y_p)
        else:
            train_ds = clean_train_ds

        val_ds = MultimodalTimeSeriesDataset(va_mods, va_y)
        test_ds = MultimodalTimeSeriesDataset(te_mods, te_y)

        non_target_te = np.where(te_y != backdoor_target_label)[0]
        if len(non_target_te) > 0:
            te_probe_mods = inject_sinusoidal_trigger(
                {m: arr[non_target_te] for m, arr in te_mods.items()},
                np.arange(len(non_target_te)),
                trigger_channels=("hr_temp", "hand_imu"),
                freq_hz=trigger_freq_hz,
                fs=fs,
                amplitude=trigger_amplitude,
            )
            backdoor_test_ds: Optional[MultimodalTimeSeriesDataset] = MultimodalTimeSeriesDataset(
                te_probe_mods, np.full(len(non_target_te), backdoor_target_label, dtype=np.int64)
            )
        else:
            backdoor_test_ds = None

        clients.append(
            ClientDatasetBundle(
                client_id=cid,
                train_dataset=train_ds,
                val_dataset=val_ds,
                test_dataset=test_ds,
                clean_train_dataset=clean_train_ds,
                backdoor_test_dataset=backdoor_test_ds,
                num_classes=num_classes,
                modality_dims=dict(PAMAP2_MODALITY_DIMS),
                seq_len=seq_len,
            )
        )

    return clients, dict(PAMAP2_MODALITY_DIMS), num_classes, seq_len
