"""Numerical parity metrics and Apple Silicon memory measurement helpers."""

from __future__ import annotations

import ctypes
import dataclasses
import resource
from typing import Any

import numpy as np


@dataclasses.dataclass(frozen=True)
class ParityMetrics:
    shape: list[int]
    max_abs_err: float
    mean_abs_err: float
    rmse: float
    rel_l2_err: float
    cosine_sim: float
    nan_count: int
    inf_count: int
    ref_stats: dict[str, float]
    test_stats: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compute_parity_metrics(ref: np.ndarray, test: np.ndarray) -> ParityMetrics:
    """Computes comprehensive numerical parity and distribution metrics."""
    r = np.asarray(ref, dtype=np.float64)
    t = np.asarray(test, dtype=np.float64)
    if r.shape != t.shape:
        raise ValueError(f"Shape mismatch: ref={r.shape} vs test={t.shape}")

    nan_count = int(np.isnan(t).sum())
    inf_count = int(np.isinf(t).sum())
    diff = t - r
    abs_diff = np.abs(diff)

    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    mean_abs = float(np.mean(abs_diff)) if abs_diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0

    r_norm = float(np.linalg.norm(r.ravel()))
    t_norm = float(np.linalg.norm(t.ravel()))
    diff_norm = float(np.linalg.norm(diff.ravel()))
    rel_l2 = diff_norm / (r_norm + 1e-12)
    denom = r_norm * t_norm
    cosine = float(np.dot(r.ravel(), t.ravel()) / denom) if denom > 1e-24 else (1.0 if diff_norm < 1e-12 else 0.0)

    def _stats(arr: np.ndarray) -> dict[str, float]:
        if arr.size == 0:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "l2_norm": 0.0}
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "l2_norm": float(np.linalg.norm(arr.ravel())),
        }

    return ParityMetrics(
        shape=list(r.shape),
        max_abs_err=max_abs,
        mean_abs_err=mean_abs,
        rmse=rmse,
        rel_l2_err=rel_l2,
        cosine_sim=cosine,
        nan_count=nan_count,
        inf_count=inf_count,
        ref_stats=_stats(r),
        test_stats=_stats(t),
    )


def compute_routing_agreement(
    ref_ids: np.ndarray,
    test_ids: np.ndarray,
    ref_weights: np.ndarray,
    test_weights: np.ndarray,
) -> dict[str, Any]:
    """Compares top-k expert routing IDs (ordered and unordered set) and routing weights.

    Validates exact matching shapes across all four arrays, finite routing weights,
    and non-negative unique integer expert indices per token so broadcasting or NaN
    values can never silently produce bogus agreement metrics.
    """
    r_ids_raw = np.asarray(ref_ids)
    t_ids_raw = np.asarray(test_ids)
    r_w_raw = np.asarray(ref_weights, dtype=np.float64)
    t_w_raw = np.asarray(test_weights, dtype=np.float64)

    if r_ids_raw.ndim < 1:
        raise ValueError(f"ref_ids must have at least 1 dimension, got shape {r_ids_raw.shape}.")
    if not (r_ids_raw.shape == t_ids_raw.shape == r_w_raw.shape == t_w_raw.shape):
        raise ValueError(
            "Routing arrays must have identical shapes, got "
            f"ref_ids={r_ids_raw.shape}, test_ids={t_ids_raw.shape}, "
            f"ref_weights={r_w_raw.shape}, test_weights={t_w_raw.shape}."
        )
    if r_ids_raw.shape[-1] <= 0:
        raise ValueError(f"Routing top_k dimension must be positive, got shape {r_ids_raw.shape}.")
    if not (np.issubdtype(r_ids_raw.dtype, np.integer) and np.issubdtype(t_ids_raw.dtype, np.integer)):
        raise ValueError(
            f"Routing indices must have integer dtype, got ref_ids={r_ids_raw.dtype}, test_ids={t_ids_raw.dtype}."
        )
    if not (np.all(np.isfinite(r_w_raw)) and np.all(np.isfinite(t_w_raw))):
        raise ValueError("Routing weights must be finite (no NaN or Inf values).")

    k = int(r_ids_raw.shape[-1])
    r_ids = r_ids_raw.reshape(-1, k)
    t_ids = t_ids_raw.reshape(-1, k)
    r_w = r_w_raw.reshape(-1, k)
    t_w = t_w_raw.reshape(-1, k)

    n_tok = int(r_ids.shape[0])
    if n_tok > 0 and (np.any(r_ids < 0) or np.any(t_ids < 0)):
        raise ValueError("Routing expert indices must be non-negative.")
    for i in range(n_tok):
        if len(set(r_ids[i].tolist())) != k or len(set(t_ids[i].tolist())) != k:
            raise ValueError(f"Duplicate expert indices found within top-{k} routing at token {i}.")

    exact_ordered = int(np.sum(np.all(r_ids == t_ids, axis=-1)))
    exact_set = sum(1 for i in range(n_tok) if set(r_ids[i].tolist()) == set(t_ids[i].tolist()))
    slot_overlap = (
        float(np.mean([len(set(r_ids[i].tolist()) & set(t_ids[i].tolist())) / k for i in range(n_tok)]))
        if n_tok
        else 1.0
    )

    # Compare weights aligned by expert ID so tie-order differences don't mask weight parity.
    max_weight_err_aligned = 0.0
    for i in range(n_tok):
        rmap = {int(e): float(w) for e, w in zip(r_ids[i], r_w[i])}
        tmap = {int(e): float(w) for e, w in zip(t_ids[i], t_w[i])}
        for e in set(rmap) | set(tmap):
            max_weight_err_aligned = max(max_weight_err_aligned, abs(rmap.get(e, 0.0) - tmap.get(e, 0.0)))

    return {
        "num_tokens": n_tok,
        "top_k": k,
        "exact_ordered_match_rate": exact_ordered / n_tok if n_tok else 1.0,
        "exact_set_match_rate": exact_set / n_tok if n_tok else 1.0,
        "mean_expert_overlap": slot_overlap,
        "max_weight_abs_err_ordered": float(np.max(np.abs(t_w - r_w))) if r_w.size else 0.0,
        "max_weight_abs_err_aligned": max_weight_err_aligned,
        "ref_weight_sum_min": float(np.min(np.sum(r_w, axis=-1))) if n_tok else 0.0,
        "ref_weight_sum_max": float(np.max(np.sum(r_w, axis=-1))) if n_tok else 0.0,
        "test_weight_sum_min": float(np.min(np.sum(t_w, axis=-1))) if n_tok else 0.0,
        "test_weight_sum_max": float(np.max(np.sum(t_w, axis=-1))) if n_tok else 0.0,
    }


def get_macos_memory_snapshot() -> dict[str, float]:
    """Returns both host peak RSS (ru_maxrss) and macOS phys_footprint (unified memory accounting).

    On macOS Apple Silicon, `ru_maxrss` tracks peak host resident memory, whereas Mach
    `task_vm_info.phys_footprint` includes dirty anonymous pages and IOSurface/Metal GPU
    buffers charged to the process (matching Activity Monitor / Xcode memory footprint).
    """
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    phys_footprint_gb = -1.0
    resident_gb = -1.0
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        mach_task_self = libc.mach_task_self
        mach_task_self.restype = ctypes.c_uint32

        TASK_VM_INFO = 22
        TASK_VM_INFO_COUNT = 87  # conservative upper bound (task_vm_info_data_t in natural_t words)

        class TaskVmInfo(ctypes.Structure):
            _fields_ = [
                ("virtual_size", ctypes.c_uint64),
                ("region_count", ctypes.c_int32),
                ("page_size", ctypes.c_int32),
                ("resident_size", ctypes.c_uint64),
                ("resident_size_peak", ctypes.c_uint64),
                ("device", ctypes.c_uint64),
                ("device_peak", ctypes.c_uint64),
                ("internal", ctypes.c_uint64),
                ("internal_peak", ctypes.c_uint64),
                ("external", ctypes.c_uint64),
                ("external_peak", ctypes.c_uint64),
                ("reusable", ctypes.c_uint64),
                ("reusable_peak", ctypes.c_uint64),
                ("purgeable_volatile_pmap", ctypes.c_uint64),
                ("purgeable_volatile_resident", ctypes.c_uint64),
                ("purgeable_volatile_virtual", ctypes.c_uint64),
                ("compressed", ctypes.c_uint64),
                ("compressed_peak", ctypes.c_uint64),
                ("compressed_lifetime", ctypes.c_uint64),
                ("phys_footprint", ctypes.c_uint64),
                ("_pad", ctypes.c_uint64 * 32),
            ]

        info = TaskVmInfo()
        count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
        kr = libc.task_info(mach_task_self(), TASK_VM_INFO, ctypes.byref(info), ctypes.byref(count))
        if kr == 0:
            phys_footprint_gb = info.phys_footprint / (1024**3)
            resident_gb = info.resident_size / (1024**3)
    except Exception:
        pass

    return {
        "peak_host_rss_gb": round(rss_gb, 4),
        "current_resident_gb": round(resident_gb, 4),
        "phys_footprint_gb": round(phys_footprint_gb, 4),
    }
