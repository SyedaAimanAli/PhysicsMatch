"""Frame extraction and motion estimation (Farneback with frame-diff fallback)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

# If a single Farneback pair exceeds this budget, use frame-diff for the whole clip.
FARNEBACK_PROBE_BUDGET_SEC = 0.12


@dataclass
class MotionEstimate:
    """Motion analysis result for one video clip."""

    method: str  # "farneback" | "frame_diff"
    motion_signal: np.ndarray  # shape (T,) — per-frame motion intensity in [0, 1]
    flow_fields: List[np.ndarray]  # each (H, W, 2), may be pseudo-flow for frame_diff
    magnitudes: np.ndarray  # alias of motion_signal for backward compatibility


def compute_farneback_flow(prev_gray: np.ndarray, next_gray: np.ndarray) -> np.ndarray:
    """Dense optical flow field (H, W, 2)."""
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def compute_frame_diff_flow(prev_gray: np.ndarray, next_gray: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Fast motion fallback: mean absolute difference + gradient-based pseudo flow.
    Returns (flow_field, intensity).
    """
    diff = cv2.absdiff(prev_gray, next_gray).astype(np.float32)
    intensity = float(np.mean(diff) / 255.0)

    gx = cv2.Sobel(diff, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(diff, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) + 1e-6
    scale = diff / mag
    flow = np.stack((gx * scale, gy * scale), axis=-1).astype(np.float32)
    return flow, intensity


def _flow_mean_magnitude(flow: np.ndarray) -> float:
    mag = np.linalg.norm(flow, axis=2)
    return float(np.mean(mag))


def _should_use_farneback(frame_pairs: Sequence[Tuple[np.ndarray, np.ndarray]]) -> bool:
    if not frame_pairs:
        return False
    prev_gray, next_gray = frame_pairs[0]
    t0 = time.perf_counter()
    compute_farneback_flow(prev_gray, next_gray)
    return (time.perf_counter() - t0) <= FARNEBACK_PROBE_BUDGET_SEC


def estimate_motion(
    frame_pairs: Iterable[Tuple[np.ndarray, np.ndarray]],
) -> MotionEstimate:
    """
    Estimate motion across consecutive grayscale frame pairs.

    Prefers Farneback optical flow; falls back to frame differencing when too slow.
    """
    pairs = list(frame_pairs)
    if not pairs:
        signal = np.zeros(1, dtype=np.float32)
        return MotionEstimate(
            method="frame_diff",
            motion_signal=signal,
            flow_fields=[],
            magnitudes=signal,
        )

    use_farneback = _should_use_farneback(pairs)
    flows: List[np.ndarray] = []
    intensities: List[float] = []

    if use_farneback:
        for prev_gray, next_gray in pairs:
            flow = compute_farneback_flow(prev_gray, next_gray)
            flows.append(flow)
            intensities.append(_flow_mean_magnitude(flow))
        method = "farneback"
    else:
        for prev_gray, next_gray in pairs:
            flow, intensity = compute_frame_diff_flow(prev_gray, next_gray)
            flows.append(flow)
            intensities.append(intensity)
        method = "frame_diff"

    signal = np.asarray(intensities, dtype=np.float32)
    return MotionEstimate(
        method=method,
        motion_signal=signal,
        flow_fields=flows,
        magnitudes=signal,
    )


def estimate_motion_from_video(path: str) -> MotionEstimate:
    """Load a video path and run motion estimation (uses utils.video_io)."""
    from utils.video_io import load_frame_pairs

    _, pairs = load_frame_pairs(path)
    return estimate_motion(pairs)


# Backward-compatible helpers used elsewhere in the project.
def flow_sequence(frame_pairs: Iterable[Tuple[np.ndarray, np.ndarray]]) -> List[np.ndarray]:
    return estimate_motion(frame_pairs).flow_fields


def flow_magnitude_series(flows: List[np.ndarray]) -> np.ndarray:
    if not flows:
        return np.zeros(1, dtype=np.float32)
    mags = [float(np.mean(np.linalg.norm(f, axis=2))) for f in flows]
    return np.asarray(mags, dtype=np.float32)
