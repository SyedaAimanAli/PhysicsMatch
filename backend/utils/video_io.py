"""Video loading: temp uploads, frame extraction, cleanup."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Generator, List, Optional, Tuple

import cv2
import numpy as np

# Tuned for <3s demo latency on typical laptop CPUs.
DEMO_MAX_FRAMES = 36
DEMO_TARGET_SIZE = (240, 135)
DEMO_STRIDE = 3


def save_upload_to_temp(data: bytes, suffix: str = ".mp4") -> Path:
    """Write upload bytes to a temp file (caller must cleanup_temp)."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="physicsmatch_")
    try:
        tmp.write(data)
        tmp.flush()
    finally:
        tmp.close()
    return Path(tmp.name)


def cleanup_temp(path: Optional[Path]) -> None:
    """Remove temporary upload file if it exists."""
    if path is None:
        return
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def iter_frames(
    source: str | Path,
    *,
    max_frames: int = DEMO_MAX_FRAMES,
    target_size: Tuple[int, int] = DEMO_TARGET_SIZE,
    stride: int = DEMO_STRIDE,
) -> Generator[np.ndarray, None, None]:
    """Yield resized BGR frames from a video file."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {source}")

    try:
        kept = 0
        index = 0
        while kept < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
                yield frame
                kept += 1
            index += 1
    finally:
        cap.release()


def extract_frames(source: str | Path) -> List[np.ndarray]:
    """Extract demo-sized frame list from a video path."""
    return list(iter_frames(source))


def load_frame_pairs(
    source: str | Path,
    *,
    max_frames: int = DEMO_MAX_FRAMES,
    target_size: Tuple[int, int] = DEMO_TARGET_SIZE,
    stride: int = DEMO_STRIDE,
) -> Tuple[List[np.ndarray], List[Tuple[np.ndarray, np.ndarray]]]:
    """BGR frames plus consecutive grayscale pairs for optical flow."""
    frames = list(
        iter_frames(
            source,
            max_frames=max_frames + 1,
            target_size=target_size,
            stride=stride,
        )
    )
    if len(frames) < 2:
        raise ValueError("Video must contain at least two readable frames")

    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    pairs = list(zip(gray[:-1], gray[1:]))
    return frames, pairs


def motion_stats_from_signal(signal: np.ndarray) -> dict[str, float]:
    """Rhythm / energy / stability axes for API descriptions."""
    if signal.size < 4:
        return {"rhythm": 0.5, "energy": 0.5, "stability": 0.5}

    centered = signal.astype(np.float64) - float(np.mean(signal))
    energy = float(np.clip(np.std(centered) * 4.0, 0.0, 1.0))

    spectrum = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(signal.size, d=1.0)
    if spectrum.size > 1:
        peak_idx = int(np.argmax(spectrum[1:]) + 1)
        rhythm = float(np.clip(float(freqs[peak_idx]) * 2.5, 0.0, 1.0))
        stability = float(np.clip(1.0 - np.std(spectrum) / (np.mean(spectrum) + 1e-6), 0.0, 1.0))
    else:
        rhythm, stability = 0.5, 0.5

    return {
        "rhythm": round(rhythm, 3),
        "energy": round(energy, 3),
        "stability": round(stability, 3),
    }


def physics_description(axes: dict[str, float]) -> str:
    """Short human-readable motion interpretation."""
    r = axes.get("rhythm", 0.5)
    e = axes.get("energy", 0.5)
    s = axes.get("stability", 0.5)
    hints = []
    if r > 0.7:
        hints.append("strong periodic rhythm")
    elif r < 0.4:
        hints.append("weak rhythm")
    if e > 0.7:
        hints.append("high kinetic energy")
    elif e < 0.4:
        hints.append("low energy motion")
    if s > 0.7:
        hints.append("stable oscillation")
    elif s < 0.4:
        hints.append("chaotic variability")
    if not hints:
        hints.append("balanced motion profile")
    return " · ".join(hints)
