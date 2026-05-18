"""Deterministic feature -> 128-d motion embedding (no ML training)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection

from motion.features import MAX_FEATURE_DIM

EMBEDDING_DIM = 256
_MODEL_DIR = Path(__file__).resolve().parent / "_cache"
_SCALER_MEAN_PATH = _MODEL_DIR / "scaler_mean.npy"
_SCALER_SCALE_PATH = _MODEL_DIR / "scaler_scale.npy"
_PROJECTION_SEED = 42


def _fixed_projection_sklearn() -> GaussianRandomProjection:
    """Deterministic (64, 128) random projection via sklearn."""
    return GaussianRandomProjection(
        n_components=EMBEDDING_DIM,
        random_state=_PROJECTION_SEED,
    )


class MotionEmbedder:
    """StandardScaler (fit on seeds) + fixed Gaussian random projection."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self._projector = _fixed_projection_sklearn()
        # Initialize projector with dummy fit to set components_
        self._projector.fit(np.zeros((1, MAX_FEATURE_DIM)))
        self._scaler: Optional[StandardScaler] = None
        self._load_cache()

    def _load_cache(self) -> None:
        if _SCALER_MEAN_PATH.exists() and _SCALER_SCALE_PATH.exists():
            self._scaler = StandardScaler()
            self._scaler.mean_ = np.load(_SCALER_MEAN_PATH)
            self._scaler.scale_ = np.load(_SCALER_SCALE_PATH)
            self._scaler.n_features_in_ = int(self._scaler.mean_.shape[0])

    def _save_scaler(self, scaler: StandardScaler) -> None:
        _MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.save(_SCALER_MEAN_PATH, scaler.mean_)
        np.save(_SCALER_SCALE_PATH, scaler.scale_)
        self._scaler = scaler

    def fit(self, feature_matrix: np.ndarray) -> None:
        """Fit feature scaler on seed catalog (projection stays fixed)."""
        features = np.asarray(feature_matrix, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError("feature_matrix must be 2-D")
        scaler = StandardScaler()
        scaler.fit(features)
        self._save_scaler(scaler)

    def _prepare_features(self, features: np.ndarray) -> np.ndarray:
        vec = np.asarray(features, dtype=np.float32).reshape(-1)
        out = np.zeros(MAX_FEATURE_DIM, dtype=np.float32)
        n = min(vec.size, MAX_FEATURE_DIM)
        out[:n] = vec[:n]
        if self._scaler is not None:
            return self._scaler.transform(out.reshape(1, -1)).ravel().astype(np.float32)
        return out

    def embed(self, features: np.ndarray, state: Optional[dict[str, float]] = None) -> np.ndarray:
        """L2-normalized 128-d vector; identical input -> identical output."""
        scaled = self._prepare_features(features)
        # sklearn transform expects (n_samples, n_features)
        projected = self._projector.transform(scaled.reshape(1, -1)).ravel().astype(np.float32)

        if state:
            # Inject structured physics state into the embedding (first 6 dims)
            state_vec = np.array([
                state.get("energy", 0),
                state.get("variance", 0),
                state.get("rhythm", 0),
                state.get("entropy", 0),
                state.get("damping", 0),
                state.get("stability", 0),
                state.get("expansion", 0),
                state.get("spin", 0)
            ], dtype=np.float32)
            
            # Mix projection and state (e.g., 60% projection, 40% direct state)
            projected[:8] = projected[:8] * 0.6 + state_vec * 0.4

            # Add small differentiator (deterministic noise) to prevent score collapse
            # Use sum of state values as a lightweight 'fingerprint' seed
            fingerprint = sum(state.values())
            rng = np.random.default_rng(int(fingerprint * 1000000) % (2**32))
            diff_noise = rng.standard_normal(EMBEDDING_DIM).astype(np.float32) * 0.005
            projected += diff_noise

        return self._normalize(projected)

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        out = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        n = min(vector.size, EMBEDDING_DIM)
        out[:n] = vector[:n]
        norm = float(np.linalg.norm(out))
        if norm < 1e-8:
            return out
        return (out / (norm + 1e-8)).astype(np.float32)


_embedder: Optional[MotionEmbedder] = None


def get_embedder() -> MotionEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = MotionEmbedder()
    return _embedder


def fit_embedder(feature_matrix: np.ndarray) -> MotionEmbedder:
    embedder = get_embedder()
    embedder.fit(feature_matrix)
    return embedder


def embed_features(features: np.ndarray, state: Optional[dict[str, float]] = None) -> np.ndarray:
    return get_embedder().embed(features, state)
