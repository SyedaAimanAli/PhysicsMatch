"""Qdrant vector store for PhysicsMatch (Docker: http://localhost:6333)."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from motion.embedding import EMBEDDING_DIM, embed_features, fit_embedder
from motion.features import extract_physics_features
from motion.optical_flow import MotionEstimate

logger = logging.getLogger(__name__)

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "physics_motion")
VECTOR_SIZE = EMBEDDING_DIM  # 256
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

_client: Optional[QdrantClient] = None
_seeded = False

SEED_CLIPS: list[dict[str, Any]] = [
    {"clip_id": "pendulum", "name": "Pendulum swing", "domain": "mechanical", "waveType": "sine",
     "desc": "Periodic · low damping · bilateral symmetry", "axes": {"rhythm": 0.93, "energy": 0.44, "stability": 0.88}},
    {"clip_id": "heartbeat", "name": "Heartbeat ECG", "domain": "biological", "waveType": "ecg",
     "desc": "Periodic spike · cardiac cycle", "axes": {"rhythm": 0.96, "energy": 0.42, "stability": 0.85}},
    {"clip_id": "ocean", "name": "Ocean waves", "domain": "fluid", "waveType": "sine",
     "desc": "Low-freq surface oscillation · broad bandwidth", "axes": {"rhythm": 0.88, "energy": 0.58, "stability": 0.80}},
    {"clip_id": "traffic", "name": "Traffic flow", "domain": "social", "waveType": "slow",
     "desc": "Directional · density-driven flow · low periodicity", "axes": {"rhythm": 0.45, "energy": 0.60, "stability": 0.55}},
    {"clip_id": "guitar", "name": "Guitar string", "domain": "acoustic", "waveType": "decay",
     "desc": "Struck oscillation · exponential decay · high frequency", "axes": {"rhythm": 0.70, "energy": 0.95, "stability": 0.72}},
    {"clip_id": "twin_child_swing", "name": "Child on a swing", "domain": "mechanical", "waveType": "sine",
     "desc": "Gravitational pendulum · damped arc", "axes": {"rhythm": 0.91, "energy": 0.48, "stability": 0.90}},
    {"clip_id": "twin_metronome", "name": "Metronome", "domain": "acoustic", "waveType": "tri",
     "desc": "Isochronous · tempo reference", "axes": {"rhythm": 0.99, "energy": 0.40, "stability": 0.96}},
    {"clip_id": "twin_stadium_wave", "name": "Stadium wave", "domain": "social", "waveType": "sine",
     "desc": "Propagating social oscillation", "axes": {"rhythm": 0.85, "energy": 0.38, "stability": 0.78}},
    {"clip_id": "twin_river", "name": "River current", "domain": "fluid", "waveType": "slow",
     "desc": "Directional flow · laminar stream", "axes": {"rhythm": 0.40, "energy": 0.65, "stability": 0.60}},
    {"clip_id": "twin_bridge", "name": "Bridge vibration", "domain": "mechanical", "waveType": "decay",
     "desc": "Resonant structure · forced vibration", "axes": {"rhythm": 0.68, "energy": 0.90, "stability": 0.70}},
    {"clip_id": "twin_vocal_cord", "name": "Vocal cord", "domain": "biological", "waveType": "decay",
     "desc": "Tissue vibration · aerodynamic excitation", "axes": {"rhythm": 0.72, "energy": 0.88, "stability": 0.75}},
    {"clip_id": "twin_tuning_fork", "name": "Tuning fork", "domain": "acoustic", "waveType": "decay",
     "desc": "Struck resonator · pure tone decay", "axes": {"rhythm": 0.75, "energy": 0.92, "stability": 0.78}},
]


def get_qdrant_client() -> QdrantClient:
    """Connect to Qdrant (Docker default: localhost:6333)."""
    global _client
    if _client is not None:
        return _client

    try:
        client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=5)
        client.get_collections()
        _client = client
    except Exception as exc:
        logger.warning("Qdrant at %s unavailable (%s); using embedded storage", QDRANT_URL, exc)
        storage = os.getenv(
            "QDRANT_PATH",
            str(Path(__file__).resolve().parent.parent / "data" / "qdrant"),
        )
        Path(storage).mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=storage)
    return _client


def _vector_config_size(client: QdrantClient) -> int | None:
    if not client.collection_exists(COLLECTION_NAME):
        return None
    info = client.get_collection(COLLECTION_NAME)
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        return int(next(iter(vectors.values())).size)
    return int(vectors.size)


def ensure_collection() -> None:
    """Create physics_match collection (128-d, cosine) if missing."""
    client = get_qdrant_client()
    if client.collection_exists(COLLECTION_NAME):
        size = _vector_config_size(client)
        if size is not None and size != VECTOR_SIZE:
            client.delete_collection(COLLECTION_NAME)
        else:
            return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=qmodels.VectorParams(size=VECTOR_SIZE, distance=qmodels.Distance.COSINE),
    )


def upsert_vector(point_id: str, vector: list[float] | np.ndarray, payload: dict[str, Any]) -> None:
    """Insert or update one motion embedding."""
    client = get_qdrant_client()
    ensure_collection()
    vec = vector.tolist() if isinstance(vector, np.ndarray) else list(vector)
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[qmodels.PointStruct(id=point_id, vector=vec, payload=payload)],
    )


def search_similar(
    vector: list[float] | np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    *,
    exclude_id: Optional[str] = None,
    query_domain: Optional[str] = None,
    query_state: Optional[dict[str, float]] = None,
    cross_domain_mode: bool = False,
) -> list[dict[str, Any]]:
    """Cosine similarity search with physics state alignment bonus."""
    try:
        client = get_qdrant_client()
        ensure_collection()
        query = vector.tolist() if isinstance(vector, np.ndarray) else list(vector)

        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query,
            limit=max(top_k * 5, top_k + 10),  # Get more to allow re-ranking
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        seen_names = set()
        seen_clusters = set() # (domain, physics_type)
        
        # Determine query physics type
        from motion.features import get_physics_type
        query_type = get_physics_type(query_state) if query_state else "mixed"

        for hit in response.points:
            if exclude_id and str(hit.id) == str(exclude_id):
                continue
            
            payload = hit.payload or {}
            name = payload.get("name", "motion twin")
            domain = payload.get("domain", "unknown")
            match_type = payload.get("physics_type", "mixed")
            match_state = payload.get("physics_state", {})
            match_class = payload.get("physics_class", "complex system")
            
            # 0. Diversity Filter
            if name in seen_names:
                continue
            
            # Limit max 1 result per domain per physics_type for diversity
            cluster_id = (domain, match_type)
            if cluster_id in seen_clusters:
                continue

            # 1. Base Cosine Similarity (60% weight influence)
            cosine_score = float(hit.score)
            
            # 2. Physics Distance (40% weight influence)
            physics_score = 0.5 # Default
            if query_state and match_state:
                physics_distance = (
                    abs(query_state.get("rhythm", 0) - match_state.get("rhythm", 0)) +
                    abs(query_state.get("entropy", 0) - match_state.get("entropy", 0)) +
                    abs(query_state.get("damping", 0) - match_state.get("damping", 0)) +
                    abs(query_state.get("energy", 0) - match_state.get("energy", 0))
                )
                physics_score = 1.0 - (physics_distance / 4.0)
            
            # Combined Final Score (60/40)
            score = (cosine_score * 0.6) + (physics_score * 0.4)
            
            # 3. True Twin Boost
            is_type_match = query_type == match_type
            if is_type_match:
                score += 0.15
            
            # 4. Cross-Domain Physics Priority
            is_cross_domain = query_domain and domain != query_domain
            if is_cross_domain and physics_score > 0.8:
                score += 0.05
            
            # Cross-domain mode logic
            if cross_domain_mode:
                if is_cross_domain:
                    score += 0.1
                else:
                    score *= 0.7

            # 5. Final Score Clipping and Granularity
            final_score = float(np.clip(score, 0.1, 0.999))
            
            results.append(
                {
                    "id": str(hit.id),
                    "name": name,
                    "score": round(final_score, 4),
                    "domain": domain,
                    "physics_class": match_class,
                    "physics_type": match_type,
                    "physics_type_match": is_type_match,
                    "physics_state": match_state,
                    "short_insight": payload.get("short_insight", "Similar motion dynamics"),
                    "waveType": payload.get("waveType", "sine"),
                    "axes": payload.get("axes", {}),
                }
            )
            seen_names.add(name)
            seen_clusters.add(cluster_id)

        # Sort by boosted score
        results.sort(key=lambda x: x["score"], reverse=True)
        
        # Ensure distinct scores for UI ranking
        for i in range(1, len(results)):
            if results[i]["score"] >= results[i-1]["score"]:
                results[i]["score"] = round(results[i-1]["score"] - 0.0001, 4)

        return results[:top_k]

    except Exception as exc:
        logger.error("Search failed, using fallback results: %s", exc)
        # Fallback Mode: return sample results from SEED_CLIPS
        fallback_results = []
        for i, entry in enumerate(SEED_CLIPS[:top_k]):
            fallback_results.append({
                "id": f"fallback-{i}",
                "name": entry["name"],
                "score": 0.85 - (i * 0.05),
                "domain": entry["domain"],
                "physics_class": "harmonic oscillator",
                "physics_type": "periodic",
                "physics_state": {
                    "rhythm": 0.9 - (i * 0.1),
                    "intensity": 0.5,
                    "stability": 0.8,
                    "entropy": 0.2,
                    "damping": 0.1
                },
                "short_insight": "fallback demo result",
                "waveType": entry.get("waveType", "sine"),
            })
        return fallback_results


def _wave_fn(wave_type: str):
    def sine(t):
        return np.sin(t * np.pi * 4)

    def ecg(t):
        p = t % 0.25
        if p < 0.03:
            return 0.0
        if p < 0.06:
            return (p - 0.03) / 0.03 * 3
        if p < 0.09:
            return 3 - (p - 0.06) / 0.03 * 3.8
        if p < 0.12:
            return -0.8 + (p - 0.09) / 0.03
        if p < 0.18:
            return (p - 0.12) / 0.06 * 0.6
        if p < 0.22:
            return 0.6 - (p - 0.18) / 0.04 * 0.6
        return 0.0

    def decay(t):
        return np.sin(t * np.pi * 16) * np.exp(-t * 3.5)

    def slow(t):
        return np.sin(t * np.pi * 1.5) * 0.5

    def tri(t):
        p = (t * 4) % 1
        return p * 2 - 0.5 if p < 0.5 else 1.5 - p * 2

    return {"sine": sine, "ecg": ecg, "decay": decay, "slow": slow, "tri": tri}.get(wave_type, sine)


def _synthetic_flows(wave_type: str, length: int = 32) -> list[np.ndarray]:
    fn = _wave_fn(wave_type)
    flows = []
    for i, x in enumerate(np.linspace(0, 1, length)):
        mag = float(fn(x))
        flow = np.zeros((24, 24, 2), dtype=np.float32)
        flow[..., 0] = mag * np.cos(mag * 0.5)
        flow[..., 1] = mag * np.sin(mag * 0.5)
        flows.append(flow)
    return flows


def _features_for_seed(entry: dict[str, Any]) -> tuple[np.ndarray, dict[str, float]]:
    flows = _synthetic_flows(entry.get("waveType", "sine"))
    signal = np.array([np.mean(np.linalg.norm(f, axis=2)) for f in flows], dtype=np.float32)
    motion = MotionEstimate("synthetic", signal, flows, signal)
    return extract_physics_features(motion)


def seed_collection(force: bool = False) -> int:
    """Seed demo catalog with full physics state."""
    global _seeded
    client = get_qdrant_client()
    ensure_collection()

    if not force:
        try:
            info = client.get_collection(COLLECTION_NAME)
            if (info.points_count or 0) >= len(SEED_CLIPS):
                points = client.scroll(COLLECTION_NAME, limit=1)[0]
                if points and "physics_state" in (points[0].payload or {}):
                    _seeded = True
                    return 0
        except Exception:
            pass

    rows_data = [_features_for_seed(e) for e in SEED_CLIPS]
    rows = [r[0] for r in rows_data]
    fit_embedder(np.vstack(rows))

    from motion.features import get_physics_classification, get_physics_type

    for entry, (features, state) in zip(SEED_CLIPS, rows_data):
        vector = embed_features(features, state)
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, entry["clip_id"]))
        p_class = get_physics_classification(state)
        p_type = get_physics_type(state)
        
        upsert_vector(
            point_id,
            vector,
            {
                "clip_id": entry["clip_id"],
                "name": entry["name"],
                "domain": entry["domain"],
                "physics_class": p_class,
                "physics_type": p_type,
                "physics_state": state,
                "short_insight": f"Exhibits {p_class} dynamics",
                "waveType": entry.get("waveType", "sine"),
                "axes": entry.get("axes", {}),
            },
        )

    _seeded = True
    return len(SEED_CLIPS)


def collection_status() -> dict[str, Any]:
    try:
        client = get_qdrant_client()
        if not client.collection_exists(COLLECTION_NAME):
            return {"collection": COLLECTION_NAME, "exists": False, "points": 0}
        info = client.get_collection(COLLECTION_NAME)
        return {
            "collection": COLLECTION_NAME,
            "exists": True,
            "points": info.points_count or 0,
            "url": QDRANT_URL,
        }
    except Exception as exc:
        return {"collection": COLLECTION_NAME, "exists": False, "error": str(exc)}
