"""PhysicsMatch FastAPI backend."""

from __future__ import annotations

import logging
import uuid
import random
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from db import qdrant_client as store
from motion.embedding import embed_features
from motion.features import (
    extract_physics_features,
    get_physics_classification,
    generate_short_insight,
)
from motion.optical_flow import estimate_motion
from utils.test_videos import download_test_video, download_from_url
from utils.video_io import (
    cleanup_temp,
    load_frame_pairs,
    motion_stats_from_signal,
    physics_description,
    save_upload_to_temp,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="PhysicsMatch API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    try:
        store.ensure_collection()
        store.seed_collection()
        logger.info("Qdrant ready: %s", store.collection_status())
    except Exception as exc:
        logger.warning("Qdrant startup skipped (will retry on request): %s", exc)


# Mount the frontend directory to serve static assets (HTML, CSS, JS)
frontend_path = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/ui", StaticFiles(directory=str(frontend_path)), name="ui")


@app.get("/")
def root():
    """Redirect to the UI landing page."""
    from fastapi.responses import FileResponse
    return FileResponse(str(frontend_path / "index.html"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _run_motion_pipeline(path: Path) -> tuple[list[float], dict[str, float], dict[str, float], str]:
    """video → frames → optical flow → physics state → 128-d embedding."""
    _, frame_pairs = load_frame_pairs(path)
    motion = estimate_motion(frame_pairs)
    features, state = extract_physics_features(motion)
    embedding = embed_features(features, state)
    axes = motion_stats_from_signal(motion.motion_signal)
    return embedding.tolist(), state, axes, motion.method


def _get_diverse_results(hits, query_state):
    """Post-process hits to add diverse explanations and multi-layer labels."""
    results = []
    seen_explanations = set()
    
    from motion.features import (
        generate_short_insight, 
        get_physics_classification, 
        get_physics_type,
        generate_motion_signature,
        generate_physics_reasoning
    )
    query_type = get_physics_type(query_state)
    
    for i, hit in enumerate(hits):
        match_state = hit.get("physics_state", {})
        
        # 1. Ensure all physics_state keys exist with safe defaults
        physics_state = {
            "rhythm": float(match_state.get("rhythm", 0.0)),
            "energy": float(match_state.get("energy", 0.0)),
            "stability": float(match_state.get("stability", 0.0)),
            "entropy": float(match_state.get("entropy", 0.0)),
            "damping": float(match_state.get("damping", 0.0)),
            "expansion": float(match_state.get("expansion", 0.0)),
            "spin": float(match_state.get("spin", 0.0))
        }
        
        # 2. Enrich metadata in backend (not Qdrant)
        info = get_physics_classification(physics_state)
        primary = info.get("primary", "complex dynamic system")
        secondary = info.get("secondary", "stochastic")
        match_type = get_physics_type(physics_state)
        
        # 3. Dynamic explanation logic
        insight = ""
        for v in range(3):
            candidate = generate_short_insight(query_state, physics_state, info, variant=v)
            if candidate not in seen_explanations:
                insight = candidate
                break
        if not insight:
            insight = generate_short_insight(query_state, physics_state, info, variant=0)
        seen_explanations.add(insight)
        
        why = generate_physics_reasoning(query_state, physics_state, domain=str(hit.get("domain", "general")))
        signature = generate_motion_signature(physics_state)
        
        # 4. Strict Schema Construction
        results.append({
            "name": str(hit.get("name", "Unknown System")),
            "domain": str(hit.get("domain", "general")),
            "score": float(hit.get("score", 0.0)),
            "distance": float(round(1.0 - hit.get("score", 0.0), 4)),
            "physics_type": str(match_type),
            "primary_class": str(primary),
            "secondary_trait": str(secondary),
            "short_insight": str(insight),
            "motion_signature": str(signature),
            "why_this_match": str(why),
            "physics_type_match": bool(query_type == match_type),
            "physics_state": physics_state,
        })
    return results


@app.post("/upload-video")
async def upload_video(
    file: UploadFile = File(...),
    top_k: int = Query(default=store.DEFAULT_TOP_K, ge=1, le=10),
    cross_domain: bool = Query(default=False),
) -> dict:
    """
    Full pipeline: upload → physics state → Qdrant search → dynamic explanation.
    """
    if not file.filename and not file.content_type:
        raise HTTPException(status_code=400, detail="No file provided")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    query_label = Path(file.filename or "uploaded_video").stem.replace("_", " ").replace("-", " ")

    temp_path: Optional[Path] = None
    try:
        temp_path = save_upload_to_temp(raw, suffix=suffix)

        store.ensure_collection()
        store.seed_collection()

        vector, query_state, axes, motion_method = _run_motion_pipeline(temp_path)
        point_id = str(uuid.uuid4())

        info = get_physics_classification(query_state)
        query_domain = "upload"

        store.upsert_vector(
            point_id,
            vector,
            {
                "name": query_label,
                "domain": query_domain,
                "physics_info": info,
                "physics_state": query_state,
                "short_insight": f"Query: {info['primary']}",
                "axes": axes,
                "motion_method": motion_method,
            },
        )

        hits = store.search_similar(
            vector, 
            top_k=top_k, 
            exclude_id=point_id,
            query_domain=query_domain,
            query_state=query_state,
            cross_domain_mode=cross_domain
        )

        results = _get_diverse_results(hits, query_state)
        return {"query": query_label, "results": results}

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("upload-video failed")
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc
    finally:
        cleanup_temp(temp_path)


@app.get("/test-video/{name}")
async def test_video(
    name: str,
    top_k: int = Query(default=store.DEFAULT_TOP_K, ge=1, le=10),
    cross_domain: bool = Query(default=False),
) -> dict:
    """
    Utility endpoint: download a test video from YouTube and run the pipeline.
    """
    try:
        video_path = download_test_video(name)
        query_label = f"test_{name}"

        store.ensure_collection()
        store.seed_collection()

        vector, query_state, axes, motion_method = _run_motion_pipeline(video_path)
        point_id = str(uuid.uuid4())

        query_domain = "test"

        hits = store.search_similar(
            vector, 
            top_k=top_k, 
            exclude_id=point_id,
            query_domain=query_domain,
            query_state=query_state,
            cross_domain_mode=cross_domain
        )

        results = _get_diverse_results(hits, query_state)
        return {"query": query_label, "results": results}

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("test-video failed for %s", name)
        raise HTTPException(status_code=500, detail=f"Testing utility failed: {exc}")


@app.post("/process-url")
async def process_url(
    url: str = Query(...),
    top_k: int = Query(default=store.DEFAULT_TOP_K, ge=1, le=10),
    cross_domain: bool = Query(default=False),
) -> dict:
    """
    Download a video from a custom URL and run the PhysicsMatch pipeline.
    """
    try:
        video_path = download_from_url(url)
        query_label = "URL Match"

        store.ensure_collection()
        store.seed_collection()

        vector, query_state, axes, motion_method = _run_motion_pipeline(video_path)
        point_id = str(uuid.uuid4())

        info = get_physics_classification(query_state)
        query_domain = "url"

        store.upsert_vector(
            point_id,
            vector,
            {
                "name": query_label,
                "domain": query_domain,
                "physics_info": info,
                "physics_state": query_state,
                "short_insight": f"Query: {info['primary']}",
                "axes": axes,
                "motion_method": motion_method,
            },
        )

        hits = store.search_similar(
            vector, 
            top_k=top_k, 
            exclude_id=point_id,
            query_domain=query_domain,
            query_state=query_state,
            cross_domain_mode=cross_domain
        )

        results = _get_diverse_results(hits, query_state)
        return {"query": query_label, "results": results}

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("process-url failed for %s", url)
        raise HTTPException(status_code=500, detail=f"URL processing failed: {exc}")
