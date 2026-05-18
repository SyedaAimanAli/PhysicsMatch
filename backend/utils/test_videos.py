"""Utility to download test videos from YouTube for PhysicsMatch validation."""

import logging
import hashlib
from pathlib import Path
import yt_dlp

logger = logging.getLogger(__name__)

TEST_VIDEOS = {
    "pendulum": "https://www.youtube.com/watch?v=02w9lSii_Hs",
    "double_pendulum": "https://www.youtube.com/watch?v=8jVogdTJESw",
    "heartbeat": "https://www.youtube.com/watch?v=RYZ4daFwMa8",
    "ocean": "https://www.youtube.com/watch?v=bn9F19Hi1Lk"
}

TEMP_DIR = Path(__file__).resolve().parent.parent / "temp"

def download_from_url(url: str, name_hint: str = "custom", retries: int = 1) -> Path:
    """Download a video from a generic URL and return the local path with retry logic."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    
    url_hash = hashlib.md5(url.encode()).hexdigest()[:10]
    output_path = TEMP_DIR / f"{name_hint}_{url_hash}.mp4"
    
    # Caching: if file exists and has content, reuse it
    if output_path.exists() and output_path.stat().st_size > 50000: # Min 50KB for a video
        logger.info("Using cached video for %s at %s", url, output_path)
        return output_path

    # Try yt-dlp first
    ydl_opts = {
        'format': 'best[ext=mp4]/best',
        'outtmpl': str(output_path),
        'quiet': True,
        'no_warnings': True,
        'ignoreerrors': False,
        'nocheckcertificate': True,
    }

    attempt = 0
    while attempt <= retries:
        try:
            logger.info("yt-dlp download attempt %d for %s", attempt + 1, url)
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                res = ydl.download([url])
                if res == 0 and output_path.exists():
                    return output_path
        except Exception as e:
            logger.warning("yt-dlp failed: %s", e)
        
        # Fallback to pytube within the retry loop
        try:
            logger.info("pytube fallback attempt %d for %s", attempt + 1, url)
            from pytube import YouTube
            yt = YouTube(url)
            stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
            if stream:
                stream.download(output_path=str(TEMP_DIR), filename=output_path.name)
                if output_path.exists():
                    return output_path
        except Exception as e:
            logger.warning("pytube failed: %s", e)
            
        attempt += 1

    raise RuntimeError(f"All download methods failed for {url} after {retries} retries")


def download_test_video(name: str) -> Path:
    """Download a test video and return the local path."""
    if name not in TEST_VIDEOS:
        raise ValueError(f"Unknown test video: {name}. Available: {list(TEST_VIDEOS.keys())}")

    return download_from_url(TEST_VIDEOS[name], name_hint=f"test_{name}")
