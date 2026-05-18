# PhysicsMatch

### *Research-Grade Motion Intelligence Platform*

> *"Different systems, same underlying motion physics."*

**PhysicsMatch** is an advanced analytical engine designed to discover **physical symmetry** across disparate domains. By decoupling motion dynamics from visual appearance (pixels, colors, and object labels), the platform identifies "Motion Twins"—systems that follow identical underlying physical laws despite existing in completely different scales or environments.

For example, instead of matching a dog to another dog, PhysicsMatch can link a **heartbeat ECG wave** to a **gravitational pendulum swing** based on shared periodicity and kinetic energy decay.

---

## Key Research Themes & Mechanics

Traditional computer vision is semantic (identifying *what* an object is). **PhysicsMatch** operates at the latent physical layer:

1. **Motion Extraction (Computer Vision)**: Uses OpenCV dense Farneback optical flow to analyze pixel displacement and extract a 2D velocity field ($V_x, V_y$) across frames.
2. **Physics Feature Engineering**: Grounded in classical mechanics, the engine extracts a high-dimensional physical signature per frame:
   - **Rhythm (Periodicity)**: FFT-based spectral analysis of motion frequency.
   - **Energy (Intensity)**: Mean kinetic energy and RMS velocity variance.
   - **Stability (Entropy)**: Directional randomness and flow coherence.
   - **Damping**: Exponential decay modeling of motion magnitude over time.
   - **Vorticity (Spin)**: Curl analysis of the velocity field to detect rotational dynamics.
   - **Expansion (Divergence)**: Radial velocity gradients to detect source/sink behaviors.
3. **Motion Embedding & Vector Search**: Projects the physical state into a **256-dimensional latent space**, stored and searched in **Qdrant Vector DB** using **Cosine Similarity** under 10ms.
4. **Explainability Layer**: Enriches every match with a domain-specific justification (e.g. *"Shared resonance in periodic cycles"*), normalized numeric profiles for all physical dimensions, and mathematical distance transparency.

---

## Repository Structure

The project has been refactored into a standard, professional, and clean layout:

```text
PhysicsMatch/
├── backend/                  # FastAPI Application
│   ├── main.py               # API router, middleware & startup hooks
│   ├── motion/               # Physics & computer vision modules (flow, features, embeddings)
│   ├── db/                   # Qdrant client connection and seeding logic
│   ├── utils/                # Video file reading, writing, and test caching utilities
│   ├── requirements.txt      # Python dependencies
│   └── data/                 # Local embedded Qdrant DB storage (git-ignored)
├── frontend/                 # Static Web Application
│   ├── index.html            # Dark Scientific Grid UI & Chart.js dashboards
│   └── physicsmatch-v2.html  # Secondary front-end interface variant
├── .gitignore                # Production-grade git excludes (caches, databases, virtualenvs)
├── README.md                 # Primary project documentation
└── RESEARCH_OVERVIEW.md      # Scientific concept & architectural review
```

---

## Tech Stack

- **Backend**: FastAPI (Python 3.10+)
- **Vector DB**: Qdrant (Embedded or Remote via Docker)
- **Math/Physics**: NumPy, SciPy (FFT, signal processing, vector mathematics)
- **Computer Vision**: OpenCV (Farneback optical flow estimation)
- **Frontend**: Vanilla HTML5/JS, CSS3 (Dark Scientific Glassmorphism UI)
- **Visualizations**: Chart.js (Interactive Radar and Oscilloscope waveform grids)

---

## Quick Start & Setup

### 1. Prerequisite
Ensure you have **Python 3.10+** installed on your system.

### 2. Set Up Virtual Environment
From the root of the repository, navigate into the `backend/` directory and configure the environment:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> *On Windows, activate the environment with `source .venv/Scripts/activate` or `.venv\Scripts\activate` in CMD.*

### 3. Run the Backend Server
Once the virtual environment is active, spin up the FastAPI backend using Uvicorn:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- **API Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Frontend Landing Page**: [http://localhost:8000/](http://localhost:8000/) *(FastAPI will serve the frontend from `/frontend/index.html` automatically!)*

---

## API Reference & Examples

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Check API & local Qdrant collection status. |
| `POST` | `/upload-video` | Upload a custom video file; returns the top physical "Motion Twins". |
| `POST` | `/process-url` | Download a video from a YouTube or raw URL and match its physics. |
| `GET` | `/test-video/{name}` | Analyze one of our pre-cached research clips (e.g. `pendulum`, `heartbeat`). |

### Shell Snippets

#### Health Check
```bash
curl http://localhost:8000/health
```

#### Upload Video File
```bash
curl -X POST "http://localhost:8000/upload-video?top_k=6" \
  -F "file=@/path/to/my_video.mp4"
```

---

## Qdrant DB Settings

By default, the backend runs in a zero-dependency **embedded local Qdrant** mode, storing vectors under `backend/data/qdrant`. You can customize this behavior via environment variables:

| Variable | Default Value | Description |
|----------|---------------|-------------|
| `QDRANT_PATH` | `backend/data/qdrant` | Directory where embedded Qdrant database records are stored. |
| `QDRANT_URL` | *None* | Set this to connect to an external Qdrant instance (e.g., `http://localhost:6333`). |
| `QDRANT_API_KEY` | *None* | Authentication token for Qdrant Cloud or secured servers. |
| `QDRANT_COLLECTION` | `motion_clips` | Qdrant vector search collection name. |
| `TOP_K` | `6` | Number of matched "Motion Twins" to retrieve. |

### Running a Remote Qdrant Instance with Docker (Optional)
If you prefer not to use embedded mode, run Qdrant in Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
export QDRANT_URL=http://localhost:6333
uvicorn main:app --reload
```

---

## Research Explorations
The explainability layer presents real-time scientific graphs for matches:
- **Radar Charts**: Comparative overlays of physical axes (Rhythm, Energy, Stability, etc.) between the query and the matched target.
- **Oscilloscope Waveforms**: Real-time signal plots illustrating temporal dynamics, matching sine waves, ECG spikes, decay envelopes, and stochastic noises.
