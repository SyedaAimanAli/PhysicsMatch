"""PhysicsMatch motion feature extraction (stable, <=64-dim vector)."""

from __future__ import annotations

from typing import List, Union

import numpy as np

from motion.optical_flow import MotionEstimate

MAX_FEATURE_DIM = 64
DIRECTION_BINS = 8


def _temporal_rhythm_score(signal: np.ndarray) -> float:
    """Rhythm strength via normalized autocorrelation peak (fallback: FFT peak)."""
    if signal.size < 4:
        return 0.0

    centered = signal.astype(np.float64) - float(np.mean(signal))
    if float(np.std(centered)) < 1e-8:
        return 0.0

    ac = np.correlate(centered, centered, mode="full")
    ac = ac[ac.size // 2 :]
    ac = ac / (ac[0] + 1e-8)
    if ac.size > 2:
        peak = float(np.max(ac[1 : min(ac.size, max(4, signal.size // 2))]))
        return float(np.clip(peak, 0.0, 1.0))

    spectrum = np.abs(np.fft.rfft(centered))
    if spectrum.size < 2:
        return 0.0
    peak_ratio = float(np.max(spectrum[1:]) / (np.sum(spectrum) + 1e-8))
    return float(np.clip(peak_ratio * 4.0, 0.0, 1.0))


def _direction_histogram(flow_fields: List[np.ndarray], bins: int = DIRECTION_BINS) -> np.ndarray:
    """8-bin histogram of flow direction weighted by magnitude."""
    hist = np.zeros(bins, dtype=np.float32)
    if not flow_fields:
        return hist

    for flow in flow_fields:
        mag = np.linalg.norm(flow, axis=2).ravel()
        angle = np.arctan2(flow[..., 1], flow[..., 0]).ravel()
        mask = mag > 1e-6
        if not np.any(mask):
            continue
        m = mag[mask]
        a = angle[mask]
        # Map [-pi, pi] -> [0, bins)
        bin_idx = np.floor((a + np.pi) / (2 * np.pi) * bins).astype(int)
        bin_idx = np.clip(bin_idx, 0, bins - 1)
        np.add.at(hist, bin_idx, m)

    total = float(np.sum(hist))
    if total > 0:
        hist /= total
    return hist


def _motion_intensity_and_variance(
    motion_signal: np.ndarray,
    flow_fields: List[np.ndarray],
) -> tuple[float, float]:
    """Mean absolute motion and temporal variance of the motion signal."""
    if motion_signal.size:
        # Normalize intensity using sigmoid-like scaling to avoid saturation
        raw_intensity = float(np.mean(np.abs(motion_signal)))
        intensity = float(2 / (1 + np.exp(-raw_intensity * 2)) - 1)
        
        # Log-scale variance for better dynamic range in chaotic motions
        raw_variance = float(np.var(motion_signal))
        variance = float(np.log1p(raw_variance) / (np.log1p(raw_variance) + 0.5))
    elif flow_fields:
        frame_means = [float(np.mean(np.abs(f))) for f in flow_fields]
        raw_intensity = float(np.mean(frame_means))
        intensity = float(2 / (1 + np.exp(-raw_intensity * 2)) - 1)
        
        raw_variance = float(np.var(frame_means))
        variance = float(np.log1p(raw_variance) / (np.log1p(raw_variance) + 0.5))
    else:
        intensity, variance = 0.0, 0.0

    return float(np.clip(intensity, 0.0, 1.0)), float(np.clip(variance, 0.0, 1.0))


def _direction_entropy(hist: np.ndarray) -> float:
    """Shannon entropy of the direction histogram to measure motion diversity."""
    if np.sum(hist) < 1e-6:
        return 0.0
    p = hist / (np.sum(hist) + 1e-8)
    p = p[p > 0]
    entropy = -np.sum(p * np.log2(p))
    # Normalize by max entropy (log2(bins))
    return float(np.clip(entropy / np.log2(len(hist)), 0.0, 1.0))


def _calculate_fluid_dynamics(flow_fields: List[np.ndarray]) -> tuple[float, float]:
    """Extract vorticity (spin) and divergence (expansion) from flow fields."""
    if not flow_fields:
        return 0.0, 0.0
    
    vorticity_scores = []
    divergence_scores = []
    
    for flow in flow_fields:
        # flow is (H, W, 2) -> (u, v)
        u = flow[..., 0]
        v = flow[..., 1]
        
        # Divergence: du/dx + dv/dy
        # Vorticity: dv/dx - du/dy
        du_dy, du_dx = np.gradient(u)
        dv_dy, dv_dx = np.gradient(v)
        
        div = np.abs(du_dx + dv_dy)
        vort = np.abs(dv_dx - du_dy)
        
        divergence_scores.append(np.mean(div))
        vorticity_scores.append(np.mean(vort))
        
    avg_div = float(np.mean(divergence_scores)) if divergence_scores else 0.0
    avg_vort = float(np.mean(vorticity_scores)) if vorticity_scores else 0.0
    
    # Normalize with sigmoid to keep in [0, 1] range
    div_norm = float(2 / (1 + np.exp(-avg_div * 5)) - 1)
    vort_norm = float(2 / (1 + np.exp(-avg_vort * 5)) - 1)
    
    return div_norm, vort_norm


def _calculate_damping(signal: np.ndarray) -> float:
    """Detect if motion stabilizes or fades (1.0 = heavy decay, 0.0 = stable/growing)."""
    if signal.size < 10:
        return 0.0
    half = signal.size // 2
    first_half_mean = np.mean(signal[:half])
    second_half_mean = np.mean(signal[half:])
    if first_half_mean < 1e-6:
        return 0.0
    # Invert scale: higher damping means higher score
    ratio = second_half_mean / (first_half_mean + 1e-8)
    damping = float(np.clip(1.0 - ratio, 0.0, 1.0))
    return damping


def extract_physics_features(
    motion: Union[MotionEstimate, np.ndarray, List[np.ndarray]]
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Build a fixed-length PhysicsMatch feature vector AND a structured physics state.
    """
    if isinstance(motion, MotionEstimate):
        motion_signal = motion.motion_signal
        flow_fields = motion.flow_fields
    elif isinstance(motion, np.ndarray):
        motion_signal = motion.astype(np.float32)
        flow_fields = []
    else:
        flow_fields = list(motion)
        motion_signal = np.array(
            [float(np.mean(np.linalg.norm(f, axis=2))) for f in flow_fields],
            dtype=np.float32,
        )

    intensity, variance = _motion_intensity_and_variance(motion_signal, flow_fields)
    direction_hist = _direction_histogram(flow_fields, bins=DIRECTION_BINS)
    rhythm = _temporal_rhythm_score(motion_signal)
    entropy = _direction_entropy(direction_hist)
    damping = _calculate_damping(motion_signal)
    stability = float(np.clip(1.0 - variance, 0.0, 1.0))
    expansion, spin = _calculate_fluid_dynamics(flow_fields)

    state = {
        "energy": intensity,
        "variance": variance,
        "rhythm": rhythm,
        "entropy": entropy,
        "damping": damping,
        "stability": stability,
        "expansion": expansion,
        "spin": spin,
    }

    core = np.concatenate(
        [
            np.array([intensity, variance, rhythm, entropy, damping, stability], dtype=np.float32),
            direction_hist,
        ]
    )

    out = np.zeros(MAX_FEATURE_DIM, dtype=np.float32)
    n = min(core.size, MAX_FEATURE_DIM)
    out[:n] = core[:n]
    return out, state


def get_physics_type(state: dict[str, float]) -> str:
    """Categorize motion into a core physics type for ranking priority."""
    rhythm = state.get("rhythm", 0)
    entropy = state.get("entropy", 0)
    damping = state.get("damping", 0)
    energy = state.get("energy", 0)
    stability = state.get("stability", 0)
    spin = state.get("spin", 0)
    expansion = state.get("expansion", 0)

    if spin > 0.5:
        return "rotational"
    if expansion > 0.5:
        return "expansive"
    if rhythm > 0.6 and stability > 0.5:
        return "periodic"
    if entropy > 0.6 or (energy > 0.4 and stability < 0.4):
        return "chaotic"
    if damping > 0.4:
        return "damped"
    if energy > 0.2 and entropy < 0.4:
        return "flow"
    
    return "mixed"


def get_physics_classification(state: dict[str, float]) -> dict[str, str]:
    """Hierarchical mapping from physics_state to primary class and secondary trait."""
    rhythm = state.get("rhythm", 0)
    damping = state.get("damping", 0)
    entropy = state.get("entropy", 0)
    energy = state.get("energy", 0)
    stability = state.get("stability", 0)
    spin = state.get("spin", 0)
    expansion = state.get("expansion", 0)

    # 1. Primary Classification
    if spin > 0.6:
        primary = "vortex system"
    elif expansion > 0.6:
        primary = "expansive field"
    elif rhythm > 0.7:
        if damping < 0.2:
            primary = "harmonic oscillator"
        else:
            primary = "driven oscillator"
    elif entropy > 0.6:
        if energy > 0.5:
            primary = "turbulent system"
        else:
            primary = "chaotic system"
    elif damping > 0.4:
        primary = "damped oscillator"
    elif energy > 0.3 and entropy < 0.4:
        primary = "flow system"
    elif stability > 0.8:
        primary = "equilibrium system"
    else:
        primary = "complex stochastic process"

    # 2. Secondary Trait
    if spin > 0.5:
        secondary = "vortical"
    elif expansion > 0.5:
        secondary = "divergent"
    elif rhythm > 0.6:
        secondary = "periodic"
    elif entropy > 0.6:
        secondary = "chaotic"
    elif damping > 0.3:
        secondary = "dissipative"
    elif energy > 0.3 and entropy < 0.5:
        secondary = "directional"
    else:
        secondary = "stochastic"

    return {"primary": primary, "secondary": secondary}


def generate_short_insight(
    query_state: dict[str, float], 
    match_state: dict[str, float], 
    match_info: dict[str, str],
    variant: int = 0
) -> str:
    """Generate dynamic, context-aware physics insights with variations."""
    p_class = match_info.get("primary", "complex system")
    
    # Template bank with variations
    templates = {
        "vortex system": [
            "Shared rotational dynamics with concentrated angular momentum",
            "Both systems exhibit stable vortical structures and spin symmetry",
            "Matched via high-vorticity flow patterns and rotational energy"
        ],
        "expansive field": [
            "Shared divergent motion with outward energy propagation",
            "Both systems exhibit expansive growth from a central origin",
            "Matched via high positive divergence and radial flow"
        ],
        "harmonic oscillator": [
            "Both systems share stable periodic oscillations with consistent phase rhythm",
            "Exhibits synchronized periodic movement with minimal energy loss",
            "Matched via high-fidelity periodic regularity and phase stability"
        ],
        "driven oscillator": [
            "Shared high-energy rhythmic patterns driven by external forces",
            "Both systems show forced periodic motion with significant kinetic input",
            "Matched via resonance-like periodic behavior under sustained energy"
        ],
        "turbulent system": [
            "Both systems exhibit high entropy motion with irregular directional changes",
            "Shared high-intensity turbulent dynamics with rapid energy fluctuation",
            "Matched via complex non-linear motion paths and high kinetic chaos"
        ],
        "chaotic system": [
            "Exhibits shared non-linear dynamics with sensitive dependence on state",
            "Both systems show unpredictable but bounded motion trajectories",
            "Matched via stochastic entropy patterns and motion randomness"
        ],
        "damped oscillator": [
            "Both systems show energy dissipation over time leading to motion decay",
            "Shared dissipative dynamics where kinetic energy is lost to the environment",
            "Matched via similar exponential energy decay curves"
        ],
        "flow system": [
            "Both systems follow directional flow dynamics with low oscillatory behavior",
            "Shared laminar-like directional motion with high spatial consistency",
            "Matched via strong vector alignment and low temporal variance"
        ],
        "equilibrium system": [
            "Both systems maintain high stability with minimal dynamic fluctuation",
            "Shared low-energy state with consistent spatial centering",
            "Matched via near-zero entropy and high motion stability"
        ]
    }

    options = templates.get(p_class, [
        "Matched via shared dynamic fingerprints in motion space",
        "Both systems exhibit similar stochastic behavior patterns",
        "Shared motion complexity across different physical scales"
    ])
    
    return options[variant % len(options)]


def generate_motion_signature(state: dict[str, float]) -> str:
    """Create a structured, scientific line summarizing the motion signature."""
    def describe(val: float, high: str, med: str, low: str) -> str:
        if val > 0.75: return f"{val:.2f} ({high})"
        if val > 0.4: return f"{val:.2f} ({med})"
        return f"{val:.2f} ({low})"

    rhythm = describe(state.get("rhythm", 0), "Highly periodic", "Moderate rhythm", "Aperiodic")
    energy = describe(state.get("energy", 0), "High kinetic intensity", "Moderate kinetic variance", "Low kinetic energy")
    stability = describe(state.get("stability", 0), "Stable oscillation", "Dynamic stability", "High variance")
    
    return f"Rhythm: {rhythm} · Energy: {energy} · Stability: {stability}"


def generate_physics_reasoning(query_state: dict[str, float], match_state: dict[str, float], domain: str = "general") -> str:
    """Generate domain-specific physics reasoning for the similarity."""
    
    # Reasoning logic based on domain
    domain_logic = {
        "mechanical": "harmonic motion match and damping behavior alignment",
        "fluid": "flow coherence and turbulence similarity in velocity fields",
        "biological": "oscillatory biological rhythm and pulse regularity",
        "social": "propagation pattern similarity and collective motion dynamics",
        "acoustic": "resonant frequency alignment and decay characteristics",
        "celestial": "orbital periodicity similarity and gravitational stability",
        "geological": "low-frequency seismic oscillation and propagation stability",
        "financial": "stochastic trend similarity and volatility alignment"
    }
    
    reason = domain_logic.get(domain.lower(), "correlated kinetic energy and entropy signatures")
    
    # Highly diversified templates
    templates = [
        f"Both systems exhibit strongly aligned {reason}, indicating a universal physics link across disparate scales.",
        f"Detected high-fidelity {reason}; these unrelated systems follow identical underlying motion dynamics.",
        f"Similarity is driven by shared {reason}, proving consistent motion physics regardless of visual appearance.",
        f"The matching signature reveals {reason} as a core dynamic commonality between these two physical processes.",
        f"Matched via {reason} in the high-dimensional motion space, bridging the gap between unrelated physical domains.",
        f"Consistent {reason} observed, reinforcing the 'different systems, same physics' thesis of the platform."
    ]
    
    # Use match_state entropy as a seed for variety
    idx = int(match_state.get("entropy", 0) * 100) % len(templates)
    return templates[idx]


def get_physics_interpretation(features: np.ndarray) -> dict[str, str]:
    """Backward compatibility for existing main.py logic."""
    state = {
        "energy": features[0],
        "variance": features[1],
        "rhythm": features[2],
        "entropy": features[3],
        "damping": features[4],
        "stability": features[5],
    }
    info = get_physics_classification(state)
    return {
        "physics_label": info["primary"],
        "physics_class": info["primary"],
        "primary_class": info["primary"],
        "secondary_trait": info["secondary"],
        "short_insight": "Dynamic motion similarity"
    }


def build_feature_vector(
    flows: List[np.ndarray],
    magnitude_series: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Backward-compatible entry point."""
    signal = (
        magnitude_series.astype(np.float32)
        if magnitude_series is not None
        else np.array([float(np.mean(np.linalg.norm(f, axis=2))) for f in flows], dtype=np.float32)
    )
    return extract_physics_features(MotionEstimate("legacy", signal, flows, signal))
