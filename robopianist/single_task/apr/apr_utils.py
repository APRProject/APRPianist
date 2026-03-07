"""
APR Feature Extraction Utilities (v2): Per-Hand Joint-Angle Features.

Feature vector Φ_hand(s) per hand (41 dimensions):
  [0:18]  normalized joint angles
  [18:36] normalized joint angular velocities
  [36:41] normalized fingertip Z relative to wrist

The discriminator processes each hand independently with shared weights.
Discriminator input per hand: [Φ_hand(s_t), Φ_hand(s_{t+1})] = 82 dimensions.
"""

import numpy as np
from typing import Tuple, Optional, List
from pathlib import Path

                                                                               
                                           
                                                                               

FEATURE_JOINTS: List[str] = [
    "WRJ1", "WRJ2",
    "THJ5", "THJ4", "THJ2", "THJ1",
    "FFJ3", "FFJ2", "FFJ1",
    "MFJ3", "MFJ2", "MFJ1",
    "RFJ3", "RFJ2", "RFJ1",
    "LFJ3", "LFJ2", "LFJ1",
]

NUM_ANGLE_FEATURES = len(FEATURE_JOINTS)      
NUM_VEL_FEATURES = len(FEATURE_JOINTS)        
NUM_FINGERTIP_Z = 5
HAND_FEATURE_DIM = NUM_ANGLE_FEATURES + NUM_VEL_FEATURES + NUM_FINGERTIP_Z      

                                                   
JOINT_RANGES = {
    "WRJ1": (-0.698132, 0.488692),
    "WRJ2": (-0.523599, 0.174533),
    "THJ5": (-1.0472, 1.0472),
    "THJ4": (0.0, 1.22173),
    "THJ2": (-0.698132, 0.698132),
    "THJ1": (-0.261799, 1.5708),
    "FFJ3": (-0.261799, 1.5708),
    "FFJ2": (0.0, 1.5708),
    "FFJ1": (0.0, 1.5708),
    "MFJ3": (-0.261799, 1.5708),
    "MFJ2": (0.0, 1.5708),
    "MFJ1": (0.0, 1.5708),
    "RFJ3": (-0.261799, 1.5708),
    "RFJ2": (0.0, 1.5708),
    "RFJ1": (0.0, 1.5708),
    "LFJ3": (-0.261799, 1.5708),
    "LFJ2": (0.0, 1.5708),
    "LFJ1": (0.0, 1.5708),
}

                                                            
_ANGLE_MINS = np.array([JOINT_RANGES[j][0] for j in FEATURE_JOINTS], dtype=np.float32)
_ANGLE_MAXS = np.array([JOINT_RANGES[j][1] for j in FEATURE_JOINTS], dtype=np.float32)
_ANGLE_RANGES = _ANGLE_MAXS - _ANGLE_MINS

VEL_SCALE = 5.0                                                                 
FINGERTIP_Z_SCALE = 0.1                                                      


                                                                               
                       
                                                                               

def normalize_angles(raw_angles: np.ndarray) -> np.ndarray:
    """Normalize joint angles to [0, 1] using physical ranges.

    Args:
        raw_angles: shape (..., 18) in radians
    Returns:
        Normalized angles, shape (..., 18) in [0, 1]
    """
    return np.clip((raw_angles - _ANGLE_MINS) / _ANGLE_RANGES, 0.0, 1.0).astype(np.float32)


def denormalize_angles(norm_angles: np.ndarray) -> np.ndarray:
    """Inverse of normalize_angles: [0,1] -> radians."""
    return (norm_angles * _ANGLE_RANGES + _ANGLE_MINS).astype(np.float32)


def normalize_velocities(raw_vel: np.ndarray) -> np.ndarray:
    """Normalize joint velocities to ~[-1, 1].

    Args:
        raw_vel: shape (..., 18) in rad/s
    Returns:
        Normalized velocities, shape (..., 18) clipped to [-1, 1]
    """
    return np.clip(raw_vel / VEL_SCALE, -1.0, 1.0).astype(np.float32)


def normalize_fingertip_z(raw_z: np.ndarray) -> np.ndarray:
    """Normalize fingertip-wrist Z offsets to ~[-1, 1].

    Args:
        raw_z: shape (..., 5) in metres
    Returns:
        Normalized Z, shape (..., 5) clipped to [-1, 1]
    """
    return np.clip(raw_z / FINGERTIP_Z_SCALE, -1.0, 1.0).astype(np.float32)


                                                                               
                              
                                                                               

def compute_hand_features(
    angles: np.ndarray,
    velocities: np.ndarray,
    fingertip_z: np.ndarray,
) -> np.ndarray:
    """Build the 41-dim normalised feature vector for one hand.

    Args:
        angles:      (18,) raw joint angles in radians
        velocities:  (18,) raw joint angular velocities in rad/s
        fingertip_z: (5,)  fingertip Z minus wrist Z, in metres
    Returns:
        (41,) float32 feature vector
    """
    norm_a = normalize_angles(angles)
    norm_v = normalize_velocities(velocities)
    norm_z = normalize_fingertip_z(fingertip_z)
    return np.concatenate([norm_a, norm_v, norm_z]).astype(np.float32)


def get_hand_feature_dim() -> int:
    """Per-hand feature dimension (41)."""
    return HAND_FEATURE_DIM


                                                             
def get_feature_dim() -> int:
    return HAND_FEATURE_DIM


                                                                               
                       
                                                                               

def extract_angles_array(angle_dicts: List[dict]) -> np.ndarray:
    """Convert a list of {joint_name: angle} dicts to a (T, 18) array.

    Only the 18 FEATURE_JOINTS are extracted, in order.
    """
    T = len(angle_dicts)
    arr = np.zeros((T, NUM_ANGLE_FEATURES), dtype=np.float32)
    for t, d in enumerate(angle_dicts):
        for j, jname in enumerate(FEATURE_JOINTS):
            arr[t, j] = d.get(jname, 0.0)
    return arr


def compute_finite_diff_velocity(angles: np.ndarray, dt: float) -> np.ndarray:
    """Compute angular velocities via central finite differences.

    Args:
        angles: (T, 18) raw joint angles
        dt: time step between frames (seconds)
    Returns:
        (T, 18) velocities in rad/s.  First/last frame use forward/backward diff.
    """
    T = angles.shape[0]
    vel = np.zeros_like(angles)
    if T < 2:
        return vel
                                     
    vel[1:-1] = (angles[2:] - angles[:-2]) / (2.0 * dt)
                                      
    vel[0] = (angles[1] - angles[0]) / dt
    vel[-1] = (angles[-1] - angles[-2]) / dt
    return vel.astype(np.float32)


def build_expert_transition_pairs(
    features: np.ndarray,
    episode_ends: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (phi_s, phi_s_next) pairs from expert features.

    Args:
        features: (T, D) per-hand features
        episode_ends: optional indices where episodes end (exclusive).
    Returns:
        (phi_s, phi_s_next) each (N, D)
    """
    if episode_ends is None:
        return features[:-1].astype(np.float32), features[1:].astype(np.float32)

    phi_s_list, phi_next_list = [], []
    prev = 0
    for end in episode_ends:
        if end > prev + 1:
            phi_s_list.append(features[prev:end - 1])
            phi_next_list.append(features[prev + 1:end])
        prev = end
    return (
        np.concatenate(phi_s_list).astype(np.float32),
        np.concatenate(phi_next_list).astype(np.float32),
    )


def load_expert_hand_npy(npy_path: str) -> np.ndarray:
    """Load a per-hand expert feature file.

    Returns:
        (T, 41) float32 array
    """
    data = np.load(npy_path).astype(np.float32)
    assert data.ndim == 2 and data.shape[1] == HAND_FEATURE_DIM, (
        f"Expected shape (T, {HAND_FEATURE_DIM}), got {data.shape}"
    )
    return data


def _parse_song_spec(spec: str) -> Tuple[str, int]:
    """Parse 'name*N' into (name, N). If no '*N', repeat=1."""
    if "*" in spec:
        name, n = spec.rsplit("*", 1)
        return name.strip(), max(1, int(n))
    return spec.strip(), 1


def load_all_expert_hand_features(
    data_dir: str,
    song_names: Optional[List[str]] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Load *_left.npy / *_right.npy from data_dir.

    All hand samples are pooled into a single buffer (the discriminator is
    shared-weight and treats left/right identically).

    Song names support a ``name*N`` syntax to repeat a song N times,
    e.g. ``["improvised*3", ""]``.

    Args:
        data_dir: directory containing per-hand .npy files.
        song_names: if provided, only load files whose stem starts with one
            of these names.  If ``None``, load everything.
        verbose: print per-file info.

    Returns:
        (hand_phi_s, hand_phi_s_next, n_left) — combined expert transition
            pairs from both hands across all songs.  Each shape (N, dim).
            n_left is the number of left-hand transitions (they come first).
    """
    data_path = Path(data_dir)

    if song_names is not None:
        left_files, right_files = [], []
        repeats_left, repeats_right = [], []
        for raw in song_names:
            name, rep = _parse_song_spec(raw)
            lf = data_path / f"{name}_left.npy"
            rf = data_path / f"{name}_right.npy"
            if lf.exists():
                left_files.append(lf)
                repeats_left.append(rep)
            if rf.exists():
                right_files.append(rf)
                repeats_right.append(rep)
    else:
        left_files = sorted(data_path.glob("*_left.npy"))
        right_files = sorted(data_path.glob("*_right.npy"))
        repeats_left = [1] * len(left_files)
        repeats_right = [1] * len(right_files)

    if len(left_files) == 0 and len(right_files) == 0:
        raise FileNotFoundError(f"No *_left.npy / *_right.npy found in {data_dir}")

    all_phi_s, all_phi_next = [], []
    total_transitions = 0
    n_left_transitions = 0

    for lf, rep in zip(left_files, repeats_left):
        feats = load_expert_hand_npy(str(lf))
        ps, pn = build_expert_transition_pairs(feats)
        for _ in range(rep):
            all_phi_s.append(ps)
            all_phi_next.append(pn)
        n_left_transitions += ps.shape[0] * rep
        total_transitions += ps.shape[0] * rep
        if verbose:
            suffix = f" x{rep}" if rep > 1 else ""
            print(f"  [expert] {lf.name}: {feats.shape[0]} frames, {ps.shape[0]} transitions{suffix}")

    for rf, rep in zip(right_files, repeats_right):
        feats = load_expert_hand_npy(str(rf))
        ps, pn = build_expert_transition_pairs(feats)
        for _ in range(rep):
            all_phi_s.append(ps)
            all_phi_next.append(pn)
        total_transitions += ps.shape[0] * rep
        if verbose:
            suffix = f" x{rep}" if rep > 1 else ""
            print(f"  [expert] {rf.name}: {feats.shape[0]} frames, {ps.shape[0]} transitions{suffix}")

    hand_phi_s = np.concatenate(all_phi_s, axis=0)
    hand_phi_next = np.concatenate(all_phi_next, axis=0)

    if verbose:
        print(f"  [expert] Total: {total_transitions} hand transitions "
              f"(left={n_left_transitions}, right={total_transitions - n_left_transitions}, "
              f"dim={hand_phi_s.shape[1]})")

    return hand_phi_s, hand_phi_next, n_left_transitions


                                                                               
                            
                                                                               

def compute_discriminator_input(phi_s: np.ndarray, phi_s_next: np.ndarray) -> np.ndarray:
    """Concatenate consecutive features for discriminator.

    Args:
        phi_s:      (..., 41) current features
        phi_s_next: (..., 41) next features
    Returns:
        (..., 82)
    """
    return np.concatenate([phi_s, phi_s_next], axis=-1).astype(np.float32)
