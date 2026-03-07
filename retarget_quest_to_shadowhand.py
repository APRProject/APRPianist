#!/usr/bin/env python3
"""
Vector Bone Retargeting: MetaQuest 3 hand tracking → Shadow Hand Piano (MuJoCo)

Reads Quest hand-tracking CSV captured from MetaQuest 3, computes Shadow Hand
joint angles using vector-bone retargeting, and renders a verification video
in the MuJoCo piano environment.

Usage:
    conda activate pianomime
    python retarget_quest_to_shadowhand.py
"""

import os

os.environ["MUJOCO_GL"] = "egl"

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import mujoco
import imageio
from scipy.spatial.transform import Rotation
from scipy.ndimage import uniform_filter1d
from tqdm import tqdm

from dm_control import composer, mjcf
from robopianist.models.hands.shadow_hand import ShadowHand
from robopianist.models.hands.base import HandSide
from robopianist.models.piano.piano import Piano
from robopianist.models.arenas.stage import Stage

DEFAULT_CSV = PROJECT_ROOT / "dataapr" / "improvised.csv"

JOINT_RANGES = {
    "WRJ2": (-0.523599, 0.174533),
    "WRJ1": (-0.698132, 0.488692),
    "THJ5": (-1.0472, 1.0472),
    "THJ4": (0.0, 1.22173),
    "THJ3": (-0.20944, 0.20944),
    "THJ2": (-0.698132, 0.698132),
    "THJ1": (-0.261799, 1.5708),
    "FFJ4": (-0.349066, 0.349066),
    "FFJ3": (-0.261799, 1.5708),
    "FFJ2": (0.0, 1.5708),
    "FFJ1": (0.0, 1.5708),
    "MFJ4": (-0.349066, 0.349066),
    "MFJ3": (-0.261799, 1.5708),
    "MFJ2": (0.0, 1.5708),
    "MFJ1": (0.0, 1.5708),
    "RFJ4": (-0.349066, 0.349066),
    "RFJ3": (-0.261799, 1.5708),
    "RFJ2": (0.0, 1.5708),
    "RFJ1": (0.0, 1.5708),
    "LFJ5": (0.0, 0.785398),
    "LFJ4": (-0.349066, 0.349066),
    "LFJ3": (-0.261799, 1.5708),
    "LFJ2": (0.0, 1.5708),
    "LFJ1": (0.0, 1.5708),
}


                                                                              
                          
                                                                              


def parse_quest_csv(csv_path):
    """Parse MetaQuest 3 hand tracking CSV.

    Returns per-frame dicts with positions and quaternions for each joint,
    plus per-frame timestamps (seconds).
    """
    df = pd.read_csv(csv_path)
    frames = sorted(df["frame"].unique())

    left_frames = []
    right_frames = []
    timestamps = []

    for fid in frames:
        fdf = df[df["frame"] == fid]
        t_val = float(fdf["t"].iloc[0])

        got_left = got_right = False
        for hand_id, storage in [("L", left_frames), ("R", right_frames)]:
            hdf = fdf[fdf["hand"] == hand_id]
            if len(hdf) < 26:
                continue
            joints = {}
            for _, row in hdf.iterrows():
                joints[row["joint"]] = {
                    "pos": np.array(
                        [row["posx"], row["posy"], row["posz"]], dtype=np.float64
                    ),
                    "quat": np.array(
                        [row["rotx"], row["roty"], row["rotz"], row["rotw"]],
                        dtype=np.float64,
                    ),
                }
            if len(joints) == 26:
                storage.append(joints)
                if hand_id == "L":
                    got_left = True
                else:
                    got_right = True

        if got_left and got_right:
            timestamps.append(t_val)

    return left_frames, right_frames, timestamps


def get_pos(frame):
    """Extract position-only dict from a frame with pos+quat data."""
    return {k: v["pos"] for k, v in frame.items()}


                                                                              
                            
                                                                              


def _safe_norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else np.zeros_like(v)


def _angle_between(v1, v2):
    """Unsigned angle between two vectors in [0, pi]."""
    d = np.dot(_safe_norm(v1), _safe_norm(v2))
    return np.arccos(np.clip(d, -1.0, 1.0))


def _signed_angle(v1, v2, axis):
    """Signed angle from v1 toward v2, positive in the direction of axis."""
    c = np.cross(v1, v2)
    d = np.dot(v1, v2)
    ang = np.arctan2(np.linalg.norm(c), d)
    s = np.sign(np.dot(c, axis))
    return ang * (s if s != 0 else 1.0)


def _signed_flex(bone_parent, bone_child, flex_axis):
    """Signed flexion angle: positive when child bends toward flex_axis side."""
    return _signed_angle(bone_parent, bone_child, flex_axis)


def _compute_palm_frame(pos, hand_side):
    """Build palm coordinate frame.

    Returns (forward, lateral, normal):
      forward:  wrist → palm direction (roughly up the forearm into the hand)
      normal:   dorsal surface normal (out of the back of the hand)
      lateral:  along the knuckle line (thumb→pinky for R, pinky→thumb for L)
    """
    fwd = _safe_norm(pos["Palm"] - pos["Wrist"])

                                                            
    idx_prox = pos["IndexProximal"]
    ring_prox = pos["RingProximal"]
    knuckle_dir = _safe_norm(ring_prox - idx_prox)

    if hand_side == "R":
                                                                                           
        normal = _safe_norm(np.cross(fwd, knuckle_dir))
    else:
        normal = _safe_norm(np.cross(knuckle_dir, fwd))

    lateral = _safe_norm(np.cross(normal, fwd))
    return fwd, lateral, normal


def _retarget_wrist(frame, ref_frame, hand_side):
    """Compute WRJ1 and WRJ2 from Quest wrist quaternions.

    WRJ2 = yaw (ulnar/radial deviation)
    WRJ1 = flexion/extension
    """
    cur_q = frame["Wrist"]["quat"]                
    ref_q = ref_frame["Wrist"]["quat"]

    cur_rot = Rotation.from_quat(cur_q)
    ref_rot = Rotation.from_quat(ref_q)

                                                 
    rel = ref_rot.inv() * cur_rot
                                                     
    yaw, pitch, roll = rel.as_euler("YXZ", degrees=False)

    wrj2 = yaw * 0.8                           
    wrj1 = pitch * 0.8                     

                                                                               
                                                                            
                                                                              
                              
     
                                                                             
                                                                          
              
    if hand_side == "L":
        wrj2 = -wrj2

    return wrj2, wrj1


def _retarget_regular_finger(pos, chain, palm_fwd, palm_normal, palm_lateral, hand_side):
    """Retarget finger flexion only. Abduction fixed at 0."""
    p = [pos[j] for j in chain]
    bones = [p[i + 1] - p[i] for i in range(len(p) - 1)]

    mcp_flex = _angle_between(bones[0], bones[1])
    pip_flex = _angle_between(bones[1], bones[2])
    dip_flex = _angle_between(bones[2], bones[3])

    return 0.0, mcp_flex, pip_flex, dip_flex


def _retarget_thumb(pos, ref_pos, palm_fwd, palm_normal, palm_lateral, hand_side):
    """Retarget thumb joints THJ5..THJ1 using vector bone method.

    Key insight: transform all bone directions into the LOCAL palm coordinate
    frame before comparing with the reference. This eliminates bias from
    overall hand movement/rotation.
    """
    b1 = pos["ThumbProximal"] - pos["ThumbMetacarpal"]
    b2 = pos["ThumbDistal"] - pos["ThumbProximal"]
    b3 = pos["ThumbTip"] - pos["ThumbDistal"]

    ref_b1 = ref_pos["ThumbProximal"] - ref_pos["ThumbMetacarpal"]
    ref_b2 = ref_pos["ThumbDistal"] - ref_pos["ThumbProximal"]
    ref_fwd, ref_lat, ref_norm = _compute_palm_frame(ref_pos, hand_side)

    def _to_local(v, fwd, lat, norm):
        """Transform world vector into palm-local coordinates [fwd, lat, norm]."""
        return np.array([np.dot(v, fwd), np.dot(v, lat), np.dot(v, norm)])

                                                             
    b1_L = _to_local(b1, palm_fwd, palm_lateral, palm_normal)
    ref_b1_L = _to_local(ref_b1, ref_fwd, ref_lat, ref_norm)

    b2_L = _to_local(b2, palm_fwd, palm_lateral, palm_normal)
    ref_b2_L = _to_local(ref_b2, ref_fwd, ref_lat, ref_norm)

                                                                    
                                                              
    cur_angle_5 = np.arctan2(b1_L[1], b1_L[0])
    ref_angle_5 = np.arctan2(ref_b1_L[1], ref_b1_L[0])
    thj5 = (cur_angle_5 - ref_angle_5) * 0.5

                                                                      
    prox_angle = _angle_between(b1, b2) * 2.0
    thj4 = prox_angle * 0.55
    thj2 = prox_angle * 0.45

                        
    cur_elev = np.arctan2(b1_L[2], np.sqrt(b1_L[0] ** 2 + b1_L[1] ** 2))
    ref_elev = np.arctan2(ref_b1_L[2], np.sqrt(ref_b1_L[0] ** 2 + ref_b1_L[1] ** 2))
    thj3 = (cur_elev - ref_elev) * 0.4

                          
    thj1 = _angle_between(b2, b3) * 3.0

    return thj5, thj4, thj3, thj2, thj1


def retarget_frame(frame, hand_side, ref_frame):
    """Retarget one Quest frame → Shadow Hand joint angle dict."""
    pos = get_pos(frame)
    ref_pos = get_pos(ref_frame)

    fwd, lat, norm = _compute_palm_frame(pos, hand_side)

    angles = {}

                     
    angles["WRJ2"], angles["WRJ1"] = _retarget_wrist(frame, ref_frame, hand_side)

                               
    finger_defs = [
        (["IndexMetacarpal", "IndexProximal", "IndexIntermediate",
          "IndexDistal", "IndexTip"], "FFJ4", "FFJ3", "FFJ2", "FFJ1"),
        (["MiddleMetacarpal", "MiddleProximal", "MiddleIntermediate",
          "MiddleDistal", "MiddleTip"], "MFJ4", "MFJ3", "MFJ2", "MFJ1"),
        (["RingMetacarpal", "RingProximal", "RingIntermediate",
          "RingDistal", "RingTip"], "RFJ4", "RFJ3", "RFJ2", "RFJ1"),
        (["LittleMetacarpal", "LittleProximal", "LittleIntermediate",
          "LittleDistal", "LittleTip"], "LFJ4", "LFJ3", "LFJ2", "LFJ1"),
    ]

    for chain, abd_j, mcp_j, pip_j, dip_j in finger_defs:
        abd, mcp, pip, dip = _retarget_regular_finger(
            pos, chain, fwd, norm, lat, hand_side
        )
        angles[abd_j] = abd
        angles[mcp_j] = mcp
        angles[pip_j] = pip
        angles[dip_j] = dip

    angles["LFJ5"] = 0.0

                     
    thj5, thj4, thj3, thj2, thj1 = _retarget_thumb(
        pos, ref_pos, fwd, norm, lat, hand_side
    )
    angles["THJ5"] = thj5
    angles["THJ4"] = thj4
    angles["THJ3"] = thj3
    angles["THJ2"] = thj2
    angles["THJ1"] = thj1

    return angles


def clamp_to_ranges(angles):
    out = {}
    for k, v in angles.items():
        if k in JOINT_RANGES:
            lo, hi = JOINT_RANGES[k]
            out[k] = float(np.clip(v, lo, hi))
        else:
            out[k] = float(v)
    return out


def normalize_finger_angles(angles_list):
    """Center each flex joint on a natural target and amplify dynamics.

    For each joint: new = target + (raw - median) * GAIN
    This ensures both hands look the same at rest, with amplified motion.
    """
    GAIN = 2.0
    targets = {
        "FFJ3": 0.52, "FFJ2": 0.55, "FFJ1": 0.22,
        "MFJ3": 0.45, "MFJ2": 0.55, "MFJ1": 0.22,
        "RFJ3": 0.40, "RFJ2": 0.55, "RFJ1": 0.22,
        "LFJ3": 0.35, "LFJ2": 0.50, "LFJ1": 0.22,
    }

    for jname, target in targets.items():
        vals = np.array([a[jname] for a in angles_list])
        median = np.median(vals)
        for a in angles_list:
            a[jname] = target + (a[jname] - median) * GAIN

    for a in angles_list:
        for k in a:
            if k in JOINT_RANGES:
                lo, hi = JOINT_RANGES[k]
                a[k] = float(np.clip(a[k], lo, hi))

    return angles_list


def smooth_trajectory(angle_list, window=5):
    """Temporal smoothing with a small window to preserve dynamics."""
    if len(angle_list) < window:
        return angle_list

    keys = list(angle_list[0].keys())
    arr = np.array([[f[k] for k in keys] for f in angle_list])
    smoothed = uniform_filter1d(arr, size=window, axis=0)

    result = []
    for i in range(len(angle_list)):
        d = {k: smoothed[i, j] for j, k in enumerate(keys)}
        result.append(clamp_to_ranges(d))
    return result


                                                                              
                                              
                                                                              
 
                                                             
                                                                  
                                                          
                                                      
                                  
 
                                                                           


def compute_forearm_trajectory(frames, hand_side, n_frames):
    """Map Quest wrist positions to forearm slide DOFs."""
    wrist_pos = np.array([get_pos(f)["Wrist"] for f in frames[:n_frames]])

                                  
    ref = wrist_pos[0]
    delta = wrist_pos - ref

                                    
                                                              
    tx_scale = 2.5
    tx = delta[:, 0] * tx_scale

                                     
                                                    
    tz_scale = 0.6
    tz = delta[:, 1] * tz_scale

                                                                                            
    ty_scale = 0.5
    ty = -delta[:, 2] * ty_scale

                           
    tx = np.clip(tx, -1.0, 1.0)
    ty = np.clip(ty, -0.1, 0.1)
    tz = np.clip(tz, -0.04, 0.0)

                     
    tx = uniform_filter1d(tx, size=5)
    ty = uniform_filter1d(ty, size=5)
    tz = uniform_filter1d(tz, size=5)

    return tx, ty, tz


                                                                              
                       
                                                                              


class RetargetViewerTask(composer.Task):
    """Minimal composer task: Shadow Hands + Piano, no rewards or MIDI."""

    def __init__(self):
        self._arena = Stage()

        self._piano = Piano(change_color_on_activation=False)
        self._arena.attach(self._piano)
        self._piano.mjcf_model.default.geom.solref = (0.01, 1)

                                        
        getattr(self._arena.mjcf_model.visual, "global").offwidth = 1280
        getattr(self._arena.mjcf_model.visual, "global").offheight = 720

        quat = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        quat /= np.linalg.norm(quat)

        self._right_hand = ShadowHand(side=HandSide.RIGHT)
        self._right_hand.root_body.pos = (0.4, 0.15, 0.13)
        self._right_hand.root_body.quat = quat

        self._left_hand = ShadowHand(side=HandSide.LEFT)
        self._left_hand.root_body.pos = (0.4, -0.15, 0.13)
        self._left_hand.root_body.quat = quat

        self._arena.attach(self._right_hand)
        self._arena.attach(self._left_hand)

        self.set_timesteps(control_timestep=0.05, physics_timestep=0.005)

    @property
    def root_entity(self):
        return self._arena

    @property
    def task_observables(self):
        return {}

    def get_reward(self, physics):
        return 0.0


def build_joint_map(physics):
    """Build mapping from short joint names to full compiled names."""
    all_names = [
        physics.model.id2name(i, "joint") for i in range(physics.model.njnt)
    ]

    rh_map = {}
    lh_map = {}

    for full_name in all_names:
        for short in JOINT_RANGES:
            if f"rh_{short}" in full_name and short not in rh_map:
                rh_map[short] = full_name
            elif f"lh_{short}" in full_name and short not in lh_map:
                lh_map[short] = full_name

        if "forearm_tx" in full_name:
            target = rh_map if "rh_" in full_name else lh_map
            target["forearm_tx"] = full_name
        elif "forearm_ty" in full_name:
            target = rh_map if "rh_" in full_name else lh_map
            target["forearm_ty"] = full_name
        elif "forearm_tz" in full_name:
            target = rh_map if "rh_" in full_name else lh_map
            target["forearm_tz"] = full_name

    return rh_map, lh_map


                                                                              
                                  
                                                                              

                                                                              
_AMP_FEATURE_JOINTS = [
    "WRJ1", "WRJ2",
    "THJ5", "THJ4", "THJ2", "THJ1",
    "FFJ3", "FFJ2", "FFJ1",
    "MFJ3", "MFJ2", "MFJ1",
    "RFJ3", "RFJ2", "RFJ1",
    "LFJ3", "LFJ2", "LFJ1",
]

_AMP_JOINT_RANGES = {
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

_AMP_ANGLE_MINS = np.array([_AMP_JOINT_RANGES[j][0] for j in _AMP_FEATURE_JOINTS], dtype=np.float32)
_AMP_ANGLE_MAXS = np.array([_AMP_JOINT_RANGES[j][1] for j in _AMP_FEATURE_JOINTS], dtype=np.float32)
_AMP_ANGLE_RANGES = _AMP_ANGLE_MAXS - _AMP_ANGLE_MINS
_AMP_VEL_SCALE = 5.0
_AMP_Z_SCALE = 0.1


def _save_amp_expert_features(
    csv_path, left_angles, right_angles, timestamps,
    task, physics, rh_map, lh_map, n_frames,
):
    """Extract per-hand APR features and save as .npy files.

    For each hand, saves a (T, 41) array:
      [0:18]  normalized joint angles
      [18:36] normalized joint angular velocities (rad/s)
      [36:41] normalized fingertip Z relative to wrist
    """
    n_joints = len(_AMP_FEATURE_JOINTS)

                                                                         
    CONTROL_DT = 0.05                                      

    if len(timestamps) >= 2:
        csv_dt = float(np.median(np.diff(timestamps[:n_frames])))
    else:
        csv_dt = 1.0 / 30.0
    stride = max(1, round(CONTROL_DT / csv_dt))
    sample_idx = np.arange(0, n_frames, stride)
    n_sub = len(sample_idx)

    print(f"      Stride={stride} (CSV ~{1/csv_dt:.0f}Hz → {1/CONTROL_DT:.0f}Hz), "
          f"{n_frames} frames → {n_sub} frames")

                                                                       
    left_ang = np.zeros((n_sub, n_joints), dtype=np.float32)
    right_ang = np.zeros((n_sub, n_joints), dtype=np.float32)
    for si, fi in enumerate(sample_idx):
        for j, jname in enumerate(_AMP_FEATURE_JOINTS):
            left_ang[si, j] = left_angles[fi].get(jname, 0.0)
            right_ang[si, j] = right_angles[fi].get(jname, 0.0)

                                                                 
                                                                         
                                                                                
    _ALIGN_WRIST_JOINTS = {"WRJ1", "WRJ2"}
    _ALIGN_THRESHOLD_RAD = np.radians(3.0)
    for j, jname in enumerate(_AMP_FEATURE_JOINTS):
        if jname not in _ALIGN_WRIST_JOINTS:
            continue
        l_mean = left_ang[:, j].mean()
        r_mean = right_ang[:, j].mean()
        offset = l_mean - r_mean
        if abs(offset) > _ALIGN_THRESHOLD_RAD:
            right_ang[:, j] += offset
            lo, hi = _AMP_JOINT_RANGES[jname]
            right_ang[:, j] = np.clip(right_ang[:, j], lo, hi)
            print(f"      Align RIGHT {jname:>5s} by {np.degrees(offset):>+7.2f}° "
                  f"(R {np.degrees(r_mean):>+.1f}° → L {np.degrees(l_mean):>+.1f}°)")

                                                                         
    def _finite_diff_vel(angles, dt):
        T = angles.shape[0]
        vel = np.zeros_like(angles)
        if T < 2:
            return vel
        vel[1:-1] = (angles[2:] - angles[:-2]) / (2.0 * dt)
        vel[0] = (angles[1] - angles[0]) / dt
        vel[-1] = (angles[-1] - angles[-2]) / dt
        return vel

    left_vel = _finite_diff_vel(left_ang, CONTROL_DT)
    right_vel = _finite_diff_vel(right_ang, CONTROL_DT)

                                                                
                                                                      
                                           
    left_ftip_z = np.zeros((n_sub, 5), dtype=np.float32)
    right_ftip_z = np.zeros((n_sub, 5), dtype=np.float32)

    rh_hand = task._right_hand
    lh_hand = task._left_hand

    for si in tqdm(range(n_sub), total=n_sub,
                   desc="      MuJoCo fingertip Z", unit="frame"):
        fi = sample_idx[si]
                                                                         
                                                         
        for short_name, val in right_angles[fi].items():
            if short_name in rh_map:
                physics.named.data.qpos[rh_map[short_name]] = val
        for short_name, val in left_angles[fi].items():
            if short_name in lh_map:
                physics.named.data.qpos[lh_map[short_name]] = val
                                            
        for j, jname in enumerate(_AMP_FEATURE_JOINTS):
            if jname in _ALIGN_WRIST_JOINTS:
                if jname in rh_map:
                    physics.named.data.qpos[rh_map[jname]] = right_ang[si, j]

        mujoco.mj_forward(physics.model.ptr, physics.data.ptr)

        try:
            rh_wrist_z = physics.named.data.site_xpos["rh_shadow_hand/wrist_site"][2]
            rh_ftip_xpos = np.array(physics.bind(rh_hand.fingertip_sites).xpos)
            right_ftip_z[si] = rh_ftip_xpos[:, 2] - rh_wrist_z
        except Exception:
            pass

        try:
            lh_wrist_z = physics.named.data.site_xpos["lh_shadow_hand/wrist_site"][2]
            lh_ftip_xpos = np.array(physics.bind(lh_hand.fingertip_sites).xpos)
            left_ftip_z[si] = lh_ftip_xpos[:, 2] - lh_wrist_z
        except Exception:
            pass

                                       
    def _build_features(angles, velocities, ftip_z):
        norm_a = np.clip((angles - _AMP_ANGLE_MINS) / _AMP_ANGLE_RANGES, 0.0, 1.0)
        norm_v = np.clip(velocities / _AMP_VEL_SCALE, -1.0, 1.0)
        norm_z = np.clip(ftip_z / _AMP_Z_SCALE, -1.0, 1.0)
        return np.concatenate([norm_a, norm_v, norm_z], axis=1).astype(np.float32)

    left_features = _build_features(left_ang, left_vel, left_ftip_z)
    right_features = _build_features(right_ang, right_vel, right_ftip_z)

                  
    stem = csv_path.stem
    left_path = PROJECT_ROOT / "dataapr" / f"{stem}_left.npy"
    right_path = PROJECT_ROOT / "dataapr" / f"{stem}_right.npy"

    np.save(str(left_path), left_features)
    np.save(str(right_path), right_features)

    print(f"      Left  features: {left_features.shape} → {left_path.name}")
    print(f"      Right features: {right_features.shape} → {right_path.name}")
    print(f"      Expert dt: {CONTROL_DT*1000:.0f}ms, stride={stride}, matches simulation {1/CONTROL_DT:.0f}Hz")

                 
    for name, feats in [("Left", left_features), ("Right", right_features)]:
        print(f"      {name} stats: angles [{feats[:,:18].min():.3f}, {feats[:,:18].max():.3f}]  "
              f"vels [{feats[:,18:36].min():.3f}, {feats[:,18:36].max():.3f}]  "
              f"ftipZ [{feats[:,36:].min():.3f}, {feats[:,36:].max():.3f}]")


                                                                              
                  
                                                                              


def process_csv(csv_path):
    """Process a single CSV file: retarget, save APR expert features, render video."""
    csv_path = Path(csv_path)
    output_video = PROJECT_ROOT / f"retarget_{csv_path.stem}_output.mp4"

    print("=" * 70)
    print(f"  Retarget: {csv_path.name}")
    print("=" * 70)

                                 
    print("\n[1/6] Parsing MetaQuest 3 CSV...")
    left_frames, right_frames, timestamps = parse_quest_csv(csv_path)
    print(f"      Left hand:  {len(left_frames)} frames")
    print(f"      Right hand: {len(right_frames)} frames")
    print(f"      Timestamps: {len(timestamps)} frames")

    n_frames = min(len(left_frames), len(right_frames))
    if n_frames == 0:
        print("ERROR: No valid frames found.")
        return

                                            
    print("\n[2/6] Running vector bone retargeting...")
    left_ref = left_frames[0]
    right_ref = right_frames[0]

    left_angles = []
    right_angles = []

    for i in tqdm(range(n_frames), desc="      Retargeting", unit="frame"):
        la = retarget_frame(left_frames[i], "L", left_ref)
        la = clamp_to_ranges(la)
        left_angles.append(la)

        ra = retarget_frame(right_frames[i], "R", right_ref)
        ra = clamp_to_ranges(ra)
        right_angles.append(ra)

    left_angles = normalize_finger_angles(left_angles)
    right_angles = normalize_finger_angles(right_angles)
    left_angles = smooth_trajectory(left_angles, window=5)
    right_angles = smooth_trajectory(right_angles, window=5)
    print(f"      Retargeted, normalized, and smoothed {n_frames} frames")

                 
    arr = {k: np.array([f[k] for f in right_angles]) for k in right_angles[0].keys()}
    print("      Right hand angle ranges:")
    for k in sorted(arr.keys()):
        v = arr[k]
        lo, hi = JOINT_RANGES.get(k, (-9, 9))
        print(
            f"        {k:6s}: [{np.degrees(v.min()):+6.1f}°, {np.degrees(v.max()):+6.1f}°] "
            f"std={np.degrees(v.std()):5.1f}° (limit [{np.degrees(lo):+.0f}°,{np.degrees(hi):+.0f}°])"
        )

                                          
    print("\n[3/6] Building MuJoCo scene...")
    task = RetargetViewerTask()
    env = composer.Environment(task, strip_singleton_obs_buffer_dim=True)
    physics = env.physics

    rh_map, lh_map = build_joint_map(physics)
    print(f"      Right hand joint map: {len(rh_map)} entries")
    print(f"      Left  hand joint map: {len(lh_map)} entries")

                                           
    print("\n[4/6] Forearm: keeping arms stationary")

                                                
    print("\n[5/6] Extracting and saving APR expert features...")
    _save_amp_expert_features(
        csv_path, left_angles, right_angles, timestamps,
        task, physics, rh_map, lh_map, n_frames,
    )

                                    
    print("\n[6/6] Rendering video...")

    video_fps = 30
    step = max(1, int(round(n_frames / (23.0 * video_fps))))
    frame_indices = list(range(0, n_frames, step))
    print(f"      Rendering {len(frame_indices)} frames at {video_fps} fps (step={step})")

    WIDTH, HEIGHT = 1280, 720

                                                      
    cam_id = -1
    for i in range(physics.model.ncam):
        name = physics.model.id2name(i, "camera")
        if "closeup" in name:
            cam_id = i
            break
    print(f"      Camera: id={cam_id}")

    video_frames = []

    for fi in tqdm(frame_indices, desc="      Rendering", unit="frame"):
        for short_name, val in right_angles[fi].items():
            if short_name in rh_map:
                physics.named.data.qpos[rh_map[short_name]] = val

        for short_name, val in left_angles[fi].items():
            if short_name in lh_map:
                physics.named.data.qpos[lh_map[short_name]] = val

        mujoco.mj_forward(physics.model.ptr, physics.data.ptr)

        frame = physics.render(height=HEIGHT, width=WIDTH, camera_id=cam_id)
        video_frames.append(frame.copy())

    print(f"      Rendered {len(video_frames)} frames")

    print(f"\n      Saving video → {output_video}")
    writer = imageio.get_writer(str(output_video), fps=video_fps, quality=8)
    for frame in video_frames:
        writer.append_data(frame)
    writer.close()

    print(f"\n{'=' * 70}")
    print(f"  DONE! Video saved to: {output_video}")
    print(f"  Duration: {len(video_frames) / video_fps:.1f} seconds")
    print(f"{'=' * 70}\n")


def main():
    if len(sys.argv) > 1:
        csv_files = [Path(p) for p in sys.argv[1:]]
    else:
        csv_files = sorted((PROJECT_ROOT / "dataapr").glob("*.csv"))

    for csv_path in csv_files:
        process_csv(csv_path)


if __name__ == "__main__":
    main()
