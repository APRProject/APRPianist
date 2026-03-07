"""
APR Environment Wrapper (v2): Per-Hand Joint-Angle Feature Extraction.

Extracts per-hand features Φ_left(s) and Φ_right(s) from MuJoCo physics at
each step and places them into the info dict.  Each feature vector is 41-dim:
  [0:18]  normalized joint angles
  [18:36] normalized joint angular velocities
  [36:41] normalized fingertip Z relative to wrist
"""

import collections
from typing import Optional, Dict, Tuple

import dm_env
import numpy as np
from dm_env_wrappers import EnvironmentWrapper

from apr.apr_utils import (
    FEATURE_JOINTS,
    HAND_FEATURE_DIM,
    normalize_angles,
    normalize_velocities,
    normalize_fingertip_z,
)


def _build_joint_name_map(physics, prefix: str) -> Dict[str, str]:
    """Build mapping from short joint name → full qpos/qvel name for one hand.

    Uses ``physics.named.data.qpos`` to probe joint names instead of
    ``physics.model`` which may hold a dead weak-reference proxy after
    ``SubprocVecEnv`` fork.

    Args:
        physics: MuJoCo physics object.
        prefix: ``'rh_'`` or ``'lh_'``.
    Returns:
        Dict like ``{'WRJ1': 'rh_shadow_hand/rh_WRJ1', ...}``
    """
    mapping: Dict[str, str] = {}
    for short in FEATURE_JOINTS:
        candidate = f"{prefix}shadow_hand/{prefix}{short}"
        try:
            physics.named.data.qpos[candidate]
            mapping[short] = candidate
        except (KeyError, IndexError, ValueError):
            pass
    return mapping


def _extract_hand_features(
    physics,
    joint_map: Dict[str, str],
    fingertip_sites,
    wrist_site_name: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract raw (un-normalised) per-hand components from physics.

    Returns:
        angles:      (18,) joint angles in rad
        velocities:  (18,) joint angular velocities in rad/s
        fingertip_z: (5,)  fingertip Z - wrist Z in metres
    """
    n_joints = len(FEATURE_JOINTS)

    angles = np.zeros(n_joints, dtype=np.float32)
    velocities = np.zeros(n_joints, dtype=np.float32)

    for j, short in enumerate(FEATURE_JOINTS):
        full = joint_map.get(short)
        if full is not None:
            raw_q = physics.named.data.qpos[full]
            raw_v = physics.named.data.qvel[full]
            angles[j] = raw_q.item() if hasattr(raw_q, "item") else float(raw_q)
            velocities[j] = raw_v.item() if hasattr(raw_v, "item") else float(raw_v)

                                   
    try:
        wrist_z = physics.named.data.site_xpos[wrist_site_name][2]
    except KeyError:
        wrist_z = 0.0

    ftip_xpos = np.array(physics.bind(fingertip_sites).xpos)          
    fingertip_z = (ftip_xpos[:, 2] - wrist_z).astype(np.float32)

    return angles, velocities, fingertip_z


MASK_FINGERTIP_Z: bool = False
MASK_VELOCITY: bool = False


def _hand_phi(angles, velocities, fingertip_z) -> np.ndarray:
    """Normalise and concatenate into 41-dim feature."""
    norm_v = normalize_velocities(velocities)
    norm_z = normalize_fingertip_z(fingertip_z)
    if MASK_VELOCITY:
        norm_v = np.zeros_like(norm_v)
    if MASK_FINGERTIP_Z:
        norm_z = np.zeros_like(norm_z)
    return np.concatenate([
        normalize_angles(angles),
        norm_v,
        norm_z,
    ]).astype(np.float32)


                                                                           
                      
                                                                           

class APRWrapper(EnvironmentWrapper):
    """dm_env wrapper that attaches per-hand APR features to observations."""

    def __init__(self, environment: dm_env.Environment) -> None:
        super().__init__(environment)
        self._prev_phi_left: Optional[np.ndarray] = None
        self._prev_phi_right: Optional[np.ndarray] = None

                                                         
        self._lh_map: Optional[Dict[str, str]] = None
        self._rh_map: Optional[Dict[str, str]] = None

        self._wrapped_observation_spec = self._environment.observation_spec()
        self._observation_spec = collections.OrderedDict()
        self._observation_spec.update(self._wrapped_observation_spec)

    def observation_spec(self):
        return self._observation_spec

    def _ensure_maps(self) -> None:
        if self._lh_map is not None:
            return
        physics = self.physics
        self._lh_map = _build_joint_name_map(physics, "lh_")
        self._rh_map = _build_joint_name_map(physics, "rh_")

    def _extract_both(self) -> Tuple[np.ndarray, np.ndarray]:
        physics = self.physics
        task = self.task

        a_l, v_l, z_l = _extract_hand_features(
            physics, self._lh_map,
            task.left_hand.fingertip_sites,
            "lh_shadow_hand/wrist_site",
        )
        a_r, v_r, z_r = _extract_hand_features(
            physics, self._rh_map,
            task.right_hand.fingertip_sites,
            "rh_shadow_hand/wrist_site",
        )
        return _hand_phi(a_l, v_l, z_l), _hand_phi(a_r, v_r, z_r)

    def reset(self) -> dm_env.TimeStep:
        timestep = self._environment.reset()
        self._ensure_maps()
        self._prev_phi_left = None
        self._prev_phi_right = None
        return timestep

    def step(self, action) -> dm_env.TimeStep:
        timestep = self._environment.step(action)
        self._ensure_maps()
        cur_left, cur_right = self._extract_both()

        new_obs = collections.OrderedDict(timestep.observation)
        new_obs["apr_phi_left_s"] = self._prev_phi_left
        new_obs["apr_phi_left_s_next"] = cur_left
        new_obs["apr_phi_right_s"] = self._prev_phi_right
        new_obs["apr_phi_right_s_next"] = cur_right
        new_obs["apr_task_reward"] = timestep.reward

        self._prev_phi_left = cur_left
        self._prev_phi_right = cur_right

        return timestep._replace(observation=new_obs)


                                                                           
                   
                                                                           

class APRGymWrapper:
    """Gym wrapper that places per-hand APR features into ``info``."""

    def __init__(self, env):
        self.env = env
        self._prev_phi_left: Optional[np.ndarray] = None
        self._prev_phi_right: Optional[np.ndarray] = None

        self._dm_env = None                                                 

        self._lh_map: Optional[Dict[str, str]] = None
        self._rh_map: Optional[Dict[str, str]] = None

    @staticmethod
    def _get_dm_env(env):
        cur = env
        while cur is not None:
            if hasattr(cur, "physics") and hasattr(cur, "task"):
                return cur
            cur = getattr(cur, "env", None) or getattr(cur, "_environment", None)
        return env

    def _resolve_dm_env(self):
        if self._dm_env is None:
            self._dm_env = self._get_dm_env(self.env)
        return self._dm_env

    def _ensure_maps(self) -> None:
        if self._lh_map is not None:
            return
        dm = self._resolve_dm_env()
        if not hasattr(dm, "physics"):
            return
        physics = dm.physics
        self._lh_map = _build_joint_name_map(physics, "lh_")
        self._rh_map = _build_joint_name_map(physics, "rh_")

    def _extract_both(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        dm = self._resolve_dm_env()
        if not (hasattr(dm, "physics") and hasattr(dm, "task")):
            z = np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
            return z, z.copy()
        try:
            physics = dm.physics
            task = dm.task
            a_l, v_l, z_l = _extract_hand_features(
                physics, self._lh_map or {},
                task.left_hand.fingertip_sites,
                "lh_shadow_hand/wrist_site",
            )
            a_r, v_r, z_r = _extract_hand_features(
                physics, self._rh_map or {},
                task.right_hand.fingertip_sites,
                "rh_shadow_hand/wrist_site",
            )
            return _hand_phi(a_l, v_l, z_l), _hand_phi(a_r, v_r, z_r)
        except Exception:
            z = np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
            return z, z.copy()

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}
        if info is None:
            info = {}

        self._ensure_maps()
        self._prev_phi_left = None
        self._prev_phi_right = None

        info["apr_phi_left_s"] = None
        info["apr_phi_left_s_next"] = None
        info["apr_phi_right_s"] = None
        info["apr_phi_right_s_next"] = None
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info is None:
            info = {}

        self._ensure_maps()
        cur_left, cur_right = self._extract_both()

        info["apr_phi_left_s"] = None if self._prev_phi_left is None else self._prev_phi_left.copy()
        info["apr_phi_left_s_next"] = None if cur_left is None else cur_left.copy()
        info["apr_phi_right_s"] = None if self._prev_phi_right is None else self._prev_phi_right.copy()
        info["apr_phi_right_s_next"] = None if cur_right is None else cur_right.copy()
        info["apr_task_reward"] = reward

        self._prev_phi_left = cur_left
        self._prev_phi_right = cur_right
        return obs, reward, terminated, truncated, info

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)
