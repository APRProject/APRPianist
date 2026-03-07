"""Replay trained low-level actions and print musical metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import argparse
import sys

import numpy as np
import pickle
import tqdm
from dm_env_wrappers import CanonicalSpecWrapper, DmControlWrapper, SinglePrecisionWrapper
from mujoco_utils import composer_utils

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robopianist.suite.tasks import piano_with_shadow_hands_res
from robopianist.wrappers import PianoSoundVideoWrapper
from robopianist.wrappers.deep_mimic import DeepMimicWrapper
from robopianist.wrappers.dm2gym import Dm2GymWrapper
from robopianist.wrappers.evaluation import MidiEvaluationWrapper
from robopianist.wrappers.residual import ResidualWrapper


def build_env(task_name: str, video_dir: Optional[Path] = None):
    """Build evaluation environment for replaying action arrays."""
    with open(REPO_ROOT / f"dataset/notes/{task_name}.pkl", "rb") as f:
        note_traj = pickle.load(f)

    task = piano_with_shadow_hands_res.PianoWithShadowHandsResidual(
        note_trajectory=note_traj,
        change_color_on_activation=True,
        trim_silence=True,
        control_timestep=0.05,
        disable_hand_collisions=True,
        disable_forearm_reward=True,
        disable_fingering_reward=False,
        midi_start_from=0,
        n_steps_lookahead=10,
        gravity_compensation=True,
        residual_factor=0.03,
        shift=0,
    )

    left_demo = np.load(
        REPO_ROOT / f"dataset/high_level_trajectories/{task_name}_left_hand_action_list.npy"
    )
    right_demo = np.load(
        REPO_ROOT / f"dataset/high_level_trajectories/{task_name}_right_hand_action_list.npy"
    )

    env = composer_utils.Environment(
        recompile_physics=False,
        task=task,
        strip_singleton_obs_buffer_dim=True,
    )
    env = PianoSoundVideoWrapper(
        env,
        record_every=1,
        camera_id="piano/back",
        record_dir=str(video_dir or "."),
    )
    env = DeepMimicWrapper(
        env,
        demonstrations_lh=left_demo,
        demonstrations_rh=right_demo,
        remove_goal_observation=False,
        mimic_z_axis=False,
    )
    env = ResidualWrapper(
        env,
        demonstrations_lh=left_demo,
        demonstrations_rh=right_demo,
        demo_ctrl_timestep=0.05,
    )
    env = MidiEvaluationWrapper(environment=env, deque_size=1)
    env = CanonicalSpecWrapper(env, clip=True)
    env = SinglePrecisionWrapper(env)
    env = DmControlWrapper(env)
    return Dm2GymWrapper(env)


def main() -> None:
    """Replay actions from disk and print summary metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_name", help="Song/task name, e.g. Adieu_0")
    parser.add_argument(
        "--actions",
        type=Path,
        help="Path to actions_*.npy. Defaults to dataset/low_level_policies/<task>/actions_<task>.npy",
    )
    args = parser.parse_args()

    actions_path = args.actions or (
        REPO_ROOT / f"dataset/low_level_policies/{args.task_name}/actions_{args.task_name}.npy"
    )
    actions = np.load(actions_path)

    env = build_env(args.task_name)
    raw_env = env.env
    raw_env.reset()

    reward_sum = 0.0
    for step in tqdm.trange(actions.shape[0], desc="Replaying actions"):
        timestep = raw_env.step(actions[step])
        reward_sum += float(timestep.reward)
        if timestep.last():
            break

    print(f"Total reward: {reward_sum:.4f}")
    print(f"Musical metrics: {raw_env.get_musical_metrics()}")
    print(f"Video: {raw_env.latest_filename}")


if __name__ == "__main__":
    main()
