"""APR callback for SB3 PPO with per-hand shared-weight discriminator.

Integrates the Adversarial Motion Prior (APR) discriminator into the
Stable-Baselines3 PPO training loop.  At the end of each rollout the
callback computes per-hand style rewards, blends them with task rewards,
recomputes GAE advantages, and optionally updates the discriminator.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor

from apr import APRConfig, APRModule, FEATURE_JOINTS


class APRCallback(BaseCallback):
    """SB3 callback that drives the per-hand APR training loop.

    Collects per-hand APR features emitted by the environment wrapper,
    computes style rewards via the shared-weight discriminator, blends them
    with task rewards, and periodically updates the discriminator.

    Attributes:
        apr_module: The APR module containing discriminator and replay buffer.
        rollout_count: Number of completed rollouts so far.
        current_w_G: Current task-reward weight.
        current_w_S: Current style-reward weight.
    """

    def __init__(
        self,
        apr_module: APRModule,
        verbose: int = 0,
        update_discriminator_every: int = 1,
        n_disc_updates: int = 1,
        log_interval: int = 10,
        save_path: Optional[str] = None,
        save_freq: int = 100,
        warmup_iters: int = 0,
        total_iters: int = 1000,
    ):
        """Initializes the APR callback.

        Args:
            apr_module: Configured APR module with discriminator and buffers.
            verbose: Verbosity level (0 = silent).
            update_discriminator_every: Update the discriminator every N
                rollouts.
            n_disc_updates: Number of discriminator gradient steps per update.
            log_interval: Print a summary line every N rollouts.
            save_path: Directory for periodic discriminator checkpoints.
            save_freq: Save a checkpoint every N rollouts.
            warmup_iters: Reserved for future warm-up scheduling.
            total_iters: Reserved for future scheduling (total training
                iterations).
        """
        super().__init__(verbose)
        self.apr_module = apr_module
        self.update_discriminator_every = update_discriminator_every
        self.n_disc_updates = n_disc_updates
        self.log_interval = log_interval
        self.save_path = save_path
        self.save_freq = save_freq
        self.warmup_iters = warmup_iters
        self.total_iters = total_iters

        self.rollout_count = 0
        self._style_rewards_history: List[float] = []
        self._task_rewards_history: List[float] = []
        self._disc_loss_history: List[float] = []
        self.last_disc_loss_dict: Optional[Dict[str, float]] = None

        self.current_w_G = apr_module.config.w_G
        self.current_w_S = apr_module.config.w_S

        self._phi_left_s_buf: List[np.ndarray] = []
        self._phi_left_s_next_buf: List[np.ndarray] = []
        self._phi_right_s_buf: List[np.ndarray] = []
        self._phi_right_s_next_buf: List[np.ndarray] = []
        self._task_rewards_buf: List[float] = []
        self._valid_transition_mask: List[bool] = []

    def _on_training_start(self) -> None:
        if self.verbose > 0:
            print(
                f"[APR] Training start — expert={self.apr_module.expert_buffer_size}, "
                f"w_G={self.apr_module.config.w_G}, w_S={self.apr_module.config.w_S}"
            )

    def _on_rollout_start(self) -> None:
        """Clears per-step feature buffers at the start of each rollout."""
        self._phi_left_s_buf.clear()
        self._phi_left_s_next_buf.clear()
        self._phi_right_s_buf.clear()
        self._phi_right_s_next_buf.clear()
        self._task_rewards_buf.clear()
        self._valid_transition_mask.clear()

    def _on_step(self) -> bool:
        """Collects per-hand APR features from environment info dicts.

        Returns:
            Always ``True`` (training should continue).
        """
        infos = self.locals.get("infos", [])
        for info in infos:
            pl_s = info.get("apr_phi_left_s")
            pl_n = info.get("apr_phi_left_s_next")
            pr_s = info.get("apr_phi_right_s")
            pr_n = info.get("apr_phi_right_s_next")
            tr = info.get("apr_task_reward")

            is_valid = (
                pl_s is not None and pl_n is not None and
                pr_s is not None and pr_n is not None
            )
            self._valid_transition_mask.append(is_valid)

            if is_valid:
                self._phi_left_s_buf.append(pl_s)
                self._phi_left_s_next_buf.append(pl_n)
                self._phi_right_s_buf.append(pr_s)
                self._phi_right_s_next_buf.append(pr_n)
                if tr is not None:
                    self._task_rewards_buf.append(tr)
        return True

    def _on_rollout_end(self) -> None:
        """Processes a completed rollout: rewards, discriminator, logging."""
        self.rollout_count += 1

        rollout_buffer = self.model.rollout_buffer
        total = rollout_buffer.buffer_size * rollout_buffer.n_envs
        mask = np.asarray(self._valid_transition_mask, dtype=bool)
        if mask.size < total:
                                                                                
            padded = np.zeros(total, dtype=bool)
            padded[:mask.size] = mask
            mask = padded
        else:
            mask = mask[:total]

        style_rewards_full = np.zeros(total, dtype=np.float32)
        if len(self._phi_left_s_buf) > 0:
            phi_l_s = np.array(self._phi_left_s_buf, dtype=np.float32)
            phi_l_n = np.array(self._phi_left_s_next_buf, dtype=np.float32)
            phi_r_s = np.array(self._phi_right_s_buf, dtype=np.float32)
            phi_r_n = np.array(self._phi_right_s_next_buf, dtype=np.float32)

                                                                       
            style_rewards_valid = self.apr_module.compute_style_reward_perhand(
                phi_l_s, phi_l_n, phi_r_s, phi_r_n,
            )
            n_assign = min(int(mask.sum()), len(style_rewards_valid))
            if n_assign > 0:
                valid_idx = np.flatnonzero(mask)[:n_assign]
                style_rewards_full[valid_idx] = style_rewards_valid[:n_assign]

                                                               
            self.apr_module.add_policy_transitions(phi_l_s, phi_l_n)
            self.apr_module.add_policy_transitions(phi_r_s, phi_r_n)
        else:
            if self.verbose > 0:
                print("[APR] Warning: no valid APR transitions collected in rollout")

        avg_style = float(np.mean(style_rewards_full))
        self._style_rewards_history.append(avg_style)

        if self._task_rewards_buf:
            self._task_rewards_history.append(float(np.mean(self._task_rewards_buf)))

                                                                       
        self._modify_rollout_rewards(style_rewards_full)
        self._recompute_advantages()

                                                                       
        disc_loss_dict = None
        if (self.rollout_count % self.update_discriminator_every == 0
                and self.apr_module.policy_buffer_size >= self.apr_module.config.batch_size_disc):
            disc_loss_dict = self.apr_module.update_discriminator(
                n_updates=self.n_disc_updates,
            )
            self._disc_loss_history.append(disc_loss_dict["loss_D"])
            self.last_disc_loss_dict = disc_loss_dict

            if self.logger is not None:
                self.logger.record("apr/disc_loss", disc_loss_dict["loss_D"])
                self.logger.record("apr/d_expert", disc_loss_dict["d_expert_mean"])
                self.logger.record("apr/d_policy", disc_loss_dict["d_policy_mean"])
                self.logger.record("apr/loss_gp", disc_loss_dict["loss_gp"])
                self.logger.record("apr/expert_acc", disc_loss_dict["expert_acc"])
                self.logger.record("apr/policy_acc", disc_loss_dict["policy_acc"])

                                 
        if self.logger is not None:
            self.logger.record("apr/style_reward", avg_style)
            self.logger.record("apr/policy_buffer_size", self.apr_module.policy_buffer_size)

        if self.verbose > 0 and self.rollout_count % self.log_interval == 0:
            msg = (
                f"[APR {self.rollout_count}] style_r={avg_style:.4f} "
                f"buf={self.apr_module.policy_buffer_size}"
            )
            if disc_loss_dict:
                msg += (
                    f" D_e={disc_loss_dict['d_expert_mean']:.3f}"
                    f" D_p={disc_loss_dict['d_policy_mean']:.3f}"
                    f" eAcc={disc_loss_dict['expert_acc']:.1%}"
                    f" pAcc={disc_loss_dict['policy_acc']:.1%}"
                )
            print(msg)

                                 
        if self.save_path and self.rollout_count % self.save_freq == 0:
            self._save_checkpoint()

    def _compute_dynamic_weights(self) -> Tuple[float, float]:
        """Returns the current (w_G, w_S) task/style reward weights.

        Returns:
            A tuple of (task_weight, style_weight).
        """
        return self.apr_module.config.w_G, self.apr_module.config.w_S

    def _modify_rollout_rewards(self, style_rewards: np.ndarray) -> None:
        """Blends style rewards into the rollout buffer's reward array.

        Args:
            style_rewards: Per-step style rewards from the discriminator.
        """
        rollout_buffer = self.model.rollout_buffer
        w_G, w_S = self._compute_dynamic_weights()
        self.current_w_G = w_G
        self.current_w_S = w_S

        n_steps = rollout_buffer.buffer_size
        n_envs = rollout_buffer.n_envs
        total = n_steps * n_envs

        if len(style_rewards) >= total:
            sr = style_rewards[:total].reshape(n_steps, n_envs)
        else:
            sr = np.zeros(total, dtype=np.float32)
            sr[:len(style_rewards)] = style_rewards
            sr = sr.reshape(n_steps, n_envs)

        rollout_buffer.rewards = w_G * rollout_buffer.rewards + w_S * sr

    def _recompute_advantages(self) -> None:
        """Recomputes GAE advantages after reward modification.

        SB3 calls ``compute_returns_and_advantage`` *before*
        ``on_rollout_end``, so the advantages at that point only reflect the
        original task rewards.  This re-runs the computation with the blended
        (task + style) rewards so PPO actually uses the style signal.
        """
        rollout_buffer = self.model.rollout_buffer
        with torch.no_grad():
            last_values = self.model.policy.predict_values(
                obs_as_tensor(self.model._last_obs, self.model.device)
            )
        rollout_buffer.compute_returns_and_advantage(
            last_values=last_values,
            dones=self.model._last_episode_starts,
        )

    def _save_checkpoint(self) -> None:
        """Saves a discriminator checkpoint to ``self.save_path``."""
        if self.save_path:
            p = Path(self.save_path)
            p.mkdir(parents=True, exist_ok=True)
            self.apr_module.save(p / f"apr_checkpoint_{self.rollout_count}.pt")

    def _on_training_end(self) -> None:
        if self.verbose > 0:
            print(
                f"[APR] Training end — rollouts={self.rollout_count} "
                f"buf={self.apr_module.policy_buffer_size}"
            )
        if self.save_path:
            self.apr_module.save(Path(self.save_path) / "apr_final.pt")