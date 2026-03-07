"""
APR Module (v2): Per-Hand Shared-Weight Discriminator.

One Discriminator network processes left and right hands independently.
Both hands share the same weights — this halves the input dimension,
doubles effective training data, and structurally enforces L/R symmetry.

Style reward: r_S = 0.5 * r_left + 0.5 * r_right
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple, Optional, List, Union
from dataclasses import dataclass, field
from pathlib import Path

from .networks import Discriminator
from .apr_utils import (
    HAND_FEATURE_DIM,
    build_expert_transition_pairs,
    load_all_expert_hand_features,
    compute_discriminator_input,
)


@dataclass
class APRConfig:
    """Configuration for per-hand APR training."""

                    
    w_G: float = 0.5
    w_S: float = 0.5

                      
    w_gp: float = 10.0

                 
    batch_size_ppo: int = 256
    batch_size_disc: int = 256

            
    replay_buffer_size: int = 100_000

                    
    lr_pi: float = 4e-6
    lr_V: float = 2e-5
    lr_D: float = 1e-4

         
    gamma: float = 0.99
    ppo_clip: float = 0.02

                                 
    hand_feature_dim: int = HAND_FEATURE_DIM              
    disc_input_dim: int = HAND_FEATURE_DIM * 2            

                          
    hidden_dims: Tuple[int, int] = (1024, 512)

                  
    style_reward_scale: float = 0.1

            
    device: str = "cuda"


class APRReplayBuffer:
    """Replay buffer storing per-hand transitions.

    Both left and right hand samples go into the **same** buffer — the shared
    discriminator treats them identically.
    """

    def __init__(
        self,
        capacity: int = 100_000,
        feature_dim: int = HAND_FEATURE_DIM,
        device: str = "cuda",
    ):
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.device = device

                                            
        self.policy_phi_s = np.zeros((capacity, feature_dim), dtype=np.float32)
        self.policy_phi_s_next = np.zeros((capacity, feature_dim), dtype=np.float32)
        self.policy_ptr = 0
        self.policy_size = 0

                                                  
        self.expert_phi_s: Optional[torch.Tensor] = None
        self.expert_phi_s_next: Optional[torch.Tensor] = None
        self.expert_size = 0

                                                                        
                        
                                                                        
    def add_policy_transitions_batch(
        self,
        phi_s: np.ndarray,
        phi_s_next: np.ndarray,
    ) -> None:
        """Add a batch of per-hand policy transitions.

        Args:
            phi_s:      (N, 41) current hand features
            phi_s_next: (N, 41) next hand features
        """
        n = phi_s.shape[0]
        if n == 0:
            return
        if self.policy_ptr + n <= self.capacity:
            self.policy_phi_s[self.policy_ptr:self.policy_ptr + n] = phi_s
            self.policy_phi_s_next[self.policy_ptr:self.policy_ptr + n] = phi_s_next
        else:
            first = self.capacity - self.policy_ptr
            self.policy_phi_s[self.policy_ptr:] = phi_s[:first]
            self.policy_phi_s_next[self.policy_ptr:] = phi_s_next[:first]
            rest = n - first
            self.policy_phi_s[:rest] = phi_s[first:]
            self.policy_phi_s_next[:rest] = phi_s_next[first:]
        self.policy_ptr = (self.policy_ptr + n) % self.capacity
        self.policy_size = min(self.policy_size + n, self.capacity)

                                                                        
                 
                                                                        
    def load_expert_features(
        self,
        phi_s: np.ndarray,
        phi_s_next: np.ndarray,
    ) -> None:
        """Load pre-computed per-hand expert transition pairs."""
        self.expert_phi_s = torch.from_numpy(phi_s.astype(np.float32)).to(self.device)
        self.expert_phi_s_next = torch.from_numpy(phi_s_next.astype(np.float32)).to(self.device)
        self.expert_size = phi_s.shape[0]
        print(f"[APR Buffer] Loaded {self.expert_size} expert hand transitions (dim={phi_s.shape[1]})")

                                                                        
              
                                                                        
    def sample_policy(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.policy_size == 0:
            raise ValueError("Policy buffer is empty")
        idx = np.random.randint(0, self.policy_size, size=batch_size)
        return (
            torch.from_numpy(self.policy_phi_s[idx]).to(self.device),
            torch.from_numpy(self.policy_phi_s_next[idx]).to(self.device),
        )

    def sample_expert(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.expert_size == 0:
            raise ValueError("Expert buffer is empty")
        idx = torch.randint(0, self.expert_size, (batch_size,), device=self.device)
        return self.expert_phi_s[idx], self.expert_phi_s_next[idx]

    def sample_mixed(self, batch_size: int):
        e_s, e_n = self.sample_expert(batch_size)
        p_s, p_n = self.sample_policy(batch_size)
        return e_s, e_n, p_s, p_n

    def clear_policy_buffer(self) -> None:
        self.policy_ptr = 0
        self.policy_size = 0


class APRModule:
    """Core APR logic with a *single* shared-weight discriminator for both hands.

    Usage during training:
      1. load expert data  (load_expert_retarget_data)
      2. each rollout step: wrapper extracts (phi_left, phi_right) per env
      3. callback collects transitions, adds both hands to replay buffer
      4. callback calls compute_style_reward_perhand → avg of left + right
      5. callback calls update_discriminator
    """

    def __init__(self, config: APRConfig):
        self.config = config
        self.device = config.device

        self.discriminator = Discriminator(
            input_dim=config.disc_input_dim,
            hidden_dims=config.hidden_dims,
        ).to(self.device)

        self.optimizer = optim.SGD(
            self.discriminator.parameters(),
            lr=config.lr_D,
            momentum=0.9,
        )

        self.buffer = APRReplayBuffer(
            capacity=config.replay_buffer_size,
            feature_dim=config.hand_feature_dim,
            device=self.device,
        )

        self.train_steps = 0
        self._loss_history: List[float] = []

        self.n_expert_left: int = 0
        self.n_expert_right: int = 0

                                                                        
                         
                                                                        
    def load_expert_retarget_data(
        self,
        data_dir: str,
        song_names: Optional[list] = None,
        verbose: bool = True,
    ) -> int:
        """Load per-hand expert .npy files from *data_dir*.

        Expects files like ``{song}_left.npy`` and ``{song}_right.npy``,
        each with shape ``(T, 41)``.

        Args:
            data_dir: directory containing per-hand .npy files.
            song_names: if provided, only load these songs.
            verbose: print per-file info.

        Returns:
            Number of expert hand transitions loaded.
        """
        phi_s, phi_s_next, n_left = load_all_expert_hand_features(
            data_dir, song_names=song_names, verbose=verbose,
        )
        self.buffer.load_expert_features(phi_s, phi_s_next)
        self.n_expert_left = n_left
        self.n_expert_right = phi_s.shape[0] - n_left
        return self.buffer.expert_size

    def load_expert_features(
        self,
        phi_s: np.ndarray,
        phi_s_next: np.ndarray,
    ) -> None:
        """Load pre-computed expert features directly."""
        self.buffer.load_expert_features(phi_s, phi_s_next)

                                                                        
                        
                                                                        
    def add_policy_transitions(
        self,
        phi_s: np.ndarray,
        phi_s_next: np.ndarray,
    ) -> None:
        """Add per-hand policy transitions (from both hands mixed)."""
        if phi_s.ndim == 1:
            phi_s = phi_s[np.newaxis]
            phi_s_next = phi_s_next[np.newaxis]
        self.buffer.add_policy_transitions_batch(phi_s, phi_s_next)

                                                                        
                            
                                                                        
    def compute_discriminator_loss(
        self,
        batch_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """LSGAN + gradient penalty loss on per-hand transitions."""
        if batch_size is None:
            batch_size = self.config.batch_size_disc

        e_s, e_n, p_s, p_n = self.buffer.sample_mixed(batch_size)

        expert_phi = torch.cat([e_s, e_n], dim=-1)
        policy_phi = torch.cat([p_s, p_n], dim=-1)

        d_expert = self.discriminator(expert_phi)
        d_policy = self.discriminator(policy_phi)

        loss_expert = ((d_expert - 1) ** 2).mean()
        loss_policy = ((d_policy + 1) ** 2).mean()
        loss_lsgan = loss_expert + loss_policy

        loss_gp = self.discriminator.compute_gradient_penalty(
            expert_phi, weight=self.config.w_gp
        )

        total_loss = loss_lsgan + loss_gp

        with torch.no_grad():
            expert_correct = (torch.abs(d_expert - 1.0) < torch.abs(d_expert + 1.0)).float().mean().item()
            policy_correct = (torch.abs(d_policy + 1.0) < torch.abs(d_policy - 1.0)).float().mean().item()

        return total_loss, {
            "loss_D": total_loss.item(),
            "loss_lsgan": loss_lsgan.item(),
            "loss_expert": loss_expert.item(),
            "loss_policy": loss_policy.item(),
            "loss_gp": loss_gp.item(),
            "d_expert_mean": d_expert.mean().item(),
            "d_policy_mean": d_policy.mean().item(),
            "expert_acc": expert_correct,
            "policy_acc": policy_correct,
        }

    def update_discriminator(
        self,
        batch_size: Optional[int] = None,
        n_updates: int = 1,
    ) -> Dict[str, float]:
        totals: Dict[str, float] = {}
        for _ in range(n_updates):
            self.optimizer.zero_grad()
            loss, info = self.compute_discriminator_loss(batch_size)
            loss.backward()
            self.optimizer.step()
            for k, v in info.items():
                totals[k] = totals.get(k, 0.0) + v
            self.train_steps += 1
            self._loss_history.append(loss.item())
        for k in totals:
            totals[k] /= n_updates
        return totals

                                                                        
                              
                                                                        
    @torch.no_grad()
    def _reward_from_disc(
        self,
        phi_s: Union[np.ndarray, torch.Tensor],
        phi_s_next: Union[np.ndarray, torch.Tensor],
    ) -> np.ndarray:
        """Compute style reward for a batch of single-hand transitions.

        r = max(0, 1 - scale * (D(phi) - 1)^2)
        """
        if isinstance(phi_s, np.ndarray):
            phi_s = torch.from_numpy(phi_s.astype(np.float32)).to(self.device)
            phi_s_next = torch.from_numpy(phi_s_next.astype(np.float32)).to(self.device)
        squeeze = phi_s.dim() == 1
        if squeeze:
            phi_s = phi_s.unsqueeze(0)
            phi_s_next = phi_s_next.unsqueeze(0)

        phi = torch.cat([phi_s, phi_s_next], dim=-1)
        d = self.discriminator(phi).squeeze(-1)
        scale = self.config.style_reward_scale
        r = torch.clamp(1.0 - scale * (d - 1.0) ** 2, min=0.0)
        r = r.cpu().numpy()
        return r[0] if squeeze else r

    def compute_style_reward_perhand(
        self,
        phi_left_s: np.ndarray,
        phi_left_s_next: np.ndarray,
        phi_right_s: np.ndarray,
        phi_right_s_next: np.ndarray,
    ) -> np.ndarray:
        """Compute combined style reward = 0.5 * r_left + 0.5 * r_right.

        Args:
            phi_*_s / phi_*_s_next: (N, 41) per-hand features
        Returns:
            (N,) style rewards
        """
        r_left = self._reward_from_disc(phi_left_s, phi_left_s_next)
        r_right = self._reward_from_disc(phi_right_s, phi_right_s_next)
        return 0.5 * r_left + 0.5 * r_right

    def compute_total_reward(
        self,
        task_rewards: np.ndarray,
        phi_left_s: np.ndarray,
        phi_left_s_next: np.ndarray,
        phi_right_s: np.ndarray,
        phi_right_s_next: np.ndarray,
        w_G: Optional[float] = None,
        w_S: Optional[float] = None,
    ) -> np.ndarray:
        w_G = w_G or self.config.w_G
        w_S = w_S or self.config.w_S
        style = self.compute_style_reward_perhand(
            phi_left_s, phi_left_s_next,
            phi_right_s, phi_right_s_next,
        )
        return w_G * task_rewards + w_S * style

                                                                        
                 
                                                                        
    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "discriminator_state_dict": self.discriminator.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_steps": self.train_steps,
            "config": self.config,
        }, path)

    def load(self, path: Union[str, Path]) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.discriminator.load_state_dict(ckpt["discriminator_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.train_steps = ckpt["train_steps"]

                                                                        
                
                                                                        
    @property
    def policy_buffer_size(self) -> int:
        return self.buffer.policy_size

    @property
    def expert_buffer_size(self) -> int:
        return self.buffer.expert_size


def create_apr_module(
    w_G: float = 0.5,
    w_S: float = 0.5,
    w_gp: float = 10.0,
    lr_D: float = 1e-4,
    replay_buffer_size: int = 100_000,
    device: str = "cuda",
    **kwargs,
) -> APRModule:
    config = APRConfig(
        w_G=w_G, w_S=w_S, w_gp=w_gp, lr_D=lr_D,
        replay_buffer_size=replay_buffer_size, device=device,
        **{k: v for k, v in kwargs.items() if hasattr(APRConfig, k)},
    )
    return APRModule(config)
