"""
Neural Network Architectures for APR-PPO.

This module defines the Policy, Value, and Discriminator networks
for Adversarial Motion Priors (APR) with PPO.

All networks follow the architecture: Input -> 1024 -> ReLU -> 512 -> ReLU -> Output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Optional, Dict, Any
import numpy as np


def weight_init(m: nn.Module) -> None:
    """Initialize network weights using orthogonal initialization."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class MLPBase(nn.Module):
    """
    Base MLP architecture: Input -> 1024 -> ReLU -> 512 -> ReLU
    
    This is the shared architecture for Policy, Value, and Discriminator.
    """
    
    def __init__(self, input_dim: int, hidden_dims: Tuple[int, int] = (1024, 512)):
        super().__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        
        self.apply(weight_init)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x


class GaussianPolicy(nn.Module):
    """
    Gaussian Policy Network π(a|s,g).
    
    Architecture: MLP [Input -> 1024 -> ReLU -> 512 -> ReLU -> Output]
    Output: Mean μ(s,g) of the action distribution
    
    The policy uses a diagonal covariance matrix with learnable or fixed log_std.
    
    Args:
        state_dim: Dimension of state/observation input
        action_dim: Dimension of action output
        hidden_dims: Tuple of hidden layer sizes (default: (1024, 512))
        log_std_init: Initial value for log standard deviation
        log_std_min: Minimum log standard deviation (for clamping)
        log_std_max: Maximum log standard deviation (for clamping)
        fixed_std: If True, std is fixed and not learnable
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: Tuple[int, int] = (1024, 512),
        log_std_init: float = -0.5,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        fixed_std: bool = False
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.fixed_std = fixed_std
        
                             
        self.backbone = MLPBase(state_dim, hidden_dims)
        
                           
        self.mean_head = nn.Linear(hidden_dims[-1], action_dim)
        
                                                    
        if fixed_std:
            self.register_buffer(
                'log_std', 
                torch.ones(action_dim) * log_std_init
            )
        else:
            self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
        
                                                                                
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)
    
    def forward(
        self, 
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the policy.
        
        Args:
            state: State/observation tensor, shape (batch, state_dim)
            deterministic: If True, return mean action without sampling
            
        Returns:
            action: Sampled action (or mean if deterministic), shape (batch, action_dim)
            log_prob: Log probability of the action, shape (batch,)
            mean: Mean of the action distribution, shape (batch, action_dim)
        """
        features = self.backbone(state)
        mean = self.mean_head(features)
        
                                               
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        std = log_std.exp()
        
                                    
        dist = Normal(mean, std)
        
        if deterministic:
            action = mean
        else:
            action = dist.rsample()                            
        
                                 
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, mean
    
    def evaluate_actions(
        self, 
        state: torch.Tensor, 
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy for given state-action pairs.
        
        Args:
            state: State tensor, shape (batch, state_dim)
            action: Action tensor, shape (batch, action_dim)
            
        Returns:
            log_prob: Log probability of actions, shape (batch,)
            entropy: Entropy of the distribution, shape (batch,)
        """
        features = self.backbone(state)
        mean = self.mean_head(features)
        
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        std = log_std.exp()
        
        dist = Normal(mean, std)
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, entropy
    
    def get_distribution(self, state: torch.Tensor) -> Normal:
        """Get the action distribution for a given state."""
        features = self.backbone(state)
        mean = self.mean_head(features)
        
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        std = log_std.exp()
        
        return Normal(mean, std)


class ValueNetwork(nn.Module):
    """
    Value Network V(s,g).
    
    Architecture: MLP [Input -> 1024 -> ReLU -> 512 -> ReLU -> 1]
    Output: Scalar value estimate
    
    Args:
        state_dim: Dimension of state/observation input
        hidden_dims: Tuple of hidden layer sizes (default: (1024, 512))
    """
    
    def __init__(
        self,
        state_dim: int,
        hidden_dims: Tuple[int, int] = (1024, 512)
    ):
        super().__init__()
        
        self.state_dim = state_dim
        
                      
        self.backbone = MLPBase(state_dim, hidden_dims)
        
                            
        self.value_head = nn.Linear(hidden_dims[-1], 1)
        
                                 
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the value network.
        
        Args:
            state: State tensor, shape (batch, state_dim)
            
        Returns:
            value: Value estimate, shape (batch, 1)
        """
        features = self.backbone(state)
        value = self.value_head(features)
        return value


class Discriminator(nn.Module):
    """
    APR Discriminator D(φ).
    
    Architecture: MLP [Input -> 1024 -> ReLU -> 512 -> ReLU -> 1]
    Output: Scalar (NO Sigmoid/Tanh - raw logits for LSGAN)
    
    The discriminator takes transition features φ = [Φ(s_t), Φ(s_{t+1})] as input.
    
    Args:
        input_dim: Dimension of transition features (default: 60 for two 30-dim states)
        hidden_dims: Tuple of hidden layer sizes (default: (1024, 512))
    """
    
    def __init__(
        self,
        input_dim: int = 82,
        hidden_dims: Tuple[int, int] = (1024, 512)
    ):
        super().__init__()
        
        self.input_dim = input_dim
        
                      
        self.backbone = MLPBase(input_dim, hidden_dims)
        
                                                                       
        self.output_head = nn.Linear(hidden_dims[-1], 1)
        
                                 
        nn.init.orthogonal_(self.output_head.weight, gain=1.0)
        nn.init.zeros_(self.output_head.bias)
    
    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the discriminator.
        
        Args:
            phi: Transition features φ = [Φ(s_t), Φ(s_{t+1})], shape (batch, 60)
            
        Returns:
            score: Discriminator score (raw, no activation), shape (batch, 1)
        """
        features = self.backbone(phi)
        score = self.output_head(features)
        return score
    
    def compute_gradient_penalty(
        self, 
        phi_expert: torch.Tensor,
        weight: float = 10.0
    ) -> torch.Tensor:
        """
        Compute gradient penalty for expert data only.
        
        L_GP = (w_gp / 2) * E[(||∇_φ D(φ)||^2)]
        
        Args:
            phi_expert: Expert transition features, shape (batch, 60)
            weight: Gradient penalty weight w_gp
            
        Returns:
            Gradient penalty loss
        """
        phi_expert = phi_expert.clone().requires_grad_(True)
        
                      
        d_expert = self.forward(phi_expert)
        
                                                 
        gradients = torch.autograd.grad(
            outputs=d_expert,
            inputs=phi_expert,
            grad_outputs=torch.ones_like(d_expert),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
                               
        gradient_norm_sq = gradients.pow(2).sum(dim=-1)
        
                                                    
        gradient_penalty = (weight / 2.0) * gradient_norm_sq.mean()
        
        return gradient_penalty


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network for convenience.
    
    This wraps Policy and Value networks together for easier management.
    
    Args:
        state_dim: Dimension of state/observation input
        action_dim: Dimension of action output
        hidden_dims: Tuple of hidden layer sizes
        log_std_init: Initial log standard deviation for policy
        share_backbone: If True, share MLP backbone between actor and critic
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: Tuple[int, int] = (1024, 512),
        log_std_init: float = -0.5,
        share_backbone: bool = False
    ):
        super().__init__()
        
        self.share_backbone = share_backbone
        
        if share_backbone:
            self.backbone = MLPBase(state_dim, hidden_dims)
            self.policy_head = nn.Linear(hidden_dims[-1], action_dim)
            self.value_head = nn.Linear(hidden_dims[-1], 1)
            self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
            
            nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
            nn.init.zeros_(self.policy_head.bias)
            nn.init.orthogonal_(self.value_head.weight, gain=1.0)
            nn.init.zeros_(self.value_head.bias)
        else:
            self.policy = GaussianPolicy(state_dim, action_dim, hidden_dims, log_std_init)
            self.value = ValueNetwork(state_dim, hidden_dims)
    
    def forward(
        self, 
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through actor-critic.
        
        Returns:
            action, log_prob, mean, value
        """
        if self.share_backbone:
            features = self.backbone(state)
            mean = self.policy_head(features)
            value = self.value_head(features)
            
            std = self.log_std.exp()
            dist = Normal(mean, std)
            
            if deterministic:
                action = mean
            else:
                action = dist.rsample()
            
            log_prob = dist.log_prob(action).sum(dim=-1)
            
            return action, log_prob, mean, value
        else:
            action, log_prob, mean = self.policy(state, deterministic)
            value = self.value(state)
            return action, log_prob, mean, value
    
    def evaluate_actions(
        self, 
        state: torch.Tensor, 
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Returns:
            log_prob, entropy, value
        """
        if self.share_backbone:
            features = self.backbone(state)
            mean = self.policy_head(features)
            value = self.value_head(features)
            
            std = self.log_std.exp()
            dist = Normal(mean, std)
            
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            
            return log_prob, entropy, value
        else:
            log_prob, entropy = self.policy.evaluate_actions(state, action)
            value = self.value(state)
            return log_prob, entropy, value
    
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Get value estimate for states."""
        if self.share_backbone:
            features = self.backbone(state)
            return self.value_head(features)
        else:
            return self.value(state)


def create_apr_networks(
    state_dim: int,
    action_dim: int,
    disc_input_dim: int = 82,
    hidden_dims: Tuple[int, int] = (1024, 512),
    device: str = "cuda"
) -> Dict[str, nn.Module]:
    """
    Factory function to create all APR networks.
    
    Args:
        state_dim: Dimension of state/observation
        action_dim: Dimension of action space
        disc_input_dim: Dimension of discriminator input (default: 60)
        hidden_dims: Hidden layer dimensions
        device: Device to place networks on
        
    Returns:
        Dictionary containing 'policy', 'value', 'discriminator' networks
    """
    policy = GaussianPolicy(state_dim, action_dim, hidden_dims).to(device)
    value = ValueNetwork(state_dim, hidden_dims).to(device)
    discriminator = Discriminator(disc_input_dim, hidden_dims).to(device)
    
    return {
        'policy': policy,
        'value': value,
        'discriminator': discriminator
    }
