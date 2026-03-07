"""
APR (Adversarial Motion Priors) Module — v2 Per-Hand Shared-Weight Design.

Feature vector Φ_hand(s) = 41 dims (18 angles + 18 velocities + 5 fingertip Z).
One discriminator with shared weights processes left and right hands independently.
Discriminator input per hand: [Φ_hand(s_t), Φ_hand(s_{t+1})] = 82 dims.
Style reward: r_S = 0.5 * r_left + 0.5 * r_right.
"""

from .apr_utils import (
    FEATURE_JOINTS,
    HAND_FEATURE_DIM,
    JOINT_RANGES,
    VEL_SCALE,
    FINGERTIP_Z_SCALE,
    normalize_angles,
    normalize_velocities,
    normalize_fingertip_z,
    compute_hand_features,
    get_hand_feature_dim,
    get_feature_dim,
    extract_angles_array,
    compute_finite_diff_velocity,
    build_expert_transition_pairs,
    compute_discriminator_input,
    load_expert_hand_npy,
    load_all_expert_hand_features,
)

from .networks import (
    GaussianPolicy,
    ValueNetwork,
    Discriminator,
    ActorCritic,
    MLPBase,
    create_apr_networks,
)

from .apr_module import (
    APRConfig,
    APRReplayBuffer,
    APRModule,
    create_apr_module,
)

__all__ = [
                       
    "FEATURE_JOINTS",
    "HAND_FEATURE_DIM",
    "JOINT_RANGES",
    "VEL_SCALE",
    "FINGERTIP_Z_SCALE",
                        
    "normalize_angles",
    "normalize_velocities",
    "normalize_fingertip_z",
    "compute_hand_features",
    "get_hand_feature_dim",
    "get_feature_dim",
    "extract_angles_array",
    "compute_finite_diff_velocity",
    "build_expert_transition_pairs",
    "compute_discriminator_input",
    "load_expert_hand_npy",
    "load_all_expert_hand_features",
              
    "GaussianPolicy",
    "ValueNetwork",
    "Discriminator",
    "ActorCritic",
    "MLPBase",
    "create_apr_networks",
                
    "APRConfig",
    "APRReplayBuffer",
    "APRModule",
    "create_apr_module",
]
