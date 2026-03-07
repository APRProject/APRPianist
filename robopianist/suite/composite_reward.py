                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

"""Utility class for composite reward functions."""

from typing import Callable, Dict

from dm_control import mjcf

Reward = float
RewardFn = Callable[[mjcf.Physics], Reward]


class CompositeReward:
    """A reward function composed of individual reward terms.

    Useful for grouping sub-rewards of a task into a single reward function, computing
    their sum, and logging the individual terms.
    """

    def __init__(self, **kwargs) -> None:
        self._reward_fns: Dict[str, RewardFn] = {}
        for name, reward_fn in kwargs.items():
            self.add(name, reward_fn)
        self._reward_terms: Dict[str, Reward] = {}

    def add(self, name: str, reward_fn: RewardFn) -> None:
        """Adds a reward term to the reward terms."""
        self._reward_fns[name] = reward_fn

    def remove(self, name: str) -> None:
        """Removes a reward term from the reward terms."""
        del self._reward_fns[name]

    def compute(self, physics: mjcf.Physics) -> float:
        """Computes the reward terms sequentially and returns their sum.

        Note that the reward terms are computed in the order they were added.
        """
        sum_of_rewards = 0.0
        for name, reward_fn in self._reward_fns.items():
            rew = reward_fn(physics)
            sum_of_rewards += rew
            self._reward_terms[name] = rew
        return sum_of_rewards

    @property
    def reward_fns(self) -> Dict[str, RewardFn]:
        return self._reward_fns

    @property
    def reward_terms(self) -> Dict[str, Reward]:
        return self._reward_terms
