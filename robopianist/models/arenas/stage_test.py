                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

"""Tests for stage.py."""

from absl.testing import absltest
from dm_control import mjcf

from robopianist.models.arenas import stage


class StageTest(absltest.TestCase):
    def test_compiles_and_steps(self) -> None:
        arena = stage.Stage()
        physics = mjcf.Physics.from_mjcf_model(arena.mjcf_model)
        physics.step()


if __name__ == "__main__":
    absltest.main()
