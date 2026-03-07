                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

from robopianist.suite.tasks.base import PianoOnlyTask, PianoTask
from robopianist.suite.tasks.piano_with_one_shadow_hand import PianoWithOneShadowHand
from robopianist.suite.tasks.piano_with_shadow_hands import PianoWithShadowHands
from robopianist.suite.tasks.self_actuated_piano import SelfActuatedPiano
from robopianist.suite.tasks.piano_with_shadow_hands_res import PianoWithShadowHandsResidual

__all__ = [
    "PianoTask",
    "PianoOnlyTask",
    "SelfActuatedPiano",
    "PianoWithShadowHands",
    "PianoWithOneShadowHand",
    "PianoWithShadowHandsResidual",
]
