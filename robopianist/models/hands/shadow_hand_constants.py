                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

from pathlib import Path
from typing import Dict, Tuple

_HERE = Path(__file__).resolve().parent
_SHADOW_HAND_DIR = _HERE / "third_party" / "shadow_hand"

NQ = 24                     
NU = 20                        

TH_TIP_LENGTH = 0.03
FF_TIP_LENGTH = 0.0225
MF_TIP_LENGTH = 0.025
RF_TIP_LENGTH = 0.025
LF_TIP_LENGTH = 0.0225
TH_PARENT_LENGTH = 0.04
FF_PARENT_LENGTH = 0.025
MF_PARENT_LENGTH = 0.028
RF_PARENT_LENGTH = 0.0275
LF_PARENT_LENGTH = 0.0225
TIP_LENGTHS = [TH_TIP_LENGTH, FF_TIP_LENGTH, MF_TIP_LENGTH, RF_TIP_LENGTH, LF_TIP_LENGTH]
PARENT_LENGTHS = [TH_PARENT_LENGTH, FF_PARENT_LENGTH, MF_PARENT_LENGTH, RF_PARENT_LENGTH, LF_PARENT_LENGTH]

JOINT_GROUP: Dict[str, Tuple[str, ...]] = {
    "wrist": ("WRJ1", "WRJ0"),
    "thumb": ("THJ4", "THJ3", "THJ2", "THJ1", "THJ0"),
    "first": ("FFJ3", "FFJ2", "FFJ1", "FFJ0"),
    "middle": ("MFJ3", "MFJ2", "MFJ1", "MFJ0"),
    "ring": ("RFJ3", "RFJ2", "RFJ1", "RFJ0"),
    "little": ("LFJ4", "LFJ3", "LFJ2", "LFJ1", "LFJ0"),
}

FINGERTIP_BODIES: Tuple[str, ...] = (
                                                                
    "thdistal",
    "ffdistal",
    "mfdistal",
    "rfdistal",
    "lfdistal",
)

FINGERTIP_COLORS: Tuple[Tuple[float, float, float], ...] = (
                                                                 
    (0.8, 0.2, 0.8),           
    (0.8, 0.2, 0.2),        
    (0.2, 0.8, 0.8),         
    (0.2, 0.2, 0.8),         
    (0.8, 0.8, 0.2),           
)

                                        
RIGHT_SHADOW_HAND_XML = _SHADOW_HAND_DIR / "right_hand.xml"
LEFT_SHADOW_HAND_XML = _SHADOW_HAND_DIR / "left_hand.xml"
