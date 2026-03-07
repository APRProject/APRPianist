                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

from pathlib import Path

__version__ = "1.0.9"

                                  
_PROJECT_ROOT = Path(__file__).parent.parent

                                  
_SOUNDFONT_PATH = _PROJECT_ROOT / "robopianist" / "soundfonts"

                                                                                     
                                                                             
_DEFAULT_SF2_PATH = _SOUNDFONT_PATH / "TimGM6mb.sf2"

                                                                                      
                                                                
_RC_FILE = Path.home() / ".robopianistrc"
if _RC_FILE.exists():
    found = False
    with open(_RC_FILE, "r") as f:
        for line in f:
            if line.startswith("DEFAULT_SOUNDFONT="):
                soundfont_path = line.split("=")[1].strip()
                SF2_PATH = _SOUNDFONT_PATH / f"{soundfont_path}.sf2"
                if not SF2_PATH.exists():
                    SF2_PATH = _DEFAULT_SF2_PATH
                found = True
                break
    if not found:
        SF2_PATH = _DEFAULT_SF2_PATH
                                                                                 
                                                                                 
                         
else:
    _SALAMANDER_SF2_PATH = _SOUNDFONT_PATH / "SalamanderGrandPiano.sf2"
    if _SALAMANDER_SF2_PATH.exists():
        SF2_PATH = _SALAMANDER_SF2_PATH
    else:
        if not _DEFAULT_SF2_PATH.exists():
            raise FileNotFoundError(
                f"The default soundfont file {_DEFAULT_SF2_PATH} does not exist. Make "
                "sure you have first run `bash scripts/install_deps.sh` in the root of "
                "the project directory."
            )
        SF2_PATH = _DEFAULT_SF2_PATH


__all__ = [
    "__version__",
    "SF2_PATH",
]
