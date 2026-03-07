                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

"""A wrapper for rendering videos with sound."""

import shutil
import subprocess
import wave
from pathlib import Path

import dm_env
from dm_env_wrappers import DmControlVideoWrapper

from robopianist import SF2_PATH
from robopianist.models.piano import midi_module
from robopianist.music import constants as consts
from robopianist.music import midi_message, synthesizer


class PianoSoundVideoWrapper(DmControlVideoWrapper):
    """Video rendering with sound from the piano keys."""

    def __init__(
        self,
        environment: dm_env.Environment,
        sf2_path: Path = SF2_PATH,
        sample_rate: int = consts.SAMPLING_RATE,
        **kwargs,
    ) -> None:
                                                         
        if not hasattr(environment.task, "piano"):
            raise ValueError("PianoVideoWrapper only works with piano environments.")

        super().__init__(environment, **kwargs)

        self._midi_module: midi_module.MidiModule = environment.task.piano.midi_module
        self._sample_rate = sample_rate
        self._synth = synthesizer.Synthesizer(sf2_path, sample_rate)

    def _write_frames(self) -> None:
        super()._write_frames()

        midi_events = self._midi_module.get_all_midi_messages()

                                                                               
                                                                                    
                                              
        no_events = len(midi_events) == 0
        are_events_sustains = [
            isinstance(event, (midi_message.SustainOn, midi_message.SustainOff))
            for event in midi_events
        ]
        only_sustain = all(are_events_sustains) and len(midi_events) > 0
        if no_events or only_sustain:
            return

                              
        waveform = self._synth.get_samples(midi_events)

                               
        waveform_name = self._record_dir / f"{self._counter:05d}.mp3"
        wf = wave.open(str(waveform_name), "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(self._sample_rate * self._playback_speed)
        wf.writeframes(waveform)                
        wf.close()

                                                                 
        filename = self._record_dir / f"{self._counter:05d}.mp4"
        temp_filename = self._record_dir / "temp.mp4"
        shutil.copyfile(filename, temp_filename)
        filename.unlink()

                                                                        
                                                         
        ret = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-i",
                str(temp_filename),
                "-i",
                str(waveform_name),
                "-map",
                "0",
                "-map",
                "1:a",
                "-c:v",
                "copy",
                "-shortest",
                str(filename),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            check=True,
        )
        if ret.returncode != 0:
            print(f"FFMPEG failed to add sound to video {temp_filename}.")

                                 
        temp_filename.unlink()
        waveform_name.unlink()

    def __del__(self) -> None:
        self._synth.stop()
