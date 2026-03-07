                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

"""Audio playback utils."""

import time

import numpy as np
import pyaudio

from robopianist.music import constants as consts


def play_sound(
    waveform: np.ndarray, sampling_rate: int = consts.SAMPLING_RATE, chunk: int = 1024
) -> None:
    """Play a waveform using PyAudio."""
    if waveform.dtype != np.int16:
        raise ValueError("waveform must be an np.int16 array.")

                                                   
    def chunkifier():
        for i in range(0, len(waveform), chunk):
            yield waveform[i : i + chunk]

    audio_generator = chunkifier()

    def callback(in_data, frame_count, time_info, status):
        del in_data, frame_count, time_info, status
        return (next(audio_generator), pyaudio.paContinue)

    p = pyaudio.PyAudio()

    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=sampling_rate,
        output=True,
        frames_per_buffer=chunk,
        stream_callback=callback,
    )

    try:
        stream.start_stream()
        while stream.is_active():
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Ctrl-C detected. Stopping playback.")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
