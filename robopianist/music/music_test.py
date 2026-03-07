                                         
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

"""Tests for library.py."""

from absl.testing import absltest, parameterized

from robopianist import _PROJECT_ROOT, music
from robopianist.music import midi_file

_PIG_DIR = _PROJECT_ROOT / "robopianist" / "music" / "data" / "pig_single_finger"


@absltest.skipIf(not _PIG_DIR.exists(), "PIG dataset not found.")
class ConstantsTest(parameterized.TestCase):
    def test_constants(self) -> None:
                                                 
        self.assertNotEmpty(music.ALL)
        self.assertNotEmpty(music.DEBUG_MIDIS)
        self.assertNotEmpty(music.PIG_MIDIS)
        self.assertNotEmpty(music.ETUDE_MIDIS)

                                       
        self.assertEqual(music.ALL, music.DEBUG_MIDIS + music.PIG_MIDIS)

                                              
        self.assertTrue(set(music.ETUDE_MIDIS).issubset(set(music.PIG_MIDIS)))


@absltest.skipIf(not _PIG_DIR.exists(), "PIG dataset not found.")
class LoadTest(parameterized.TestCase):
    def test_raises_key_error_on_invalid_midi(self) -> None:
        """Test that loading an invalid string MIDI raises a KeyError."""
        with self.assertRaises(KeyError):
            music.load("invalid_midi")

    @parameterized.parameters(*music.ALL)
    def test_midis_in_library(self, midi_name: str) -> None:
        """Test that all midis in the library can be loaded."""
        self.assertIsInstance(music.load(midi_name), midi_file.MidiFile)

    @parameterized.parameters(*music.ALL)
    def test_fingering_available_for_all_timesteps(self, midi_name: str) -> None:
        """Test that all midis in the library have fingering annotations for all
        timesteps."""
        midi = music.load(midi_name).trim_silence()
        traj = midi_file.NoteTrajectory.from_midi(midi, dt=0.05)
        for timestep in traj.notes:
            for note in timestep:
                                                                                       
                self.assertGreater(note.fingering, -1)
                self.assertLess(note.fingering, 10)


if __name__ == "__main__":
    absltest.main()
