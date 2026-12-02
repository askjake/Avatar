"""Tests for how the Settings window saves the microphone choice (no window needed)."""
import unittest

from settings_ui import mic_settings

MICS = [("System default", None), ("1: Microphone (USB Audio Device)", 1), ("2: Microphone (2- G733 Gaming Head", 2)]
NAMES = {1: "Microphone (USB Audio Device)", 2: "Microphone (2- G733 Gaming Head"}


class MicSettingsTest(unittest.TestCase):
    def test_leaving_the_choice_alone_keeps_mic_name_and_device_exactly(self):
        cfg = dict(mic_device=1, mic_name="G733")           # the real case: the name resolves to device 2
        self.assertEqual(mic_settings(cfg, MICS, selected=2, shown=2, name_of=NAMES.get),
                         dict(mic_device=1, mic_name="G733"))

    def test_picking_another_mic_updates_the_name_too(self):
        cfg = dict(mic_device=1, mic_name="G733")
        self.assertEqual(mic_settings(cfg, MICS, selected=1, shown=2, name_of=NAMES.get),
                         dict(mic_device=1, mic_name="Microphone (USB Audio Device)"))
        self.assertEqual(mic_settings(dict(mic_device=1, mic_name=""), MICS, selected=2, shown=1, name_of=NAMES.get),
                         dict(mic_device=2, mic_name="Microphone (2- G733 Gaming Head"))

    def test_system_default_clears_the_name(self):
        self.assertEqual(mic_settings(dict(mic_device=2, mic_name="G733"), MICS, selected=0, shown=2, name_of=NAMES.get),
                         dict(mic_device=None, mic_name=""))

    def test_a_missing_mic_name_key_is_fine(self):
        self.assertEqual(mic_settings(dict(mic_device=None), MICS, selected=0, shown=0),
                         dict(mic_device=None, mic_name=""))


if __name__ == "__main__":
    unittest.main()
