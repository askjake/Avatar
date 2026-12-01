"""Tests for the recorded-avatar style in the tray app (no microphone, camera or window needed)."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import config
from audio_monitor import RING_SAMPLES, AudioMonitor
from avatar_renderer import H, W
from recorded_avatar import HOP, RATE, signature
from recorded_renderer import RecordedAvatarRenderer
from test_pose_continuity import pose, profile


def quiet_then_speech(directory):
    features = [signature(np.zeros(HOP))] * 60 + [signature(0.2 * np.sin(2 * np.pi * 440 * np.arange(HOP) / RATE))] * 40
    return profile(directory, features, [pose()] * 100, source=list(range(100)))


class RecordedTrayTest(unittest.TestCase):
    def test_audio_keeps_the_latest_50ms_and_goes_silent_when_the_mic_stops(self):
        audio = AudioMonitor()
        for value in (0.1, 0.2):
            audio._callback(np.full((512, 1), value, dtype="float32"), 512, None, None)
        block = audio.latest_block()
        self.assertEqual(block.shape, (RING_SAMPLES,))
        self.assertTrue(np.all(block[-512:] == np.float32(0.2)))
        self.assertTrue(np.all(block[:288] == np.float32(0.1)))
        audio._last_block -= 1.0  # no samples for a second: the mic has stopped
        self.assertFalse(audio.latest_block().any())

    def test_microphone_resolved_by_name_prefers_mme_and_falls_back(self):
        devices = [dict(name="Microphone (USB Audio Device)", max_input_channels=1, hostapi=0),
                   dict(name="Microphone (G733 Gaming Headset)", max_input_channels=1, hostapi=1),
                   dict(name="Microphone (2- G733 Gaming Head", max_input_channels=1, hostapi=0)]
        fake = types.SimpleNamespace(query_hostapis=lambda: [dict(name="MME"), dict(name="Windows WASAPI")],
                                     query_devices=lambda: devices)
        with mock.patch.dict(sys.modules, {"sounddevice": fake}):
            self.assertEqual(config.resolve_mic(dict(mic_device=1, mic_name="g733")), 2)
            self.assertEqual(config.resolve_mic(dict(mic_device=1, mic_name="nothing like this")), 1)
            self.assertEqual(config.resolve_mic(dict(mic_device=1, mic_name="")), 1)

    def test_renderer_idles_in_silence_and_speaks_with_sound(self):
        with tempfile.TemporaryDirectory() as directory:
            renderer = RecordedAvatarRenderer(dict(recorded_profile=str(quiet_then_speech(directory))))
            self.assertIsNone(renderer.load_error)
            for _ in range(6):
                image = renderer.render(np.zeros(RING_SAMPLES, dtype="float32"))
            self.assertEqual(image.shape, (H, W, 3))
            self.assertLess(renderer.model.index, 60)
            tone = (0.2 * np.sin(2 * np.pi * 440 * np.arange(RING_SAMPLES) / RATE)).astype("float32")
            for _ in range(4):
                renderer.render(tone)
            self.assertGreaterEqual(renderer.model.index, 60)

    def test_missing_profile_is_reported_not_raised(self):
        renderer = RecordedAvatarRenderer(dict(recorded_profile=str(Path(tempfile.gettempdir()) / "no-such-profile.npz")))
        self.assertIsNotNone(renderer.load_error)

    def test_tray_toggle_switches_styles_and_never_saves_a_failed_one(self):
        from avatar_renderer import AvatarRenderer
        from main import App
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(config.DEFAULTS, style="cartoon", mic_device=None, mic_name="",
                       recorded=False, recorded_profile=str(quiet_then_speech(directory)))
            saved = []
            with mock.patch.object(config, "save_config", lambda c: saved.append(dict(c))):
                app = App(cfg)
                self.assertFalse(app.recorded_active())
                self.assertIsInstance(app.renderer, AvatarRenderer)
                app.toggle_recorded()
                self.assertTrue(app.recorded_active())
                self.assertEqual(app.frame().shape, (H, W, 3))
                self.assertTrue(saved[-1]["recorded"])
                app.toggle_recorded()
                self.assertFalse(app.recorded_active())
                self.assertIsInstance(app.renderer, AvatarRenderer)
                self.assertFalse(saved[-1]["recorded"])
                app.cfg["recorded_profile"] = str(Path(directory) / "missing.npz")
                before = len(saved)
                app.toggle_recorded()
                self.assertFalse(app.recorded_active())
                self.assertIn("unavailable", app.status.lower())
                self.assertTrue(all(not c["recorded"] for c in saved[before:]))

    def test_tray_menu_has_the_recorded_item_only_when_wired(self):
        from tray import build_tray
        nothing = lambda *a: None
        plain = build_tray(lambda: "ok", nothing, nothing, nothing, "#F1C27D", "#4A2C17")
        wired = build_tray(lambda: "ok", nothing, nothing, nothing, "#F1C27D", "#4A2C17",
                           is_recorded=lambda: True, on_recorded=nothing)
        label = lambda icon: [str(item.text) for item in icon.menu.items]
        self.assertFalse(any("Recorded" in t for t in label(plain)))
        self.assertTrue(any("Recorded" in t for t in label(wired)))
        item = next(i for i in wired.menu.items if "Recorded" in str(i.text))
        self.assertTrue(item.checked)


if __name__ == "__main__":
    unittest.main()
