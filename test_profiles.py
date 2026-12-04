"""Tests for recorded-avatar profiles: discovery, tray submenu, switching, and longer enrollment."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import config
import profiles
import recorded_avatar
from avatar_renderer import H, W
from test_recorded_expression import recorded_profile


def make(folder, name, **kw):
    Path(folder).mkdir(parents=True, exist_ok=True)
    return Path(recorded_profile(folder, **kw)).rename(Path(folder) / (name + ".npz"))


class FindProfilesTest(unittest.TestCase):
    def test_lists_pose_profiles_only_with_readable_labels(self):
        with tempfile.TemporaryDirectory() as d:
            a = make(Path(d) / "pose-run", "jake_hp")
            b = make(Path(d) / "new", "interview")
            np.savez(Path(d) / "old_without_pose.npz", version=1, features=np.zeros((3, 13)))
            (Path(d) / "broken.npz").write_bytes(b"not a zip")
            self.assertEqual(profiles.find_profiles(d), [("interview", str(b)), ("jake_hp", str(a))])

    def test_duplicate_names_get_their_folder_and_current_is_always_listed(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as elsewhere:
            make(Path(d) / "a", "jake")
            make(Path(d) / "b", "jake")
            outside = make(elsewhere, "travel")
            labels = [label for label, _ in profiles.find_profiles(d, current=str(outside))]
            self.assertEqual(labels, ["a/jake", "b/jake", "travel"])
            self.assertEqual(profiles.find_profiles(Path(d) / "missing"), [])

    def test_same_file_ignores_case_and_relative_paths(self):
        self.assertTrue(profiles.same_file("C:/X/p.npz", "c:\\x\\P.NPZ") or not hasattr(__import__("os"), "add_dll_directory"))
        self.assertFalse(profiles.same_file("", "x"))


class LongerEnrollmentTest(unittest.TestCase):
    def test_audio_reads_the_whole_file_when_max_seconds_is_zero(self):
        calls = []
        fake = lambda *a: calls.append(a) or np.zeros(1600, "<f4").tobytes()
        with mock.patch.object(recorded_avatar, "ffmpeg", fake):
            self.assertEqual(recorded_avatar.audio_blocks("x.mp4", 0).shape, (2, recorded_avatar.HOP))
            recorded_avatar.audio_blocks("x.mp4", 90)
        self.assertNotIn("-t", calls[0])
        self.assertIn("-t", calls[1])

    def test_fit_passes_the_limit_to_video_extraction(self):
        for limit, expect in ((0, False), (240, True)):
            seen = []
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(recorded_avatar, "audio_blocks", lambda s, n: seen.append(("audio", n)) or np.zeros((100, 800))), \
                    mock.patch.object(recorded_avatar, "ffmpeg", lambda *a: seen.append(("video", a)) or b""):
                with self.assertRaises(ValueError):           # no frames were really written
                    recorded_avatar.fit(Path(d) / "s.mp4", Path(d) / "p.npz", max_seconds=limit)
            self.assertEqual(seen[0], ("audio", limit))
            self.assertEqual("-t" in seen[1][1], expect)
        self.assertEqual(recorded_avatar.MAX_SECONDS, 90)


class SwitchProfilesTest(unittest.TestCase):
    def test_tray_app_switches_between_profiles_and_keeps_the_current_one_on_failure(self):
        from main import App
        from recorded_renderer import RecordedAvatarRenderer
        with tempfile.TemporaryDirectory() as d:
            first, second = make(Path(d) / "x", "first"), make(Path(d) / "y", "second")
            cfg = dict(config.DEFAULTS, style="cartoon", mic_device=None, mic_name="", recorded=True,
                       recorded_profile=str(first), recorded_profiles_dir=d)
            saved = []
            with mock.patch.object(config, "save_config", lambda c: saved.append(dict(c))):
                app = App(cfg)
                self.assertEqual([label for label, _ in app.profile_entries()], ["first", "second"])
                self.assertTrue(app.is_profile_active(str(first)))
                self.assertTrue(app.select_profile(str(second)))
                self.assertIsInstance(app.renderer, RecordedAvatarRenderer)
                self.assertTrue(app.is_profile_active(str(second)))
                self.assertFalse(app.is_profile_active(str(first)))
                self.assertEqual(saved[-1]["recorded_profile"], str(second))
                self.assertEqual(app.frame().shape, (H, W, 3))
                before, renderer = len(saved), app.renderer
                self.assertFalse(app.select_profile(str(Path(d) / "missing.npz")))
                self.assertIs(app.renderer, renderer)              # still showing the second profile
                self.assertEqual(len(saved), before)                # and nothing was saved
                self.assertIn("unavailable", app.status.lower())
                self.assertTrue(app.select_profile(str(second)))    # already active: no reload
                self.assertIs(app.renderer, renderer)

    def test_tray_submenu_lists_profiles_with_the_active_one_checked(self):
        from tray import build_tray
        nothing = lambda *a: None
        entries = [("first", "p1"), ("second", "p2")]
        picked = []
        icon = build_tray(lambda: "ok", nothing, nothing, nothing, "#F1C27D", "#4A2C17",
                          is_recorded=lambda: True, on_recorded=nothing,
                          profiles=lambda: entries, is_profile=lambda p: p == "p2", on_profile=picked.append)
        item = next(i for i in icon.menu.items if str(i.text) == "Recorded avatar profile")
        sub = [i for i in item.submenu.items if i is not item.submenu.SEPARATOR]
        self.assertEqual([str(i.text) for i in sub], ["first", "second", "Refresh list"])
        self.assertEqual([i.checked for i in sub[:2]], [False, True])
        self.assertTrue(all(i.radio for i in sub[:2]))
        sub[0](icon)
        self.assertEqual(picked, ["p1"])
        entries.clear()
        self.assertEqual([str(i.text) for i in item.submenu.items if i is not item.submenu.SEPARATOR],
                         ["(no profiles found)", "Refresh list"])
        plain = build_tray(lambda: "ok", nothing, nothing, nothing, "#F1C27D", "#4A2C17")
        self.assertFalse(any("profile" in str(i.text) for i in plain.menu.items))


if __name__ == "__main__":
    unittest.main()
