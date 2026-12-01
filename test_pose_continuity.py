"""Focused tests: pose-aware frame selection and allowlist-gap adjacency."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from recorded_avatar import HOP, RATE, Portrait, pose_penalty, signature


def profile(directory, features, poses=None, source=None):
    frames = []
    for _ in features:
        buf = BytesIO()
        Image.new("RGB", (16, 16), "gray").save(buf, "JPEG")
        frames.append(buf.getvalue())
    extra = {}
    if poses is not None:
        extra["pose"] = np.array(poses, dtype=np.float32)
    if source is not None:
        extra["source_index"] = np.array(source)
    path = Path(directory) / "p.npz"
    np.savez(path, version=1, features=features, offsets=np.cumsum([0] + list(map(len, frames))),
             jpeg=np.frombuffer(b"".join(frames), dtype=np.uint8), **extra)
    return path


def pose(x=100, roll=0.0, yaw=0.0):
    return [x, 100, 100, roll, yaw]


class PoseContinuityTest(unittest.TestCase):
    def setUp(self):
        t = np.arange(HOP) / RATE
        self.tone = 0.2 * np.sin(2 * np.pi * 440 * t)
        self.other = 0.2 * np.sin(2 * np.pi * 2400 * t)

    def test_penalty_zero_for_same_pose_and_capped(self):
        poses = np.array([pose(), pose(), pose(x=1e4, roll=80, yaw=1)], float)
        cost = pose_penalty(poses, 0)
        self.assertEqual(cost[1], 0)
        self.assertEqual(cost[2], 9.0)
        self.assertTrue(np.all(pose_penalty(np.full((2, 5), np.nan), 0) == 0))

    def test_equal_speech_picks_the_smoother_head(self):
        feat = [signature(self.tone)] * 3
        with tempfile.TemporaryDirectory() as d:
            # frame 0 is a profile view; frames 1 and 2 share the current head pose.
            path = profile(d, feat, [pose(roll=25, yaw=0.5), pose(), pose()], source=[0, 5, 9])
            plain = Portrait(path, pose_weight=0)
            plain.index = 2
            plain.select(self.tone)
            self.assertEqual(plain.index, 0)  # speech alone ties and takes the first frame
            model = Portrait(path)
            model.index = 2
            model.select(self.tone)
            self.assertIn(model.index, (1, 2))

    def test_clear_speech_match_beats_pose_penalty(self):
        feat = [signature(self.tone), signature(self.other)]
        with tempfile.TemporaryDirectory() as d:
            path = profile(d, feat, [pose(), pose(x=300, roll=30, yaw=0.8)], source=[0, 9])
            model = Portrait(path)
            model.index = 0
            model.select(self.other)
            self.assertEqual(model.index, 1)

    def test_no_continuation_across_an_allowlist_gap(self):
        feat = [signature(self.tone), signature(self.other)]
        with tempfile.TemporaryDirectory() as d:
            gap = Portrait(profile(d, feat, source=[10, 40]))
            self.assertFalse(gap.joined[1])
            gap.index = 0
            gap.select(self.other)  # frame 1 is not source-adjacent to frame 0
            self.assertEqual(gap.index, 1)
        with tempfile.TemporaryDirectory() as d:
            near = Portrait(profile(d, [signature(self.tone)] * 2, source=[10, 11]))
            self.assertTrue(near.joined[1])
            near.index = 0
            near.select(self.tone)
            self.assertEqual(near.index, 1)  # genuine neighbour is followed

    def test_frontal_never_selects_a_profile_view(self):
        features = [signature(np.zeros(HOP)), signature(self.other)] + [signature(self.tone)] * 8
        poses = [pose(yaw=0.8), pose(yaw=-0.6)] + [pose()] * 8
        with tempfile.TemporaryDirectory() as directory:
            path = profile(directory, features, poses, source=list(range(10)))
            model = Portrait(path, frontal=True)
            self.assertGreaterEqual(model.index, 2)
            model.index = 9
            for sound in (np.zeros(HOP), self.other, self.tone):
                model.select(sound)
                self.assertGreaterEqual(model.index, 2)

    def test_frontal_requires_enough_valid_pose_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            features = [signature(self.tone)] * 8
            with self.assertRaisesRegex(ValueError, "fitted with --pose"):
                Portrait(profile(directory, features), frontal=True)
            poses = [pose()] * 7 + [pose(yaw=np.nan)]
            with self.assertRaisesRegex(ValueError, "Only 7 near-frontal frames"):
                Portrait(profile(directory, features, poses), frontal=True)

    def test_continuous_plays_real_runs_without_crossing_gaps(self):
        features = [signature(self.tone)] * 12
        source = [*range(6), *range(20, 26)]
        with tempfile.TemporaryDirectory() as directory:
            model = Portrait(profile(directory, features, source=source), continuous=True)
            chosen = []
            for _ in range(18):
                model.select(self.tone)
                chosen.append(source[model.index])
            for start in (0, 6, 12):
                self.assertTrue(np.all(np.diff(chosen[start:start + 6]) == 1))

    def test_silence_gate_holds_a_resting_frame_and_leaves_on_speech(self):
        silent = signature(np.zeros(HOP))
        features = [silent] * 6 + [signature(self.tone)] * 6
        poses = [pose(roll=r) for r in (9, 9, 0, 0, 1, 9)] + [pose()] * 6
        quiet_hiss = 0.0014 * np.sin(2 * np.pi * 300 * np.arange(HOP) / RATE)  # about -57 dBFS
        with tempfile.TemporaryDirectory() as directory:
            path = profile(directory, features, poses, source=list(range(12)))
            model = Portrait(path, gate_silence=True)
            self.assertIn(model.rest, (2, 3))  # inside the pause, nearest the typical head pose
            for block in (np.zeros(HOP), quiet_hiss):
                model.index = 9
                chosen = []
                for _ in range(8):
                    model.select(block)
                    chosen.append(model.index)
                self.assertEqual(set(chosen[2:]), {model.rest})
            model.select(self.tone)
            self.assertGreaterEqual(model.index, 6)
            # Off by default: silence still follows the recording as before.
            plain = Portrait(path)
            self.assertIsNone(plain.rest)

    def test_silence_gate_stops_continuous_playback_in_silence(self):
        features = [signature(np.zeros(HOP))] * 6 + [signature(self.tone)] * 10
        with tempfile.TemporaryDirectory() as directory:
            path = profile(directory, features, source=list(range(16)))
            model = Portrait(path, continuous=True, gate_silence=True)
            model.select(self.tone)
            self.assertGreater(model.remaining, 0)
            for _ in range(5):
                model.select(np.zeros(HOP))
            self.assertEqual((model.index, model.remaining), (model.rest, 0))

    def test_idle_plays_a_real_quiet_stretch_back_and_forth(self):
        features = [signature(np.zeros(HOP))] * 60 + [signature(self.tone)] * 10
        with tempfile.TemporaryDirectory() as directory:
            path = profile(directory, features, [pose()] * 70, source=list(range(70)))
            model = Portrait(path, gate_silence=True, idle_slow=1)
            self.assertEqual(len(model.idle), 118)  # 60 forward, 58 back
            chosen = []
            for _ in range(130):
                model.select(np.zeros(HOP))
                chosen.append(model.index)
            idle = chosen[2:]  # the gate engages on the third quiet block
            self.assertTrue(all(i < 60 for i in idle))
            self.assertTrue(np.all(np.abs(np.diff(idle[:117])) == 1))  # real neighbours only, no pops
            self.assertGreater(len(set(idle)), 50)
            model.select(self.tone)
            self.assertGreaterEqual(model.index, 60)

    def test_idle_never_crosses_a_gap_in_the_recording(self):
        features = [signature(np.zeros(HOP))] * 70
        source = [*range(20), *range(40, 90)]  # 20 + 50 quiet frames, split by a gap
        with tempfile.TemporaryDirectory() as directory:
            model = Portrait(profile(directory, features, [pose()] * 70, source=source), gate_silence=True)
            self.assertEqual((int(model.idle.min()), int(model.idle.max())), (20, 69))  # the 50-frame run only

    def test_idle_picks_the_calmest_window_and_can_play_slower(self):
        features = [signature(np.zeros(HOP))] * 200
        poses = [pose(roll=8 * (-1) ** i) for i in range(100)] + [pose()] * 100  # first half fidgets
        with tempfile.TemporaryDirectory() as directory:
            path = profile(directory, features, poses, source=list(range(200)))
            model = Portrait(path, gate_silence=True, idle_window=80, idle_slow=1)
            self.assertGreaterEqual(int(model.idle.min()), 100)
            self.assertEqual(int(model.idle.max()) - int(model.idle.min()), 79)
            whole = Portrait(path, gate_silence=True, idle_window=0)
            self.assertEqual((int(whole.idle.min()), int(whole.idle.max())), (0, 199))
        with tempfile.TemporaryDirectory() as directory:
            path = profile(directory, [signature(np.zeros(HOP))] * 60, source=list(range(60)))
            model = Portrait(path, gate_silence=True, idle_slow=2)
            chosen = []
            for _ in range(12):
                model.select(np.zeros(HOP))
                chosen.append(model.index)
            self.assertEqual(chosen[2:8], [0, 0, 1, 1, 2, 2])  # each recorded frame shown twice

    def test_legacy_profile_without_extra_fields(self):
        with tempfile.TemporaryDirectory() as d:
            model = Portrait(profile(d, [signature(self.tone)] * 2))
            self.assertIsNone(model.poses)
            self.assertTrue(model.joined.all())
            model.select(self.tone)


if __name__ == "__main__":
    unittest.main()
