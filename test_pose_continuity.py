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

    def test_legacy_profile_without_extra_fields(self):
        with tempfile.TemporaryDirectory() as d:
            model = Portrait(profile(d, [signature(self.tone)] * 2))
            self.assertIsNone(model.poses)
            self.assertTrue(model.joined.all())
            model.select(self.tone)


if __name__ == "__main__":
    unittest.main()
