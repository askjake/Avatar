"""Tests for voice emotion on the recorded avatar (no microphone, camera or window needed)."""
import math
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import config
from audio_monitor import RING_SAMPLES
from avatar_renderer import H, W
from recorded_avatar import HOP, signature
from recorded_expression import BOX, RecordedExpression
from recorded_renderer import RecordedAvatarRenderer

SOURCE = (640, 360)                       # what the HP-camera profile stores; scales to 960x540 exactly
FACE = [320.0, 168.0, 85.0, 0.0, 0.0]     # cx, cy, scale, roll, yaw


def recorded_profile(directory, poses=None, frames=100):
    """A profile whose every frame is the same vertical ramp, so any change comes from the expression."""
    ramp = np.tile(np.linspace(0, 255, SOURCE[1], dtype=np.uint8)[:, None, None], (1, SOURCE[0], 3))
    buf = BytesIO()
    Image.fromarray(ramp).save(buf, "PNG")      # lossless, so decoded pixels equal the ramp
    picture = buf.getvalue()
    features = np.stack([signature(np.zeros(HOP))] * frames)
    poses = [FACE] * frames if poses is None else poses
    path = Path(directory) / "p.npz"
    np.savez(path, version=1, features=features, offsets=np.cumsum([0] + [len(picture)] * frames),
             jpeg=np.frombuffer(picture * frames, dtype=np.uint8), pose=np.array(poses, dtype=np.float32),
             source_index=np.arange(frames))
    return path


def ramp_frame(steep_at=None):
    """A vertical brightness ramp. With steep_at=y it is 1.5 grey levels per row around that row, so a few
    pixels of vertical motion there are easy to measure; otherwise it spans the whole height."""
    if steep_at is None:
        column = np.linspace(0, 255, H, dtype=np.uint8)
    else:
        column = np.clip((np.arange(H) - steep_at) * 1.5 + 128, 0, 255).astype(np.uint8)
    return np.tile(column[:, None, None], (1, W, 3))


class RecordedExpressionTest(unittest.TestCase):
    def setUp(self):
        self.expr = RecordedExpression(np.array([FACE] * 4, dtype=float), SOURCE, (W, H))

    def test_eyes_and_mouth_are_placed_from_the_pose(self):
        lm = self.expr.landmarks(0)
        # The 640x360 recording fills the 960x540 frame at 1.5x, so the face centre is (480, 252).
        self.assertAlmostEqual(lm["scale"], 127.5)
        self.assertAlmostEqual(lm["left_eye"][0], 480 - 0.218 * 127.5, places=3)
        self.assertAlmostEqual(lm["left_eye"][1], 252 - 0.273 * 127.5, places=3)
        self.assertLess(lm["left_eye"][0], lm["mouth"][0])
        self.assertLess(lm["mouth"][0], lm["right_eye"][0])
        self.assertLess(lm["right_eye"][1], lm["mouth"][1])      # eyes above the mouth

    def test_a_rolled_head_rolls_the_eye_line(self):
        rolled = RecordedExpression(np.array([[320, 168, 85, 10.0, 0]], dtype=float), SOURCE, (W, H)).landmarks(0)
        dx = rolled["right_eye"][0] - rolled["left_eye"][0]
        dy = rolled["right_eye"][1] - rolled["left_eye"][1]
        self.assertAlmostEqual(math.degrees(math.atan2(dy, dx)), 10.0, delta=1.5)

    def test_letterboxed_recordings_are_mapped_through_the_padding(self):
        wide = RecordedExpression(np.array([FACE], dtype=float), (640, 480), (W, H))   # 4:3 -> pillarboxed
        self.assertAlmostEqual(wide.k, 1.125)
        self.assertAlmostEqual(wide.ox, 120.0)
        self.assertAlmostEqual(wide.landmarks(0)["centre"][0], 320 * 1.125 + 120)

    def test_near_zero_expression_returns_the_same_frame(self):
        frame = ramp_frame()
        self.assertIs(self.expr.apply(frame, 0, 0.0), frame)
        self.assertIs(self.expr.apply(frame, 0, 0.01), frame)

    def test_smile_and_frown_move_the_mouth_corners_in_opposite_directions(self):
        lm = self.expr.landmarks(0)
        frame = ramp_frame(steep_at=lm["mouth"][1])
        before = frame.copy()
        corners = [(int(lm["mouth"][0] + side * lm["mouth_hw"] * 0.9), int(lm["mouth"][1])) for side in (-1, 1)]
        smile = self.expr.apply(frame, 0, 1.0).astype(int)
        frown = self.expr.apply(frame, 0, -1.0).astype(int)
        self.assertTrue(np.array_equal(frame, before), "the input frame must not be modified")
        for x, y in corners:
            # Sampling from lower rows of a ramp gives brighter pixels: the corner content moved UP (smile).
            self.assertGreater(smile[y, x, 0], int(before[y, x, 0]) + 4)    # >= ~3 px up
            self.assertLess(frown[y, x, 0], int(before[y, x, 0]) - 4)       # >= ~3 px down

    def test_only_a_box_around_the_face_changes(self):
        frame = ramp_frame()
        for value in (1.0, -1.0, 0.4):
            changed = np.any(self.expr.apply(frame, 0, value) != frame, axis=2)
            ys, xs = np.nonzero(changed)
            self.assertTrue(len(xs) > 200)
            cx, cy, s = 480, 252, 127.5
            self.assertGreaterEqual(xs.min(), cx + BOX[0] * s - 1)
            self.assertLessEqual(xs.max(), cx + BOX[2] * s + 1)
            self.assertGreaterEqual(ys.min(), cy + BOX[1] * s - 1)
            self.assertLessEqual(ys.max(), cy + BOX[3] * s + 1)

    def test_strength_scales_with_the_expression_and_is_clamped(self):
        frame = ramp_frame()
        weak = np.abs(self.expr.apply(frame, 0, 0.3).astype(int) - frame).sum()
        strong = np.abs(self.expr.apply(frame, 0, 1.0).astype(int) - frame).sum()
        self.assertGreater(strong, weak * 1.5)
        self.assertTrue(np.array_equal(self.expr.apply(frame, 0, 5.0), self.expr.apply(frame, 0, 1.0)))

    def test_missing_face_pose_falls_back_to_the_typical_pose(self):
        poses = np.array([FACE, [np.nan] * 5, FACE], dtype=float)
        expr = RecordedExpression(poses, SOURCE, (W, H))
        self.assertEqual(expr.landmarks(1)["mouth"], expr.landmarks(0)["mouth"])
        self.assertTrue(np.array_equal(expr.apply(ramp_frame(), 1, 1.0), expr.apply(ramp_frame(), 0, 1.0)))

    def test_unusable_or_off_screen_poses_are_harmless(self):
        frame = ramp_frame()
        none = RecordedExpression(None, SOURCE, (W, H))
        self.assertFalse(none.usable)
        self.assertIsNone(none.landmarks(0))
        self.assertIs(none.apply(frame, 0, 1.0), frame)
        blank = RecordedExpression(np.full((3, 5), np.nan), SOURCE, (W, H))
        self.assertFalse(blank.usable)
        away = RecordedExpression(np.array([[9000, 9000, 85, 0, 0]], dtype=float), SOURCE, (W, H))
        self.assertIs(away.apply(frame, 0, 1.0), frame)
        self.assertIs(self.expr.apply(frame, 999, 1.0), frame)      # index out of range


class ExpressionStrengthTest(unittest.TestCase):
    def displacement(self, strength, value=1.0):
        expr = RecordedExpression(np.array([FACE], dtype=float), SOURCE, (W, H), strength)
        lm = expr.landmarks(0)
        frame = ramp_frame(steep_at=lm["mouth"][1])
        x, y = int(lm["mouth"][0] + lm["mouth_hw"] * 0.9), int(lm["mouth"][1])
        return (int(expr.apply(frame, 0, value)[y, x, 0]) - int(frame[y, x, 0])) / 1.5      # rows moved (1.5 grey per row)

    def test_default_strength_is_one_and_a_half(self):
        self.assertEqual(RecordedExpression(np.array([FACE], dtype=float), SOURCE, (W, H)).strength, 1.5)

    def test_a_higher_strength_moves_the_mouth_corners_further(self):
        low, mid, high = self.displacement(0.5), self.displacement(1.0), self.displacement(2.0)
        self.assertGreater(mid, low * 1.3)
        self.assertGreater(high, mid * 1.3)
        self.assertLess(self.displacement(1.5, -1.0), -low)

    def test_bad_or_extreme_strengths_are_clamped_not_fatal(self):
        build = lambda s: RecordedExpression(np.array([FACE], dtype=float), SOURCE, (W, H), s).strength
        self.assertEqual(build(99), 2.0)
        self.assertEqual(build(0), 0.5)
        self.assertEqual(build(-2), 0.5)
        for bad in (None, "strong", float("nan"), float("inf")):
            self.assertEqual(build(bad), 1.5 if bad != float("inf") else 1.5)

    def test_renderer_reads_the_setting_from_the_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(recorded_profile(directory))
            self.assertEqual(RecordedAvatarRenderer(dict(recorded_profile=path)).expression.strength, 1.5)
            self.assertEqual(RecordedAvatarRenderer(dict(recorded_profile=path, expression_strength=1.8)).expression.strength, 1.8)
            self.assertEqual(config.DEFAULTS["expression_strength"], 1.5)


class RecordedRendererExpressionTest(unittest.TestCase):
    def test_renderer_applies_voice_emotion_without_corrupting_the_cached_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            renderer = RecordedAvatarRenderer(dict(recorded_profile=str(recorded_profile(directory))))
            self.assertIsNone(renderer.load_error)
            self.assertIsNotNone(renderer.expression)
            quiet = np.zeros(RING_SAMPLES, dtype="float32")
            neutral = renderer.render(quiet).copy()
            smiling = renderer.render(quiet, expression=0.9)
            self.assertEqual(smiling.shape, (H, W, 3))
            self.assertFalse(np.array_equal(smiling, neutral))
            again = renderer.render(quiet)                       # the player's cached frame must be intact
            self.assertTrue(np.array_equal(again, neutral))
            self.assertTrue(np.array_equal(renderer.render(quiet, expression=0.0), neutral))

    def test_profile_with_no_usable_pose_still_plays_without_emotion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = recorded_profile(directory)
            renderer = RecordedAvatarRenderer(dict(recorded_profile=str(path)))
            with mock.patch("recorded_renderer.RecordedExpression", side_effect=RuntimeError("boom")):
                broken = RecordedAvatarRenderer(dict(recorded_profile=str(path)))
            self.assertIsNone(broken.load_error)
            self.assertIsNone(broken.expression)
            self.assertIn("boom", broken.expression_error)
            self.assertEqual(broken.render(np.zeros(RING_SAMPLES, dtype="float32"), expression=1.0).shape, (H, W, 3))
            self.assertIsNotNone(renderer.expression)


class AppWiringTest(unittest.TestCase):
    def make_app(self, directory, **extra):
        from main import App
        cfg = dict(config.DEFAULTS, style="cartoon", mic_device=None, mic_name="", recorded=True,
                   recorded_profile=str(recorded_profile(directory)), **extra)
        return App(cfg)

    def test_voice_emotion_is_switched_on_for_the_recorded_avatar(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory, voice_expressions=True)
            self.assertTrue(app.recorded_active())
            self.assertIsNotNone(app.audio._expression)

    def test_the_voice_expressions_setting_turns_it_off(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory, voice_expressions=False)
            self.assertTrue(app.recorded_active())
            self.assertIsNone(app.audio._expression)

    def test_frames_carry_the_current_voice_expression(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory, voice_expressions=True)
            calls = []
            real = app.renderer.render
            app.renderer.render = lambda block, expression=0.0: calls.append(expression) or real(block, expression=expression)
            with mock.patch.object(app.audio, "get_portrait_state", return_value=(0.0, 0.7)):
                frame = app.frame()
            self.assertEqual(calls, [0.7])
            self.assertEqual(frame.shape, (H, W, 3))

    def test_toggling_back_and_forth_keeps_emotion_on_only_where_it_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            app = self.make_app(directory, voice_expressions=True)
            with mock.patch.object(config, "save_config", lambda c: None):
                app.toggle_recorded()                  # -> cartoon face: no portrait emotion
                self.assertFalse(app.recorded_active())
                self.assertIsNone(app.audio._expression)
                app.toggle_recorded()                  # -> recorded again
                self.assertTrue(app.recorded_active())
                self.assertIsNotNone(app.audio._expression)


if __name__ == "__main__":
    unittest.main()
