"""Regression test for sound-driven frame selection with equally loud tones."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from recorded_avatar import HOP, RATE, Portrait, signature


class RecordingTest(unittest.TestCase):
    def test_matching_and_pixels(self):
        time = np.arange(HOP) / RATE
        sounds = [np.zeros(HOP)] + [0.2 * np.sin(2 * np.pi * f * time) for f in (320, 2400)]
        colors = ["black", "red", "blue"]
        frames = []
        for color in colors:
            buf = BytesIO()
            Image.new("RGB", (16, 16), color).save(buf, "JPEG")
            frames.append(buf.getvalue())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.npz"
            np.savez(path, version=1, features=[signature(s) for s in sounds],
                     offsets=np.cumsum([0] + list(map(len, frames))),
                     jpeg=np.frombuffer(b"".join(frames), dtype=np.uint8))
            model = Portrait(path)
            for idx in (0, 1, 2, 0):
                model.select(sounds[idx])
                self.assertEqual(model.index, idx)
                frame = model.frame((32, 24))
                self.assertEqual(frame.shape, (24, 32, 3))
                target = np.array(Image.new("RGB", (1, 1), colors[idx]))[0, 0]
                np.testing.assert_allclose(frame[12, 16], target, atol=3)


if __name__ == "__main__":
    unittest.main()
