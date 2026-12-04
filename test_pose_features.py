"""Tests for pose extraction: GPU splitting, ordering, and the face_alignment compile switch (no GPU needed)."""
import sys
import types
import unittest
from unittest import mock

import numpy as np

import pose_features as pf


class SplitTest(unittest.TestCase):
    def test_chunks_cover_every_frame_once_in_order(self):
        for count, parts in ((10, 2), (11, 2), (54427, 2), (7, 3), (3, 8), (1, 2)):
            chunks = pf.split(count, parts)
            self.assertEqual(chunks[0][0], 0)
            self.assertEqual(chunks[-1][1], count)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(chunks, chunks[1:])))
            sizes = [b - a for a, b in chunks]
            self.assertLessEqual(max(sizes) - min(sizes), 1)
            self.assertTrue(all(s > 0 for s in sizes))


class DevicesTest(unittest.TestCase):
    def fake_torch(self, count):
        return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: count > 0, device_count=lambda: count))

    def test_all_gpus_by_default_and_env_overrides(self):
        with mock.patch.dict(sys.modules, {"torch": self.fake_torch(2)}):
            self.assertEqual(pf.devices(""), ["cuda:0", "cuda:1"])
            self.assertEqual(pf.devices("1"), ["cuda:1"])
            self.assertEqual(pf.devices("0, 1"), ["cuda:0", "cuda:1"])
            self.assertEqual(pf.devices("7"), ["cuda:0"])          # no such GPU: fall back to the first
            self.assertEqual(pf.devices("cpu"), ["cpu"])
        with mock.patch.dict(sys.modules, {"torch": self.fake_torch(0)}):
            self.assertEqual(pf.devices(""), ["cpu"])


class ExtractTest(unittest.TestCase):
    def test_single_device_keeps_order_and_small_jobs_use_one_gpu(self):
        seen = []
        def chunk(job):
            seen.append((job[0], len(job[1])))
            return np.array([[float(x[0])] * 5 for x in job[1]], dtype=np.float32)
        frames = [bytes([i]) for i in range(50)]
        with mock.patch.object(pf, "_extract_chunk", chunk):
            out = pf.extract(frames, use=["cuda:0", "cuda:1"])      # 50 frames < 2 x MIN_FRAMES_PER_GPU
        self.assertEqual(seen, [("cuda:0", 50)])
        self.assertTrue(np.array_equal(out[:, 0], np.arange(50, dtype=np.float32)))
        self.assertEqual(pf.extract([], use=["cpu"]).shape, (0, 5))

    def test_aligner_turns_compilation_off_when_supported(self):
        made = []
        class FaceAlignment:
            def __init__(self, kind, device="cuda", flip_input=True, compile=True):
                made.append(dict(device=device, flip_input=flip_input, compile=compile))
        new = types.SimpleNamespace(LandmarksType=types.SimpleNamespace(TWO_D="2d"), FaceAlignment=FaceAlignment)
        class OldFaceAlignment:
            def __init__(self, kind, device="cuda", flip_input=True):
                made.append(dict(device=device, old=True))
        old = types.SimpleNamespace(LandmarksType=types.SimpleNamespace(_2D="2d"), FaceAlignment=OldFaceAlignment)
        with mock.patch.dict(sys.modules, {"face_alignment": new}):
            pf._aligner("cuda:1")
        with mock.patch.dict(sys.modules, {"face_alignment": old}):
            pf._aligner("cuda:0")
        self.assertEqual(made, [dict(device="cuda:1", flip_input=False, compile=False), dict(device="cuda:0", old=True)])


if __name__ == "__main__":
    unittest.main()
