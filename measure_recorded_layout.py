"""measure_recorded_layout.py - re-measure recorded_expression.LAYOUT for your own recording profile.

Run it only if you enroll with a different camera or framing (the numbers in recorded_expression.py came
from the HP-camera profile). It runs MediaPipe on frontal frames of the profile, compares eyes and mouth
with the stored face pose, and prints a LAYOUT line to paste into recorded_expression.py. Nothing is
saved or uploaded and no image is written.

    .venv-avatar312\\Scripts\\python.exe measure_recorded_layout.py [profile.npz]
"""
import io
import math
import sys

import numpy as np
from PIL import Image

import config

EYE_RINGS = [(33, 159, 133, 145), (362, 386, 263, 374)]     # same MediaPipe points as landmarks.py


def main():
    import mediapipe as mp
    path = sys.argv[1] if len(sys.argv) > 1 else config.load_config()["recorded_profile"]
    with np.load(path, allow_pickle=False) as data:
        offsets, jpeg, poses = data["offsets"], data["jpeg"], data["pose"].astype(float)
    good = (np.isfinite(poses).all(axis=1) & (poses[:, 2] > 0) & (np.abs(poses[:, 3]) <= 15)
            & (np.abs(poses[:, 4]) <= 0.2))
    frames = np.flatnonzero(good)
    if len(frames) < 10:
        sys.exit("Fewer than 10 near-frontal frames with a face pose in this profile.")
    rows = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True) as mesh:
        for i in frames[np.linspace(0, len(frames) - 1, min(80, len(frames))).astype(int)]:
            with Image.open(io.BytesIO(jpeg[offsets[i]:offsets[i + 1]].tobytes())) as img:
                w, h = img.size
                found = mesh.process(np.asarray(img.convert("RGB"))).multi_face_landmarks
            if not found:
                continue
            p = lambda j: np.array([found[0].landmark[j].x * w, found[0].landmark[j].y * h])
            cx, cy, scale, roll = poses[i, :4]
            cos, sin = math.cos(math.radians(-roll)), math.sin(math.radians(-roll))
            norm = lambda v: np.array([cos * v[0] - sin * v[1], sin * v[0] + cos * v[1]]) / scale
            eyes = sorted((np.mean([p(j) for j in ring], axis=0) for ring in EYE_RINGS), key=lambda q: q[0])
            rows.append(np.concatenate([norm(eyes[0] - (cx, cy)), norm(eyes[1] - (cx, cy)),
                                        norm((p(13) + p(14)) / 2 - (cx, cy)),
                                        [np.linalg.norm(p(308) - p(78)) / scale / 2]]))
    if len(rows) < 10:
        sys.exit("MediaPipe found a face in only %d frames." % len(rows))
    m, sd = np.mean(rows, axis=0), np.std(rows, axis=0)
    print("%d frames measured; largest spread %.3f of the face scale (under ~0.04 is good)" % (len(rows), sd.max()))
    print("LAYOUT = dict(left_eye=(%+.3f, %+.3f), right_eye=(%+.3f, %+.3f), mouth=(%+.3f, %+.3f), mouth_hw=%.3f)"
          % tuple(m))


if __name__ == "__main__":
    main()
