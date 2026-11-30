"""Offline face pose (position, scale, angle) for enrollment frames.

Uses face_alignment. Import this module only from enrollment or offline
analysis: the live renderer reads the saved numbers with numpy alone.
"""
import numpy as np

# Columns of the saved "pose" array, one row per retained frame; NaN = no face found.
POSE_COLUMNS = ("cx", "cy", "scale", "roll_deg", "yaw")


def pose_from_landmarks(points):
    """Reduce 68 (x, y) landmarks to [cx, cy, scale, roll_deg, yaw]."""
    points = np.asarray(points, dtype=float)
    span = np.ptp(points[:, 0]), np.ptp(points[:, 1])
    left, right = points[36:42].mean(axis=0), points[42:48].mean(axis=0)
    jaw = points[16, 0] - points[0, 0]
    return np.array([
        points[:, 0].mean(), points[:, 1].mean(), np.sqrt(span[0] * span[1]),
        np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0])),
        (points[30, 0] - (points[0, 0] + points[16, 0]) / 2) / jaw if abs(jaw) > 1e-6 else np.nan,
    ])


def extract(jpegs):
    """Pose rows for a list of JPEG byte strings (largest face wins)."""
    from io import BytesIO
    import face_alignment
    from PIL import Image
    kind = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    aligner = face_alignment.FaceAlignment(kind, device=device, flip_input=False)
    rows = []
    for data in jpegs:
        with Image.open(BytesIO(data)) as img:
            found = aligner.get_landmarks(np.asarray(img.convert("RGB")))
        if not found:
            rows.append(np.full(len(POSE_COLUMNS), np.nan))
            continue
        rows.append(pose_from_landmarks(max(found, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1]))))
    return np.array(rows, dtype=np.float32)
