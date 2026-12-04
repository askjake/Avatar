"""Offline face pose (position, scale, angle) for enrollment frames.

Uses face_alignment. Import this module only from enrollment or offline
analysis: the live renderer reads the saved numbers with numpy alone.

Frames are split into contiguous chunks and processed on every visible CUDA GPU at once (one worker
process per GPU), then put back in order. Set AVATARCAM_GPUS (e.g. "0" or "0,1") to choose GPUs, or
"cpu" to force the CPU.
"""
import inspect
import os
import time

import numpy as np

# Columns of the saved "pose" array, one row per retained frame; NaN = no face found.
POSE_COLUMNS = ("cx", "cy", "scale", "roll_deg", "yaw")
MIN_FRAMES_PER_GPU = 200  # below this, a second GPU costs more in start-up than it saves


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


def split(count, parts):
    """Contiguous [start, end) ranges covering range(count), as even as possible."""
    parts = max(1, min(parts, count)) if count else 1
    edges = np.linspace(0, count, parts + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges, edges[1:])]


def devices(env=None):
    """Devices to use: every CUDA GPU (or the AVATARCAM_GPUS list), else ["cpu"]."""
    choice = (os.environ.get("AVATARCAM_GPUS", "") if env is None else env).strip().lower()
    if choice == "cpu":
        return ["cpu"]
    try:
        import torch
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        count = 0
    if not count:
        return ["cpu"]
    if choice:
        wanted = [int(x) for x in choice.replace(" ", "").split(",") if x.isdigit()]
        picked = [i for i in wanted if 0 <= i < count]
        return ["cuda:%d" % i for i in picked] or ["cuda:0"]
    return ["cuda:%d" % i for i in range(count)]


def _aligner(device):
    import face_alignment
    kind = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
    kwargs = dict(device=device, flip_input=False)
    # face_alignment 1.5 compiles the model with torch.compile and tries to cache the result with
    # torch.compiler.save_cache_artifacts, which PyTorch < 2.6 does not have. That prints
    # "Failed to save compile cache" and recompiles on every run. Eager mode is accurate and fast
    # enough for enrollment, so turn compilation off when the installed version offers the switch.
    if "compile" in inspect.signature(face_alignment.FaceAlignment.__init__).parameters:
        kwargs["compile"] = False
    return face_alignment.FaceAlignment(kind, **kwargs)


def _extract_chunk(job):
    """Worker: pose rows for one chunk of JPEGs on one device. job = (device, jpegs, label)."""
    from io import BytesIO
    from PIL import Image
    device, jpegs, label = job
    start = time.time()
    aligner = _aligner(device)
    rows = []
    for data in jpegs:
        with Image.open(BytesIO(data)) as img:
            found = aligner.get_landmarks(np.asarray(img.convert("RGB")))
        if not found:
            rows.append(np.full(len(POSE_COLUMNS), np.nan))
            continue
        rows.append(pose_from_landmarks(max(found, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1]))))
    took = time.time() - start
    print(f"  {label} on {device}: {len(jpegs)} frames in {took:.0f}s ({len(jpegs) / max(took, 1e-9):.1f} frames/s)",
          flush=True)
    return np.array(rows, dtype=np.float32).reshape(-1, len(POSE_COLUMNS))


def extract(jpegs, use=None):
    """Pose rows for a list of JPEG byte strings (largest face wins), in the original order."""
    jpegs = list(jpegs)
    if not jpegs:
        return np.zeros((0, len(POSE_COLUMNS)), dtype=np.float32)
    use = list(use) if use is not None else devices()
    gpus = [d for d in use if d.startswith("cuda")]
    workers = max(1, min(len(gpus), len(jpegs) // MIN_FRAMES_PER_GPU)) if gpus else 1
    use = gpus[:workers] if gpus else use[:1]
    chunks = split(len(jpegs), len(use))
    print(f"Face pose: {len(jpegs)} frames on {', '.join(use)}", flush=True)
    jobs = [(dev, jpegs[a:b], f"frames {a}-{b - 1}") for dev, (a, b) in zip(use, chunks)]
    if len(jobs) == 1:
        return _extract_chunk(jobs[0])
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    # spawn: each worker starts its own CUDA context cleanly on its own GPU.
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context("spawn")) as pool:
        parts = list(pool.map(_extract_chunk, jobs))
    return np.concatenate(parts, axis=0)
