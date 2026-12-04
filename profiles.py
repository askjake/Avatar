"""profiles.py - find recorded-avatar profiles (.npz) on disk for the tray menu.

A profile is the file `recorded_avatar.py fit ... --pose` writes. Only profiles with stored face pose are
listed, because the tray plays the recorded avatar in front-facing mode, which needs it. Nothing is read
beyond each file's table of contents, so scanning is quick even for large profiles.
"""
import os
from pathlib import Path

import numpy as np


def default_dir():
    return os.path.join(os.path.expanduser("~"), "AvatarCam_private")


def has_pose(path):
    """True for a readable version-1 profile that carries face pose."""
    try:
        with np.load(path, allow_pickle=False) as data:
            return {"version", "pose", "jpeg", "offsets", "features"} <= set(data.files)
    except Exception:
        return False


def same_file(a, b):
    if not a or not b:
        return False
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def find_profiles(folder, current=None):
    """[(label, path)] sorted by label. `current` is included if it is a usable profile anywhere on disk.

    Labels are file names without .npz; when two profiles share a name, the folder is added in front."""
    found = []
    root = Path(folder) if folder else None
    if root is not None and root.is_dir():
        found = [p for p in root.rglob("*.npz") if p.is_file() and has_pose(p)]
    if current and Path(current).is_file() and not any(same_file(p, current) for p in found) and has_pose(current):
        found.append(Path(current))
    stems = [p.stem for p in found]
    entries = [(p.stem if stems.count(p.stem) == 1 else "%s/%s" % (p.parent.name, p.stem), str(p)) for p in found]
    return sorted(entries, key=lambda e: e[0].lower())
