"""recorded_expression.py - voice-driven smile / frown for the recorded avatar.

The recorded avatar replays real video frames, so unlike the photo avatar it has no hand-placed or
auto-mapped landmarks. What every enrolled frame does carry is its face pose (centre, scale, roll; see
pose_features.py). The face layout relative to that pose is very stable (measured on the HP-camera
profile: eyes and mouth stay within ~1-3% of the face scale from frame to frame), so the eyes and mouth
can be placed from the pose alone and the same smile / frown displacement fields used by the photo avatar
(photo_avatar.ExpressionWarp) can be applied on top of whichever recorded frame is playing.

Only a small box around the face is computed and resampled, so the cost stays at a few milliseconds.
"""
import math
from collections import OrderedDict

import numpy as np

from photo_avatar import ExpressionWarp

# Face layout in units of the pose "scale", measured from the centre in a frame with no roll.
# (x to the right, y down.) Measured with MediaPipe FaceMesh on 55 frontal frames of this profile;
# re-measure with measure_recorded_layout.py if you enroll with a different camera or framing.
LAYOUT = dict(left_eye=(-0.218, -0.273), right_eye=(0.210, -0.276), mouth=(0.005, 0.209), mouth_hw=0.155)
# Box around the pose centre that the warp may touch, as (left, top, right, bottom) in face scales.
BOX = (-0.55, -0.60, 0.55, 0.55)
MIN_EXPRESSION = 0.015     # below this the frame is returned untouched (same as the photo avatar)
DEFAULT_STRENGTH = 1.5      # how much stronger than the photo avatar the smile / frown is drawn
STRENGTH_RANGE = (0.5, 2.0)  # clamped; measured on the real recording, above ~2 the corners stop moving further
CACHE_SIZE = 48            # warps kept per recording frame (the idle clip replays the same frames)


class RecordedExpression:
    """Applies a signed expression (-1 frown .. +1 smile) to recorded frames."""

    def __init__(self, poses, source_size, out_size, strength=DEFAULT_STRENGTH):
        """poses: (N, 5) array [cx, cy, scale, roll_deg, yaw] in source-image pixels, or None.
        source_size: (width, height) of the recorded images. out_size: (width, height) of the frames."""
        self.poses = None if poses is None else np.asarray(poses, dtype=float)
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            strength = DEFAULT_STRENGTH
        self.strength = min(STRENGTH_RANGE[1], max(STRENGTH_RANGE[0], strength if math.isfinite(strength) else DEFAULT_STRENGTH))
        w, h = source_size
        self.out = tuple(out_size)
        # Portrait.frame() fits the recording inside the output with ImageOps.pad (centred, aspect kept).
        self.k = min(self.out[0] / w, self.out[1] / h)
        self.ox = (self.out[0] - w * self.k) / 2
        self.oy = (self.out[1] - h * self.k) / 2
        self.fallback = None
        if self.poses is not None:
            good = np.isfinite(self.poses).all(axis=1) & (self.poses[:, 2] > 0)
            if good.any():
                self.fallback = np.median(self.poses[good], axis=0)
        self._cache = OrderedDict()

    @property
    def usable(self):
        return self.poses is not None and self.fallback is not None

    def landmarks(self, index):
        """Eyes, mouth centre and half mouth width of recording frame `index`, in output pixels (or None)."""
        if not self.usable or not 0 <= index < len(self.poses):
            return None
        row = self.poses[index]
        if not (np.isfinite(row).all() and row[2] > 0):
            row = self.fallback           # no face was found in this frame: assume the typical pose
        cx, cy, scale, roll = row[:4]
        cx, cy, s = cx * self.k + self.ox, cy * self.k + self.oy, scale * self.k
        cos, sin = math.cos(math.radians(roll)), math.sin(math.radians(roll))

        def place(v):
            return (cx + s * (cos * v[0] - sin * v[1]), cy + s * (sin * v[0] + cos * v[1]))

        return dict(left_eye=place(LAYOUT["left_eye"]), right_eye=place(LAYOUT["right_eye"]),
                    mouth=place(LAYOUT["mouth"]), mouth_hw=LAYOUT["mouth_hw"] * s, centre=(cx, cy), scale=s)

    def _warp(self, index):
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        entry = None
        lm = self.landmarks(index)
        if lm is not None:
            cx, cy = lm["centre"]; s = lm["scale"]
            x0, y0 = max(0, math.floor(cx + BOX[0] * s)), max(0, math.floor(cy + BOX[1] * s))
            x1, y1 = min(self.out[0], math.ceil(cx + BOX[2] * s)), min(self.out[1], math.ceil(cy + BOX[3] * s))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                shift = lambda p: (p[0] - x0, p[1] - y0)
                try:
                    entry = (ExpressionWarp((x1 - x0, y1 - y0), (shift(lm["left_eye"]), shift(lm["right_eye"])),
                                            shift(lm["mouth"]), max(4, lm["mouth_hw"])), x0, y0)
                except ValueError:        # the face is entirely outside the box: nothing to warp
                    entry = None
        self._cache[index] = entry
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return entry

    def apply(self, frame, index, expression):
        """Frame with the expression applied. Never modifies `frame` (the player caches it)."""
        expression = max(-1.0, min(1.0, float(expression)))
        if abs(expression) <= MIN_EXPRESSION:
            return frame
        entry = self._warp(int(index))
        if entry is None:
            return frame
        warp, x0, y0 = entry
        bx0, by0, bx1, by1 = (int(v) for v in warp.box)
        pixels = frame[y0 + by0:y0 + by1, x0 + bx0:x0 + bx1]
        field = warp.fields[int(expression > 0)]
        if pixels.shape[:2] != field.shape:
            return frame
        # Same resampling as photo_avatar.ExpressionWarp.apply, on the already articulated frame.
        rows = np.clip(warp.rows + abs(expression) * self.strength * field, 0, pixels.shape[0] - 1)
        low = rows.astype(np.intp)
        frac = (rows - low).astype(np.float32)[..., None]
        high = np.minimum(low + 1, pixels.shape[0] - 1)
        blend = pixels[low, warp.cols] * (1 - frac) + pixels[high, warp.cols] * frac
        out = frame.copy()
        out[y0 + by0:y0 + by1, x0 + bx0:x0 + bx1] = blend.astype(np.uint8)
        return out
