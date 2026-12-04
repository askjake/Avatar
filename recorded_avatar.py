"""AvatarCam recording-driven prototype. Run with --help for entry points."""
import argparse
import json
from collections import deque
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageOps

FPS, RATE, HOP = 20, 16000, 800
BANDS = [1, 5, 10, 17, 26, 38, 55, 78, 110, 155, 220, 300, 401]
WINDOW = np.hanning(HOP)


def ffmpeg(*args):
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                           "-nostdin", *map(str, args)], check=True, stdout=subprocess.PIPE).stdout


def audio_blocks(path, seconds):
    """Mono 16 kHz blocks of HOP samples. seconds: how much to read; 0 or None = the whole file."""
    limit = ["-t", seconds] if seconds else []
    pcm = ffmpeg("-i", path, *limit, "-map", "0:a:0", "-af",
                 "aresample=16000:async=1:first_pts=0", "-ac", 1,
                 "-f", "f32le", "-")
    samples = np.frombuffer(pcm, dtype="<f4")
    return samples[:len(samples) // HOP * HOP].reshape(-1, HOP)


def signature(samples):
    power = abs(np.fft.rfft(samples * WINDOW)) ** 2
    bands = np.array([np.log1p(power[a:b].mean() * 100)
                      for a, b in zip(BANDS, BANDS[1:])])
    loudness = np.log1p(np.sqrt(np.mean(samples ** 2)) * 100)
    return np.append(bands - bands.mean(), loudness * 2)


MAX_SECONDS = 90  # default enrollment length; fit(..., max_seconds=0) uses the whole recording


def fit(source, dest, allowlist=None, pose=False, max_seconds=MAX_SECONDS):
    """Learn a profile from synchronized audio/video.

    allowlist, if given, is an iterable of original paired-frame indices
    (0-based, into the same per-frame sequence the profile is built from) to
    keep. Frames not listed are dropped from both the audio features and the
    video images before anything is saved, so a caller can exclude frames
    where the subject's face/mouth is not usable (off-camera "workbench"
    shots, clipped framing, severe blur, ...) without changing the on-disk
    profile format. Omit it (default None) to keep the original, unfiltered
    behaviour. Existing profiles saved without this option load unchanged.

    pose=True also stores each kept frame's face position/scale/angle (needs
    face_alignment, enrollment only) so playback can prefer smooth head motion.
    The original frame indices are always stored with an allowlist, so playback
    knows which retained frames were truly adjacent in the recording.

    max_seconds limits how much of the recording is used (default 90, as before); 0 uses all of it.
    A profile holds every kept frame as JPEG, about 0.6 MB per second of 640-wide video.
    """
    if dest.exists():
        raise ValueError("Choose a new profile filename")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        blocks = audio_blocks(source, max_seconds)
        ffmpeg("-i", source, *(["-t", max_seconds] if max_seconds else []), "-map", "0:v:0", "-an", "-vf",
               "fps=20:start_time=0,scale=640:480:force_original_aspect_ratio=decrease,setsar=1",
               "-q:v", 4, folder / "%05d.jpg")
        files = sorted(folder.glob("*.jpg"))
        count = min(len(blocks), len(files))
        if count < FPS * 3 or abs(len(blocks) - len(files)) > FPS:
            raise ValueError("Need synchronized audio and video, at least three seconds")
        blocks, files = blocks[:count], files[:count]
        source_index = np.arange(count)
        if allowlist is not None:
            keep = sorted({i for i in allowlist if 0 <= i < count})
            if len(keep) < FPS * 3:
                raise ValueError("Allowlist leaves fewer than three seconds of paired frames")
            blocks = blocks[keep]
            files = [files[i] for i in keep]
            source_index = np.array(keep)
            count = len(keep)
        features = np.stack([signature(b) for b in blocks])
        if features[:, -1].max() < 0.5:
            raise ValueError("Recording has no usable speech signal")
        images = [p.read_bytes() for p in files]
        offsets = np.cumsum([0] + list(map(len, images)))
        archive = folder / "profile.npz"
        extra = {"source_index": source_index}
        if pose:
            from pose_features import extract
            extra["pose"] = extract(images)
        np.savez(archive, version=1, features=features, offsets=offsets,
                 jpeg=np.frombuffer(b"".join(images), dtype=np.uint8), **extra)
        # Exclusive creation avoids replacing a profile during concurrent enrollment.
        import shutil
        with archive.open("rb") as src, dest.open("xb") as out:
            try:
                shutil.copyfileobj(src, out)
            except BaseException:
                out.close()
                dest.unlink()
                raise
    print(f"Learned {count} paired speech/video frames ({count/FPS:.1f}s)")
    if pose:
        p = extra["pose"]
        frontal = int(np.count_nonzero(np.isfinite(p).all(axis=1) & (p[:, 2] > 0)
                                       & (np.abs(p[:, 3]) <= FRONTAL_MAX_ROLL) & (np.abs(p[:, 4]) <= FRONTAL_MAX_YAW)))
        print(f"Face found in {int(np.isfinite(p).all(axis=1).sum())}/{count} frames; "
              f"{frontal} ({100 * frontal / max(count, 1):.0f}%) are front-facing enough for the tray app")


FRONTAL_MAX_YAW = 0.20  # normalized nose offset, not an angle in degrees
FRONTAL_MAX_ROLL = 15.0
FRONTAL_MIN_FRAMES = 8
# Silence gate: a block this quiet (signature loudness; about -54 dBFS) for SILENCE_HOLD blocks
# in a row holds one resting frame instead of stepping through recorded speech.
SILENCE_LEVEL = 0.3
SILENCE_HOLD = 3
IDLE_MIN_FRAMES = 40  # shortest quiet recording worth looping as the idle face (2 s)
IDLE_WINDOW = 80      # idle clip length in recording frames (4 s); 0 = use the whole longest quiet stretch
IDLE_SLOW = 1.5       # display ticks per idle recording frame; above 1 slows blinks and head drift

POSE_WEIGHT = 0.1  # speech-cost units per pose-jump unit; modest, so a clear speech match still wins
POSE_SCALES = np.array([0.25, 0.25, 0.15, 10.0, 0.25])  # a "just noticeable" step per pose column


def pose_penalty(poses, current):
    """Squared, capped pose distance from frame `current` to every frame.

    No known pose for `current` means no penalty; an unknown candidate counts as one step."""
    a, b = poses[current], poses
    if np.isnan(a).any():
        return np.zeros(len(b))
    steps = np.stack([(b[:, 0] - a[0]) / a[2], (b[:, 1] - a[1]) / a[2],
                      np.log(b[:, 2] / a[2]), b[:, 3] - a[3], b[:, 4] - a[4]], axis=1) / POSE_SCALES
    return np.minimum(np.nan_to_num(np.sum(steps ** 2, axis=1), nan=1.0), 9.0)


class Portrait:
    def __init__(self, path, pose_weight=POSE_WEIGHT, *, frontal=False, continuous=False, gate_silence=False,
                 idle_window=IDLE_WINDOW, idle_slow=IDLE_SLOW):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("Unknown profile format")
            self.features = data["features"]
            self.offsets = data["offsets"]
            self.jpeg = data["jpeg"]
            # Optional fields: profiles saved before pose continuity omit them.
            names = data.files
            source = data["source_index"] if "source_index" in names else None
            self.poses = data["pose"].astype(float) if "pose" in names else None
        self.eligible = np.ones(len(self.features), dtype=bool)
        if frontal:
            if self.poses is None:
                raise ValueError("Front-facing mode requires a profile fitted with --pose")
            self.eligible = (np.isfinite(self.poses).all(axis=1)
                             & (self.poses[:, 2] > 0)
                             & (np.abs(self.poses[:, 3]) <= FRONTAL_MAX_ROLL)
                             & (np.abs(self.poses[:, 4]) <= FRONTAL_MAX_YAW))
            count = np.count_nonzero(self.eligible)
            if count < FRONTAL_MIN_FRAMES:
                raise ValueError(f"Only {count} near-frontal frames in this profile. "
                                 "Enroll with a longer camera-facing recording.")
            print(f"Front-facing mode: {count}/{len(self.features)} frames available", flush=True)
        self.pose_weight = pose_weight
        # Frame i-1 is a true predecessor only if no recording frames were dropped between.
        self.joined = np.ones(len(self.features), bool) if source is None else np.append(False, np.diff(source) == 1)
        self.previous = np.where(self.joined[:, None], np.vstack((self.features[:1], self.features[:-1])), self.features)
        self.continuous = continuous
        self.remaining = 0
        # Number of eligible, consecutive recording frames available from each start.
        self.run_length = self.eligible.astype(int)
        if continuous:
            for i in range(len(self.features) - 2, -1, -1):
                if self.eligible[i] and self.joined[i + 1]:
                    self.run_length[i] += self.run_length[i + 1]
            self.segment = min(8, int(self.run_length.max()))
            self.quiet = float(np.percentile(self.features[self.eligible, -1], 15))
        self.last_sound = None
        self.index = int(np.argmin(np.where(self.eligible, self.features[:, -1], np.inf)))
        self.size = None
        self.cached = None
        self.gate = gate_silence
        self.idle_window = int(idle_window)
        self.idle_slow = max(float(idle_slow), 1.0)
        self.silent = 0
        self.rest = None
        self.idle = None
        self.idle_pos = 0
        if gate_silence:
            self.rest = self._rest_frame()
            self.idle = self._idle_clip()
            self.index = int(self.idle[0])
            if len(self.idle) > 1:
                print(f"Silence gate: idle clip of recording frames {int(self.idle.min())}-{int(self.idle.max())} "
                      f"({len(self.idle) / FPS:.1f}s, played forward then back)", flush=True)
            else:
                print(f"Silence gate: resting frame {self.rest}", flush=True)

    def _rest_frame(self):
        """A frame inside a sustained pause, nearest the typical head pose."""
        loud = self.features[:, -1]
        pad = np.pad(loud, 2, mode="edge")
        around = np.max([pad[k:k + len(loud)] for k in range(5)], axis=0)
        pool = np.flatnonzero(self.eligible & (around <= SILENCE_LEVEL))
        if not len(pool):
            return int(np.argmin(np.where(self.eligible, loud, np.inf)))
        if self.poses is None:
            return int(pool[np.argmin(loud[pool])])
        typical = np.nanmedian(self.poses[self.eligible], axis=0)
        gap = (self.poses[pool] - typical) / POSE_SCALES
        return int(pool[np.argmin(np.nansum(gap ** 2, axis=1))])

    def _calm(self, first, end):
        """How busy the head is over recording frames [first, end): spread plus frame-to-frame motion."""
        p = self.poses[first:end]
        steps = np.stack([(p[:, 0] - p[:, 0].mean()) / p[:, 2].mean(), (p[:, 1] - p[:, 1].mean()) / p[:, 2].mean(),
                          np.log(p[:, 2] / p[:, 2].mean()), p[:, 3] - p[:, 3].mean(),
                          p[:, 4] - p[:, 4].mean()], axis=1) / POSE_SCALES
        busy = np.sqrt((steps ** 2).sum(axis=1)).mean() + np.abs(np.diff(steps, axis=0)).sum(axis=1).mean()
        return float(busy) if np.isfinite(busy) else np.inf

    def _idle_clip(self):
        """The calmest short stretch of real, consecutive quiet recording, played forward then back.

        Keeps the blinks and small head and gaze drift of a real pause, without the busiest parts.
        Without pose data, or with idle_window=0, the longest quiet stretch is used whole. Too short
        a pause falls back to one resting frame."""
        quiet = self.eligible & (self.features[:, -1] <= SILENCE_LEVEL)
        runs, start = [], None
        for i in range(len(quiet) + 1):
            alive = i < len(quiet) and quiet[i] and (start is None or self.joined[i])
            if alive and start is None:
                start = i
            elif not alive and start is not None:
                runs.append((start, i))
                start = i if i < len(quiet) and quiet[i] else None
        runs = [r for r in runs if r[1] - r[0] >= IDLE_MIN_FRAMES]
        if not runs:
            return np.array([self.rest])
        window = self.idle_window
        windows = [(a, a + window) for first, end in runs for a in range(first, end - window + 1, 5)] if window else []
        if windows and self.poses is not None:
            first, end = min(windows, key=lambda w: self._calm(*w))
        else:
            first, end = max(runs, key=lambda r: r[1] - r[0])
        run = np.arange(first, end)
        return np.concatenate([run, run[-2:0:-1]])

    def _start_idle(self):
        """Enter the idle clip at the frame whose head pose is nearest the current one."""
        self.idle_pos = 0
        if len(self.idle) > 1 and self.poses is not None:
            self.idle_pos = int(np.argmin(pose_penalty(self.poses, self.index)[self.idle]))

    def select(self, samples):
        sound = signature(samples)
        if self.gate:
            self.silent = self.silent + 1 if sound[-1] <= SILENCE_LEVEL else 0
            if self.silent >= SILENCE_HOLD:
                if self.silent == SILENCE_HOLD:
                    self._start_idle()
                self.index = int(self.idle[int(self.idle_pos) % len(self.idle)])
                self.idle_pos += 1.0 / self.idle_slow
                self.remaining, self.last_sound = 0, sound
                return
        if self.continuous and self.remaining:
            # End a borrowed gesture early at a clear speech/pause transition.
            if (sound[-1] <= self.quiet) == (self.last_sound[-1] <= self.quiet):
                self.index += 1
                self.remaining -= 1
                self.last_sound = sound
                return
            self.remaining = 0
        cost = np.mean((self.features - sound) ** 2, axis=1)
        if self.last_sound is not None:
            cost += 0.35 * np.mean((self.previous - self.last_sound) ** 2, axis=1)
        if self.poses is not None and self.pose_weight:
            cost += self.pose_weight * pose_penalty(self.poses, self.index)
        cost[~self.eligible] = np.inf
        following = (self.index + 1) % len(cost)
        if self.continuous:
            cost[self.run_length < self.segment] = np.inf
        best = int(np.argmin(cost))
        # Prefer continuous recorded motion when its acoustic match is comparable.
        # A retained frame after a dropped gap is not a continuation of the recording.
        if self.joined[following] and cost[following] <= cost[best] * 1.25 + 0.25:
            self.index = following
        else:
            self.index = best
        if self.continuous:
            self.remaining = self.segment - 1
        self.last_sound = sound

    def frame(self, size):
        key = self.index, size
        if self.size != key:
            a, b = self.offsets[self.index:self.index + 2]
            with Image.open(BytesIO(self.jpeg[a:b].tobytes())) as img:
                self.cached = np.asarray(ImageOps.pad(img.convert("RGB"), size, color="black"))
            self.size = key
        return self.cached


def preview(profile, reference, output, pose_weight=POSE_WEIGHT, trace=None, *, frontal=False, continuous=False,
            gate_silence=False, idle_window=IDLE_WINDOW, idle_slow=IDLE_SLOW):
    if output.exists():
        raise ValueError("Choose a new output filename")
    model = Portrait(profile, pose_weight, frontal=frontal, continuous=continuous, gate_silence=gate_silence,
                     idle_window=idle_window, idle_slow=idle_slow)
    blocks = audio_blocks(reference, 90)
    if not len(blocks):
        raise ValueError("Empty evaluation audio")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "avatar.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "640x480", "-r", str(FPS), "-i", "-", "-i", str(reference),
               "-map", "0:v", "-map", "1:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", str(path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        chosen = []
        try:
            with proc.stdin as pipe:
                for block in blocks:
                    model.select(block)
                    chosen.append(model.index)
                    pipe.write(model.frame((640, 480)).tobytes())
        finally:
            status = proc.wait()
        if status:
            raise RuntimeError("Preview encoder failed")
        if trace:
            trace.write_text(json.dumps(chosen))
        # ffmpeg -n preserves an existing comparison on a repeated run.
        ffmpeg("-n", "-i", reference, "-i", path, "-filter_complex",
               "[0:v]fps=20,scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1[r];[r][1:v]hstack=shortest=1[v]",
               "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-shortest", output)


def live(profile, mic, *, frontal=False, continuous=False, gate_silence=False,
         idle_window=IDLE_WINDOW, idle_slow=IDLE_SLOW):
    import sounddevice as sd
    import pyvirtualcam
    from avatar_renderer import W, H
    from config import load_config

    model = Portrait(profile, frontal=frontal, continuous=continuous, gate_silence=gate_silence,
                     idle_window=idle_window, idle_slow=idle_slow)
    device = mic if mic is not None else load_config()["mic_device"]
    rate = int(sd.query_devices(device, "input")["default_samplerate"])
    latest = deque(maxlen=1)
    def receive(indata, frames, timing, status):
        latest.append(indata[:, 0].copy())

    with sd.InputStream(device=device, samplerate=rate, channels=1, dtype="float32",
                        blocksize=round(rate / FPS), callback=receive), \
         pyvirtualcam.Camera(width=W, height=H, fps=FPS, fmt=pyvirtualcam.PixelFormat.RGB) as camera:
        print(f"Sending to {camera.device}. Press Ctrl+C to stop.", flush=True)
        while True:
            try:
                block = latest.pop()
            except IndexError:
                block = None
            if block is not None:
                model.select(np.interp(np.arange(HOP) * rate / RATE, np.arange(len(block)), block))
            camera.send(model.frame((W, H)))
            camera.sleep_until_next_frame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, args in [("fit", ["source", "profile"]), ("compare", ["profile", "reference", "output"]),
                       ("live", ["profile"])]:
        cmd = sub.add_parser(name)
        for arg in args:
            cmd.add_argument(arg, type=Path)
        if name in ("live", "compare"):
            cmd.add_argument("--continuous", action="store_true",
                             help="play short consecutive source segments at normal speed")
            cmd.add_argument("--idle-window", type=int, default=IDLE_WINDOW,
                             help="idle clip length in recording frames (0 = longest quiet stretch)")
            cmd.add_argument("--idle-slow", type=float, default=IDLE_SLOW,
                             help="display ticks per idle frame (1 = real speed, higher = calmer)")
            cmd.add_argument("--gate-silence", action="store_true",
                             help="hold one resting frame during silence instead of stepping through speech")
            cmd.add_argument("--frontal", action="store_true",
                             help="use only near-frontal frames from a pose-enabled profile")
        if name == "live":
            cmd.add_argument("--mic", type=int, help="sounddevice input index (default: AvatarCam setting)")
        if name == "compare":
            cmd.add_argument("--pose-weight", type=float, default=POSE_WEIGHT,
                             help="head-motion continuity strength (0 disables; needs a profile fitted with --pose)")
            cmd.add_argument("--trace", type=Path, default=None, help="write chosen profile frame indices as JSON")
        if name == "fit":
            cmd.add_argument("--max-seconds", type=float, default=MAX_SECONDS,
                             help="use at most this much of the recording (default 90; 0 = all of it)")
            cmd.add_argument("--pose", action="store_true",
                             help="store face pose per frame for smoother head motion (needs face_alignment)")
            cmd.add_argument("--allowlist", type=Path, default=None,
                              help="optional JSON file with a list of original paired-frame "
                                   "indices to keep (e.g. from a face/mouth usability review)")
    args = parser.parse_args()
    if args.action == "fit":
        allowlist = json.loads(args.allowlist.read_text()) if args.allowlist else None
        fit(args.source, args.profile, allowlist=allowlist, pose=args.pose, max_seconds=args.max_seconds)
    elif args.action == "compare":
        preview(args.profile, args.reference, args.output, args.pose_weight, args.trace, frontal=args.frontal, continuous=args.continuous,
                gate_silence=args.gate_silence,
                idle_window=args.idle_window, idle_slow=args.idle_slow)
    else:
        live(args.profile, args.mic, frontal=args.frontal, continuous=args.continuous,
             gate_silence=args.gate_silence,
                idle_window=args.idle_window, idle_slow=args.idle_slow)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
