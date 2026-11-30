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
    pcm = ffmpeg("-i", path, "-t", seconds, "-map", "0:a:0", "-af",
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


def fit(source, dest, allowlist=None):
    """Learn a profile from synchronized audio/video.

    allowlist, if given, is an iterable of original paired-frame indices
    (0-based, into the same per-frame sequence the profile is built from) to
    keep. Frames not listed are dropped from both the audio features and the
    video images before anything is saved, so a caller can exclude frames
    where the subject's face/mouth is not usable (off-camera "workbench"
    shots, clipped framing, severe blur, ...) without changing the on-disk
    profile format. Omit it (default None) to keep the original, unfiltered
    behaviour. Existing profiles saved without this option load unchanged.
    """
    if dest.exists():
        raise ValueError("Choose a new profile filename")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        blocks = audio_blocks(source, 90)
        ffmpeg("-i", source, "-t", 90, "-map", "0:v:0", "-an", "-vf",
               "fps=20:start_time=0,scale=640:480:force_original_aspect_ratio=decrease,setsar=1",
               "-q:v", 4, folder / "%05d.jpg")
        files = sorted(folder.glob("*.jpg"))
        count = min(len(blocks), len(files))
        if count < FPS * 3 or abs(len(blocks) - len(files)) > FPS:
            raise ValueError("Need synchronized audio and video, at least three seconds")
        blocks, files = blocks[:count], files[:count]
        if allowlist is not None:
            keep = sorted({i for i in allowlist if 0 <= i < count})
            if len(keep) < FPS * 3:
                raise ValueError("Allowlist leaves fewer than three seconds of paired frames")
            blocks = blocks[keep]
            files = [files[i] for i in keep]
            count = len(keep)
        features = np.stack([signature(b) for b in blocks])
        if features[:, -1].max() < 0.5:
            raise ValueError("Recording has no usable speech signal")
        images = [p.read_bytes() for p in files]
        offsets = np.cumsum([0] + list(map(len, images)))
        archive = folder / "profile.npz"
        np.savez(archive, version=1, features=features, offsets=offsets,
                 jpeg=np.frombuffer(b"".join(images), dtype=np.uint8))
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


class Portrait:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("Unknown profile format")
            self.features = data["features"]
            self.offsets = data["offsets"]
            self.jpeg = data["jpeg"]
        self.previous = np.vstack((self.features[:1], self.features[:-1]))
        self.last_sound = None
        self.index = int(np.argmin(self.features[:, -1]))
        self.size = None
        self.cached = None

    def select(self, samples):
        sound = signature(samples)
        cost = np.mean((self.features - sound) ** 2, axis=1)
        if self.last_sound is not None:
            cost += 0.35 * np.mean((self.previous - self.last_sound) ** 2, axis=1)
        following = (self.index + 1) % len(cost)
        best = int(np.argmin(cost))
        # Prefer continuous recorded motion when its acoustic match is comparable.
        self.index = following if cost[following] <= cost[best] * 1.25 + 0.25 else best
        self.last_sound = sound

    def frame(self, size):
        key = self.index, size
        if self.size != key:
            a, b = self.offsets[self.index:self.index + 2]
            with Image.open(BytesIO(self.jpeg[a:b].tobytes())) as img:
                self.cached = np.asarray(ImageOps.pad(img.convert("RGB"), size, color="black"))
            self.size = key
        return self.cached


def preview(profile, reference, output):
    if output.exists():
        raise ValueError("Choose a new output filename")
    model = Portrait(profile)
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
        try:
            with proc.stdin as pipe:
                for block in blocks:
                    model.select(block)
                    pipe.write(model.frame((640, 480)).tobytes())
        finally:
            status = proc.wait()
        if status:
            raise RuntimeError("Preview encoder failed")
        # ffmpeg -n preserves an existing comparison on a repeated run.
        ffmpeg("-n", "-i", reference, "-i", path, "-filter_complex",
               "[0:v]fps=20,scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1[r];[r][1:v]hstack=shortest=1[v]",
               "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-shortest", output)


def live(profile, mic):
    import sounddevice as sd
    import pyvirtualcam
    from avatar_renderer import W, H
    from config import load_config

    model = Portrait(profile)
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
        if name == "live":
            cmd.add_argument("--mic", type=int, help="sounddevice input index (default: AvatarCam setting)")
        if name == "fit":
            cmd.add_argument("--allowlist", type=Path, default=None,
                              help="optional JSON file with a list of original paired-frame "
                                   "indices to keep (e.g. from a face/mouth usability review)")
    args = parser.parse_args()
    if args.action == "fit":
        allowlist = json.loads(args.allowlist.read_text()) if args.allowlist else None
        fit(args.source, args.profile, allowlist=allowlist)
    elif args.action == "compare":
        preview(args.profile, args.reference, args.output)
    else:
        live(args.profile, args.mic)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
