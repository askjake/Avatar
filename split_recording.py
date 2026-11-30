"""Export disjoint enrollment and evaluation excerpts from one local talking video."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def split(source, parent):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(source)]))
    lengths = []
    for kind in ("audio", "video"):
        track = next((s for s in info["streams"] if s["codec_type"] == kind), None)
        if track is None or track.get("duration", "N/A") == "N/A":
            raise ValueError("Need an MP4 with timed audio and video streams")
        lengths.append(float(track["duration"]))
    # Leave a guard interval so adjacent mouth movements do not span the split.
    duration = min(lengths)
    gap = 1.0
    evaluation = min(10.0, (duration - gap) / 3)
    training = min(90.0, duration - gap - evaluation)
    if training < 3 or evaluation < 2:
        raise ValueError("Too little synchronized footage for two excerpts")
    folder = Path(tempfile.mkdtemp(prefix="avatar-split-", dir=parent))
    for name, start, length in [("training", 0, training),
                                ("heldout", training + gap, evaluation)]:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(source),
                        "-ss", str(start), "-t", str(length), "-map", "0:v:0",
                        "-map", "0:a:0", "-vf", "fps=25", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000",
                        str(folder / (name + ".mp4"))], check=True)
        print(f"{name}: source {start:.2f}–{start + length:.2f} seconds")
    print(folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("private_output_parent", type=Path)
    args = parser.parse_args()
    split(args.recording, args.private_output_parent)
