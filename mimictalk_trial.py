"""Run a private, recording-trained MimicTalk trial in its dedicated Linux environment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import uuid


def run(root, *command):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    subprocess.run(command, cwd=root, env=env, check=True)


def trial(root, source, reference):
    root, source, reference = (p.resolve(strict=True) for p in (root, source, reference))
    if source.samefile(reference):
        raise ValueError("Use a separate evaluation take")
    for name in ["inference/train_mimictalk_on_a_video.py", "inference/mimictalk_infer.py",
                 "deep_3drecon/BFM/01_MorphableModel.mat",
                 "checkpoints/mimictalk_orig/os_secc2plane_torso/config.yaml",
                 "checkpoints/240112_icl_audio2secc_vox2_cmlr/config.yaml"]:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)

    ident = "avatar_" + uuid.uuid4().hex
    folder = Path("checkpoints_mimictalk") / ident
    (root / folder).mkdir(parents=True, mode=0o700)
    print("Trial directory:", root / folder, flush=True)
    raw = Path("data/raw/videos") / (ident + ".mp4")
    (root / raw.parent).mkdir(parents=True, exist_ok=True)
    def transcode(*args):
        run(root, "ffmpeg", "-nostdin", "-v", "error", "-n", *args)

    square = "crop='min(iw,ih)':'min(iw,ih)',scale=512:512,setsar=1,fps=25"
    transcode("-i", source, "-map", "0:v:0", "-map", "0:a:0", "-t", "90",
              "-vf", square, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", raw)
    voice = folder / "heldout.wav"
    transcode("-i", reference, "-map", "0:a:0", "-t", "30", "-ac", "1", "-ar", "16000", voice)
    run(root, sys.executable, "inference/train_mimictalk_on_a_video.py", "--video_id", ident,
        "--work_dir", folder, "--max_updates", "2000", "--batch_size", "1")
    if not list((root / folder).glob("model_ckpt_steps_*.ckpt")):
        raise RuntimeError("Training returned without a personalized checkpoint")
    result = folder / "generated.mp4"
    run(root, sys.executable, "inference/mimictalk_infer.py", "--torso_ckpt", folder,
        "--drv_aud", voice, "--drv_pose", raw, "--drv_style", raw,
        "--out_mode", "final", "--out_name", result)
    transcode("-i", reference, "-i", result, "-filter_complex",
              f"[0:v]{square}[r];[r][1:v]hstack=shortest=1[v]", "-map", "[v]",
              "-map", "1:a:0", "-t", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
              "-c:a", "aac", "-shortest", folder / "comparison.mp4")
    print("Review:", root / folder / "comparison.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("mimictalk_checkout", "training_video", "heldout_video"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    trial(args.mimictalk_checkout, args.training_video, args.heldout_video)
