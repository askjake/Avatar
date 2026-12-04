# Recording-trained AvatarCam

Make two private recordings with the same headset, camera position and lighting. For enrollment, record 30–60 seconds of varied speech, a few pauses and natural blinks. Face the camera and keep your head centered and fairly still. For evaluation, make a different 10–20 second take. Say “Buy my blue bike,” “five vivid views,” and a normal stand-up update. Include two quiet seconds. Both files need camera video with synchronized microphone audio. Store recordings, profiles and checkpoints outside the AvatarCam repository. A profile contains recoverable images of you.

## Windows live prototype

Use the existing AvatarCam venv with NumPy, Pillow, sounddevice and pyvirtualcam, FFmpeg on PATH, and the existing OBS Virtual Camera driver. Run from the feature checkout. Example PowerShell commands using a private folder that already exists:

```powershell
$py = 'C:\Users\jacob.montgomery\Documents\Avatar\.venv\Scripts\python.exe'
$p = "$env:USERPROFILE\Videos\AvatarTrial"
& $py recorded_avatar.py fit "$p\training.mp4" "$p\jake.npz"
& $py recorded_avatar.py compare "$p\jake.npz" "$p\heldout.mp4" "$p\comparison.mp4"
& $py recorded_avatar.py live "$p\jake.npz"
```

For live mode, quit the existing AvatarCam tray instance first, select OBS Virtual Camera in Meet, and use the G733 as Meet's mic. The prototype reads the mic setting from the config next to its own checkout. On a separate worktree, select the headset explicitly with `live PROFILE --mic INDEX`. List devices with `& $py -m sounddevice`. Ctrl+C releases the camera, then launch the regular desktop shortcut.

The CPU renderer stores actual enrollment frames and learns their paired audio spectra. Every 50 ms it considers the current and previous sound and favors continuous footage among close matches. A different head angle or lighting across neighboring matches can cause visible jumps. The live loop discards stale mic blocks when rendering falls behind. It uses no neural weights. The two-column comparison shows the held-out reference on the left, generated motion on the right and a single speech track.

## Personalized neural prototype on the 3090

Set up a dedicated checkout and Conda environment following the [official MimicTalk installation and model instructions](https://github.com/yerfor/MimicTalk#environment-installation), including its base checkpoints, third-party models and Linux FFmpeg. Use a private checkout dedicated to the experiment because upstream writes personal data to data/raw, data/processed and checkpoints_mimictalk. Confirm model terms for the intended use. Activate the environment and run:

```bash
python /path/to/Avatar/mimictalk_trial.py /path/to/MimicTalk /private/training.mp4 /private/heldout.mp4
```

The runner center-crops training footage to 512 square and fits the personal checkpoint for 2,000 updates. It drives inference with up to 30 seconds of held-out audio. The reference video's face is used only when composing the final comparison. The printed trial folder contains the checkpoint, generated clip and comparison.mp4; each run creates a new identity. This is file-based inference. The Windows live command uses its own recording-based model.

## Evaluate

Compare the same held-out take for both engines. Watch individual closures on B/M/P, lip-to-teeth contact on F/V, stillness in pauses, and jumps of the eyes or head. To measure timing for a visible closure, advance the two-column clip frame by frame and subtract the reference closure frame from the generated closure frame. Multiply by 50 ms for the CPU comparison or 40 ms for the neural one. Positive is late. Check several events and mark missing closures separately. A matching container duration alone says nothing about articulation.

For the live path, test from a second Meet client, record a private call with consent and inspect lip releases against the received audio waveform. Initial goals are 20 fps, no accumulated drift, and absolute offset below 150 ms. Report observed numbers and your likeness judgment separately for each mode.

## Smoother head motion (optional)

`fit --pose` also stores each retained frame's face position, scale and angle
(computed once with `face_alignment`; enrollment only, the live renderer needs
numpy alone). `compare --pose-weight W` (default 0.1, 0 disables) adds a modest
penalty for jumping between very different head poses; a clearly better speech
match still wins. With `--allowlist` the original frame indices are stored, so a
retained frame after a dropped gap is not treated as the next recorded frame.
Profiles saved earlier load unchanged and behave as before.

## Voice emotion

The recorded avatar also reacts to how you sound, like the photo avatar: a rising, louder voice lifts the
corners of the mouth (smile) and a falling, softer voice drops them (frown). It is relative to your own
voice, learned over the first second or so of speech, and it fades back to neutral in silence.

- It rides on top of the recorded frame that is playing, so speech and blinks are unaffected.
- The eyes and mouth are placed from each frame's stored face pose (`recorded_expression.py`), then the same
  displacement fields as the photo avatar are applied in a small box around the face (about 1 ms per frame).
- Turn it off with `"voice_expressions": false` in `avatarcam_settings.json` (it is on by default).
- `"expression_strength"` (default 1.5, range 0.5 to 2) scales how far the mouth corners and brows move on the
  recorded avatar. Raise it if the emotion is too faint on camera, lower it if it looks pulled.
- Layout numbers come from the HP-camera profile. If you enroll with a different camera or framing, run
  `.venv-avatar312\Scripts\python.exe measure_recorded_layout.py` and paste its `LAYOUT = ...` line into
  `recorded_expression.py`.

## More profiles and longer recordings

You can keep several recorded avatars and switch between them from the tray: **Recorded avatar profile**
lists every pose-enabled `.npz` under `recorded_profiles_dir` (default `%USERPROFILE%\AvatarCam_private`,
including subfolders). Pick one to switch; **Refresh list** picks up new files. A profile that fails to load
leaves the current avatar on screen and your settings unchanged.

`recorded_avatar.py fit` now takes `--max-seconds` (default 90 as before; `0` = the whole recording), so a
longer session gives the matcher more mouth shapes and head poses. Budget about 0.6 MB of profile per second.

### Train on a GPU machine

`train_profile_remote.ps1` uploads a recording to a private temp folder on a machine you can SSH to, runs
`fit --pose` there with this checkout's code, copies the profile into `AvatarCam_private\profiles`, and deletes
the remote folder (keep it with `-KeepRemote`):

```powershell
.\train_profile_remote.ps1 -RemoteHost montjac@10.79.85.35 `
    -RemotePython /home/montjac/miniconda3/envs/mimictalk/bin/python `
    -Source "$env:USERPROFILE\AvatarCam_private\recordings\session2.mp4" -Name jake_session2
```

Use `-RemoteSource /path/on/remote.mp4` instead of `-Source` for a video already there, and `-MaxSeconds 300`
to cap the length.

Face pose is computed on every CUDA GPU at once: the frames are split into one contiguous chunk per GPU
and put back in order. Set `AVATARCAM_GPUS` on the remote (`0`, `0,1` or `cpu`) to choose. Clips under
about 400 frames (20 s) use one GPU, since a second one costs more to start than it saves. On the 3090
box a single GPU does about 23 frames/s and both together about 33 frames/s on a 25 s clip (more on long
ones, where start-up matters less), so a 5-minute recording takes roughly 3-4 minutes of pose work.

The model is not compiled (`torch.compile`): face_alignment 1.5 cannot cache the compiled model on
PyTorch below 2.6 and printed "Failed to save compile cache" while recompiling on every run.

### Recording checklist for a better profile

- Only you, filmed with the camera and headset you will use live; same lighting and framing as enrollment.
- 3-5 minutes: mix normal talking, questions, laughing, emphasis, short pauses and a few 5-10 s silences.
- Face the camera with your head centered; small natural movement is fine, turning away is wasted frames.
- Audio from your own microphone, synchronized with the video, no music and no second voice.
- Footage of other people talking (interviews, shows) is not suitable: the matcher would learn their voice and
  face, and the avatar must only ever be you.
