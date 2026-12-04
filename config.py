"""config.py - load/save avatarcam_settings.json (lives next to this file)."""
import json, os

SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "avatarcam_settings.json")

# ---- Preset swatches shown in the settings window (edit freely) ----
SKIN_PRESETS = ["#FDBCB4", "#F1C27D", "#E0AC69", "#C68642", "#8D5524"]
HAIR_PRESETS = ["#4A2C17", "#1B1B1B", "#B5651D", "#E6C27A", "#B03A2E"]

DEFAULTS = {
    "name": "",
    "skin": SKIN_PRESETS[0],
    "hair": HAIR_PRESETS[0],
    "background": "#9FB4C7",   # soft blue-grey
    "mic_device": None,        # None = system default input
    "sensitivity": 1.0,        # threshold multiplier, 0.5 .. 2.0
    "style": "cartoon",        # "cartoon" (drawn face) or "photo" (cut-out of your own head)
    "voice_expressions": True,
    "expression_strength": 1.5,   # recorded avatar: how strongly smiles / frowns show (0.5 subtle .. 2 max)
    "photo": "bike",           # which photo profile to use when style == "photo"
    "recorded": False,         # True = play the recording-trained avatar (tray menu toggles it)
    "recorded_profile": os.path.join(os.path.expanduser("~"), "AvatarCam_private", "pose-run", "jake_hp_frontal.npz"),
    "recorded_profiles_dir": os.path.join(os.path.expanduser("~"), "AvatarCam_private"),  # tray lists *.npz in here
    "mic_name": "",            # optional part of an input name, e.g. "G733"; used instead of mic_device when found
}


def config_exists():
    return os.path.exists(SETTINGS_PATH)


def load_config():
    cfg = dict(DEFAULTS)
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def resolve_mic(cfg):
    """Input device index: the first input whose name contains cfg['mic_name'] (MME preferred),
    otherwise cfg['mic_device']. Device numbers shift when USB audio changes; names do not."""
    name = (cfg.get("mic_name") or "").strip().lower()
    if not name:
        return cfg["mic_device"]
    try:
        import sounddevice as sd
        apis = sd.query_hostapis()
        found = [(0 if apis[d["hostapi"]]["name"] == "MME" else 1, i) for i, d in enumerate(sd.query_devices())
                 if d["max_input_channels"] > 0 and name in d["name"].lower()]
        if found:
            return min(found)[1]
    except Exception as e:
        print("Could not look up the microphone by name (%s)." % e)
    return cfg["mic_device"]


def save_config(cfg):
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
