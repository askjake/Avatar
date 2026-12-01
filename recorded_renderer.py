"""recorded_renderer.py - plays the recording-trained avatar (recorded_avatar.Portrait) inside the tray app."""
from avatar_renderer import W, H
from recorded_avatar import Portrait


class RecordedAvatarRenderer:
    """Front-facing, continuous playback with the silence gate and calm idle face.

    Check load_error after constructing: it is None when the profile loaded.
    """

    def __init__(self, cfg):
        self.model = None
        self.load_error = None
        try:
            self.model = Portrait(cfg["recorded_profile"], frontal=True, continuous=True, gate_silence=True)
        except Exception as e:  # missing file, profile without pose data, too few frontal frames...
            self.load_error = str(e)

    def render(self, block):
        """block: the last 50 ms of microphone samples at 16 kHz (zeros when silent)."""
        self.model.select(block)
        return self.model.frame((W, H))
