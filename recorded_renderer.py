"""recorded_renderer.py - plays the recording-trained avatar (recorded_avatar.Portrait) inside the tray app."""
from io import BytesIO

from PIL import Image

from avatar_renderer import W, H
from recorded_avatar import Portrait
from recorded_expression import DEFAULT_STRENGTH, RecordedExpression


class RecordedAvatarRenderer:
    """Front-facing, continuous playback with the silence gate and calm idle face.

    Voice emotion (smile / frown from the pitch and loudness of what you say) is applied on top of the
    recorded frame when render() is given an `expression`. If it cannot be set up the avatar still plays,
    just without emotion (see expression_error).

    Check load_error after constructing: it is None when the profile loaded.
    """

    def __init__(self, cfg):
        self.model = None
        self.load_error = None
        self.expression = None
        self.expression_error = None
        try:
            self.model = Portrait(cfg["recorded_profile"], frontal=True, continuous=True, gate_silence=True)
        except Exception as e:  # missing file, profile without pose data, too few frontal frames...
            self.load_error = str(e)
            return
        try:
            a, b = self.model.offsets[:2]
            with Image.open(BytesIO(self.model.jpeg[a:b].tobytes())) as first:
                size = first.size
            expression = RecordedExpression(self.model.poses, size, (W, H),
                                            cfg.get("expression_strength", DEFAULT_STRENGTH))
            if expression.usable:
                self.expression = expression
            else:
                self.expression_error = "no usable face pose in this profile"
        except Exception as e:
            self.expression_error = str(e)
        if self.expression_error:
            print("Voice emotion unavailable for the recorded avatar (%s)." % self.expression_error)

    def render(self, block, expression=0.0):
        """block: the last 50 ms of microphone samples at 16 kHz (zeros when silent).
        expression: -1 (frown) .. +1 (smile), from voice_expression.VoiceExpression; 0 = neutral."""
        self.model.select(block)
        frame = self.model.frame((W, H))
        if self.expression is not None and expression:
            frame = self.expression.apply(frame, self.model.index, expression)
        return frame
