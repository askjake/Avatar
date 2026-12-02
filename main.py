"""main.py - AvatarCam entry point: settings window -> audio + render threads -> tray."""
import threading
import config
from audio_monitor import AudioMonitor
from photo_avatar import PhotoAvatarRenderer, make_renderer
try:
    from recorded_renderer import RecordedAvatarRenderer
except Exception as _e:  # the recorded style is optional; the app still runs without it
    print("Recorded avatar unavailable:", _e)
    RecordedAvatarRenderer = None
from virtual_cam import VirtualCam
from settings_ui import show_settings
from tray import build_tray


class App:
    def __init__(self, cfg):
        self.cfg = cfg
        self.audio = AudioMonitor(config.resolve_mic(cfg), cfg["sensitivity"])
        self.set_renderer(cfg)
        self.render_lock = threading.Lock()
        self.cam = None
        self.status = "Starting"
        self.icon = None
        self.settings_open = False

    def build_renderer(self, cfg):
        """The renderer for cfg; the recorded avatar when asked for and loadable, else the normal style."""
        if cfg.get("recorded") and RecordedAvatarRenderer is not None:
            try:
                recorded = RecordedAvatarRenderer(cfg)
                if recorded.load_error is None:
                    return recorded
                print("Recorded avatar unavailable (%s) - using the normal style." % recorded.load_error)
            except Exception as e:
                print("Recorded avatar failed (%s) - using the normal style." % e)
        return make_renderer(cfg)

    def wants_expressions(self, renderer, cfg):
        """Voice emotion runs for the photo avatar and for a recorded avatar that can show it."""
        if not cfg.get("voice_expressions", True):
            return False
        if isinstance(renderer, PhotoAvatarRenderer):
            return True
        return (RecordedAvatarRenderer is not None and isinstance(renderer, RecordedAvatarRenderer)
                and renderer.expression is not None)

    def set_renderer(self, cfg):
        self.renderer = self.build_renderer(cfg)
        self.audio.enable_expressions(self.wants_expressions(self.renderer, cfg))

    def recorded_active(self):
        """True while the recorded avatar is what is on screen (not merely configured)."""
        return RecordedAvatarRenderer is not None and isinstance(self.renderer, RecordedAvatarRenderer)

    def toggle_recorded(self):
        want = not self.recorded_active()
        old = self.status
        self.status = "Loading recorded avatar" if want else old
        new = dict(self.cfg, recorded=want)
        renderer = self.build_renderer(new)          # loading takes a second or two; frames keep flowing
        if want and not (RecordedAvatarRenderer is not None and isinstance(renderer, RecordedAvatarRenderer)):
            new["recorded"] = False
            self.status = "Recorded avatar unavailable (see console)"
        elif old != "Loading recorded avatar":
            self.status = "Mic error" if self.audio.error else "Running"
        with self.render_lock:
            self.renderer = renderer
            self.audio.enable_expressions(self.wants_expressions(renderer, new))
        self.cfg = new
        config.save_config(new)

    def frame(self):
        with self.render_lock:
            if self.recorded_active():
                _, pose = self.audio.get_portrait_state()      # voice emotion: -1 frown .. +1 smile (0 when off)
                return self.renderer.render(self.audio.latest_block(), expression=pose)
            if isinstance(self.renderer, PhotoAvatarRenderer):
                level, pose = self.audio.get_portrait_state()
                return self.renderer.render(level, expression=pose)
            level, _, listening = self.audio.get_state()
            return self.renderer.render(level, listening)

    def start(self):
        self.audio.start()
        if self.audio.error:
            print("Microphone error:", self.audio.error)
            self.status = "Mic error"
        else:
            self.audio.calibrate(1.0)   # 1 s of silence -> noise floor
            self.status = "Running"
        self.cam = VirtualCam(self.frame, on_error=lambda e: setattr(self, "status", "Camera error"))
        self.cam.start()

    def open_settings(self):
        if self.settings_open:
            return
        self.settings_open = True
        old = self.status
        self.status = "Paused"
        try:
            new = show_settings(self.cfg, "Save")
            if new:
                self.cfg = new
                config.save_config(new)
                with self.render_lock:
                    self.set_renderer(new)
                self.audio.sensitivity = new["sensitivity"]
                mic = config.resolve_mic(new)
                if mic != self.audio.device:
                    self.audio.device = mic
                    self.audio.start()
                    self.audio.calibrate(1.0)
        finally:
            self.settings_open = False
            self.status = "Mic error" if self.audio.error else (old if old != "Paused" else "Running")

    def recalibrate(self):
        threading.Thread(target=self.audio.calibrate, args=(1.0,), daemon=True).start()

    def quit(self, icon):
        if self.cam:
            self.cam.stop()
        self.audio.stop()
        icon.stop()

    def status_text(self):
        return {"Running": "\u2705 Running", "Paused": "\u23f8 Paused"}.get(self.status, "\u26a0 " + self.status)


def main():
    first_run = not config.config_exists()
    cfg = config.load_config()
    if first_run:
        new = show_settings(cfg)
        if not new:
            return                      # window closed without starting
        cfg = new
        config.save_config(cfg)

    app = App(cfg)
    app.start()
    app.icon = build_tray(app.status_text,
                          lambda: threading.Thread(target=app.open_settings, daemon=True).start(),
                          app.recalibrate, app.quit, cfg["skin"], cfg["hair"],
                          is_recorded=app.recorded_active,
                          on_recorded=lambda: threading.Thread(target=app.toggle_recorded, daemon=True).start())
    app.icon.run()                      # blocks until Quit


if __name__ == "__main__":
    main()
