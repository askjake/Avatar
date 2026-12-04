"""main.py - AvatarCam entry point: settings window -> audio + render threads -> tray."""
import threading
import config
import profiles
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

    def refresh_menu(self):
        """Rebuild the tray menu so check marks follow the avatar on screen."""
        if self.icon is not None:
            try:
                self.icon.update_menu()
            except Exception:
                pass

    def profile_entries(self):
        return profiles.find_profiles(self.cfg.get("recorded_profiles_dir") or profiles.default_dir(),
                                      current=self.cfg.get("recorded_profile"))

    def is_profile_active(self, path):
        return self.recorded_active() and profiles.same_file(path, self.cfg.get("recorded_profile"))

    def select_profile(self, path):
        """Play the recorded avatar from `path`. If it cannot load, keep what is on screen and the saved settings."""
        if self.is_profile_active(path):
            return True
        old = self.status
        self.status = "Loading recorded avatar"
        new = dict(self.cfg, recorded=True, recorded_profile=str(path))
        renderer = self.build_renderer(new)          # loading takes a second or two; frames keep flowing
        if not (RecordedAvatarRenderer is not None and isinstance(renderer, RecordedAvatarRenderer)):
            self.status = "Recorded avatar unavailable (see console)"
            self.refresh_menu()
            return False
        with self.render_lock:
            self.renderer = renderer
            self.audio.enable_expressions(self.wants_expressions(renderer, new))
        self.cfg = new
        config.save_config(new)
        self.status = "Mic error" if self.audio.error else ("Running" if old == "Loading recorded avatar" or old.startswith("Recorded avatar") else old)
        self.refresh_menu()
        return True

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
        self.refresh_menu()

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
                          on_recorded=lambda: threading.Thread(target=app.toggle_recorded, daemon=True).start(),
                          profiles=app.profile_entries, is_profile=app.is_profile_active,
                          on_profile=lambda path: threading.Thread(target=app.select_profile, args=(path,),
                                                                   daemon=True).start())
    app.icon.run()                      # blocks until Quit


if __name__ == "__main__":
    main()
