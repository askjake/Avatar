"""tray.py - pystray tray icon + menu."""
import pystray
from avatar_renderer import make_icon


def _profile_menu(profiles, is_profile, on_profile):
    """Submenu rebuilt each time the tray menu is rebuilt (icon.update_menu()), so new profiles show up."""
    def items():
        try:
            entries = list(profiles())
        except Exception as e:
            print("Could not list recorded profiles (%s)." % e)
            entries = []
        if not entries:
            yield pystray.MenuItem("(no profiles found)", None, enabled=False)
        for label, path in entries:
            yield pystray.MenuItem(label, (lambda p: lambda icon, item: on_profile(p))(path), radio=True,
                                   checked=(lambda p: lambda item: bool(is_profile and is_profile(p)))(path))
        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem("Refresh list", lambda icon, item: icon.update_menu())
    return pystray.Menu(items)


def build_tray(get_status, on_settings, on_recalibrate, on_quit, skin, hair, is_recorded=None, on_recorded=None,
               profiles=None, is_profile=None, on_profile=None):
    items = [
        pystray.MenuItem(lambda item: get_status(), None, enabled=False),   # status line, not clickable
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Settings...", lambda icon, item: on_settings()),
        pystray.MenuItem("Recalibrate Mic", lambda icon, item: on_recalibrate()),
    ]
    if on_recorded is not None:
        items.append(pystray.MenuItem("Recorded avatar (front-facing)", lambda icon, item: on_recorded(),
                                      checked=lambda item: bool(is_recorded and is_recorded())))
    if profiles is not None and on_profile is not None:
        items.append(pystray.MenuItem("Recorded avatar profile", _profile_menu(profiles, is_profile, on_profile)))
    items += [pystray.Menu.SEPARATOR, pystray.MenuItem("Quit", lambda icon, item: on_quit(icon))]
    menu = pystray.Menu(*items)
    return pystray.Icon("AvatarCam", make_icon(64, skin, hair), "AvatarCam", menu)
