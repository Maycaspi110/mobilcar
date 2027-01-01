r"""ONE command for the real car. It joins the car's Wi-Fi by itself, shows the car's camera live, and goes back.

    .venv\Scripts\python go.py          live camera in the browser + manual driving (arrows / W A S D, S = reverse)
    .venv\Scripts\python go.py race     autonomous run (Steady Drive, config/steady_drive.json); its live camera
                                        window opens on top, and at the end the computer tells you how the run went
    .venv\Scripts\python go.py city     final project: the autonomous run (fix 13, slow: speed 14.5) + the city's
                                        traffic-control app in the browser: ONE screen with the car's camera
                                        (the light, the pedestrian and a red box round objects drawn in it), the
                                        city from above, and the buttons (traffic light, pedestrian, slow zone)
                                        + any object on the road: it stops, plans a way round it (backing up
                                        first when it is too close) and goes round it
    .venv\Scripts\python go.py obstacles   final project, first goal: the autonomous run (fix 13, speed 16) that
                                        sees an object in front of it, slows down, stops before it and waits
                                        until it is taken away (no city app)
    .venv\Scripts\python go.py obstacles-try  the object detection on May's recording of objects (no car)
    .venv\Scripts\python go.py city-try the same app on a recorded run (no car, no Wi-Fi change)
    .venv\Scripts\python go.py city-sim the same app with the city simulator: the drawn track from above,
                                        you press red / pedestrian / obstacle and see what the car does
    .venv\Scripts\python go.py race --golden     the same with The Golden Demo (the result handed in)
    .venv\Scripts\python go.py race any     the same on a light board of ANY colour with dark lines
                                        (white + black, white + blue, pink ...)
    .venv\Scripts\python go.py test     mini car test (wheels, a tiny push), step by step in boxes on the screen
    .venv\Scripts\python go.py stop     STOP THE CAR, from any terminal (a second one is fine): the autonomous
                                        run stops and saves, the web page is killed, and the car gets speed 0

What it does, in order:
  1. switches this laptop to the car's Wi-Fi (a saved Wi-Fi named WL_FPV_CAR_..., or --car-wifi NAME);
  2. waits until the car's network is there;
  3. starts the program: the browser page opens by itself and the phone address is printed;
  4. Ctrl+C (or q in the camera window) stops the car and the program;
  5. switches the laptop back to the Wi-Fi it was on before (internet again).
While it runs, saved Wi-Fis in range that connect automatically (e.g. Ariel_University) are set to manual, so
Windows does not jump back to them and drop the car; a guard re-joins the car if the link still drops.
They are set back to automatic at the end (or at the next start, if a session was killed).
It talks to you in a window that pops up on top of the screen (also printed). --quiet: terminal text only.
The window's red button stops everything (the car first), the same as Ctrl+C in the terminal.
It does not hold the Wi-Fi: with --hold-wifi it also keeps Windows from jumping to the university Wi-Fi.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
import popup  # noqa: E402

PY = sys.executable
CAR_IP = "172.16.11.1"
GOLDEN = ["tools/pink30/drive.py", "--drive", "--no-map", "--config", "config/universal_pink_anchor.json",
          "--start-max-speed", "20.5", "--start-cap-s", "25", "--max-speed", "22.0", "--label", "THE GOLDEN DEMO"]
# the main autonomous run (go.py race), chosen 2026-12-23: The Golden Demo's command with fix 10's settings
MAIN = [x if x != "config/universal_pink_anchor.json" else "config/steady_drive.json" for x in GOLDEN]
MAIN[MAIN.index("--label") + 1] = "STEADY DRIVE"
FIXES = {1: "config/universal_pink_far.json", 2: "config/universal_pink_corner.json",
         3: "config/universal_pink_kp30.json", 4: "config/universal_pink_rightlock.json",
         5: "config/universal_pink_quick.json", 6: "config/universal_pink_brake.json",
         7: "config/universal_pink_steady7.json", 8: "config/universal_pink_steady8.json",
         9: "config/universal_pink_steady9.json",
         10: "config/universal_pink_steady10.json",
         11: "config/universal_pink_steady11.json",
         12: "config/universal_pink_steady12.json",
         13: "config/universal_pink_steady12.json"}   # 13 = 12 + --floor-guard (drive.py)   # go.py race --fix N
QUIET = False


WINDOW: "popup.StatusWindow | None" = None


def speak(text: str) -> None:
    """Show the message in the window on top of the screen (and print it)."""
    global WINDOW
    if QUIET:
        print(f">> {text}", flush=True)
        return
    if WINDOW is None:
        WINDOW = popup.StatusWindow("הרכב")
    WINDOW.show(text)


def netsh(*args: str) -> str:
    r = subprocess.run(["netsh", "wlan", *args], capture_output=True)
    return r.stdout.decode("mbcs" if sys.platform.startswith("win") else "utf-8", errors="ignore")


def current_wifi() -> str | None:
    for line in netsh("show", "interfaces").splitlines():
        m = re.match(r"\s*SSID\s*:\s*(.+?)\s*$", line)          # not BSSID
        if m:
            return m.group(1)
    return None


def car_profile(name: str | None) -> str | None:
    if name:
        return name
    for line in netsh("show", "profiles").splitlines():
        m = re.search(r":\s*(WL_FPV_CAR\S*)\s*$", line)
        if m:
            return m.group(1)
    return None


def on_car_network() -> bool:
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((CAR_IP, 9))
            return s.getsockname()[0].rsplit(".", 1)[0] == CAR_IP.rsplit(".", 1)[0]
    except OSError:
        return False


def my_car_address() -> str | None:
    """This laptop's address on the car's Wi-Fi (the phone opens the web page there)."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((CAR_IP, 9))
            return s.getsockname()[0]
    except OSError:
        return None


def join_car(profile: str | None) -> bool:
    if on_car_network():
        speak("מחוברת לרכב.")
        return True
    if not profile:
        speak("לא מצאתי את ה-Wi-Fi של הרכב. התחברי אליו פעם אחת לבד, ואז הריצי שוב.")
        return False
    speak("מתחברת ל-Wi-Fi של הרכב... (האינטרנט יחזור בסוף)")
    netsh("connect", f"name={profile}")
    for _ in range(40):                                    # up to 20 s
        if on_car_network():
            speak("מחוברת לרכב.")
            return True
        time.sleep(0.5)
    speak("לא הצלחתי להתחבר לרכב. בדקי שהרכב דולק.")
    return False


RESTORE = ROOT / "outputs" / ".wifi_auto_restore.json"   # Wi-Fi profiles to switch back to "automatic"


def visible_ssids() -> set[str]:
    out = set()
    for line in netsh("show", "networks").splitlines():
        m = re.match(r"\s*SSID \d+\s*:\s*(.+?)\s*$", line)
        if m:
            if m.group(1).strip():
                out.add(m.group(1).strip())
    return out


def connects_automatically(name: str) -> bool:
    return "Connect automatically" in netsh("show", "profile", f"name={name}")


def hold_auto_wifi(car: str | None) -> list[str]:
    """Windows jumps back to a Wi-Fi with internet (e.g. Ariel_University) and drops the car. For this session,
    every saved Wi-Fi in range that connects automatically is set to manual; restore_auto_wifi() undoes it."""
    names = sorted(n for n in visible_ssids() | {current_wifi() or ""}
                   if n and n != car and connects_automatically(n))
    for n in names:
        netsh("set", "profileparameter", f"name={n}", "connectionmode=manual")
    if names:
        RESTORE.parent.mkdir(exist_ok=True)
        RESTORE.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
        pass                                               # no message: it confused more than it helped
    return names


def restore_auto_wifi() -> None:
    """Back to "connect automatically" (also after a session that was killed before it could do it)."""
    if not RESTORE.exists():
        return
    try:
        names = json.loads(RESTORE.read_text(encoding="utf-8"))
    except ValueError:
        names = []
    for n in names:
        netsh("set", "profileparameter", f"name={n}", "connectionmode=auto")
    RESTORE.unlink(missing_ok=True)


class CarWifiGuard(threading.Thread):
    """While a program runs: if the laptop leaves the car's network, join the car's Wi-Fi again."""

    def __init__(self, profile: str | None):
        super().__init__(daemon=True)
        self.profile, self.stop = profile, threading.Event()

    def run(self) -> None:
        while not self.stop.wait(2.0):
            if self.profile and not on_car_network():
                speak("החיבור לרכב נפל. מתחברת שוב...")
                netsh("connect", f"name={self.profile}")
                for _ in range(20):
                    if self.stop.is_set() or on_car_network():
                        break
                    time.sleep(0.5)
                if on_car_network():
                    speak("מחוברת שוב לרכב.")


def hotspot(action: str, share: str | None = None) -> dict[str, str]:
    """Windows Mobile hotspot (tools/hotspot.ps1). The car's Wi-Fi does not let a phone reach the laptop, so
    the phone joins the laptop's hotspot and opens http://192.168.137.1:8000. Returns STATUS, SSID, PASS."""
    if not sys.platform.startswith("win"):
        return {"STATUS": "NotWindows"}
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                              str(ROOT / "tools" / "hotspot.ps1"), action, share or ""],
                             capture_output=True, timeout=60).stdout.decode("utf-8", errors="ignore")
    except (OSError, subprocess.TimeoutExpired):
        return {"STATUS": "Failed"}
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


HOTSPOT_IP = "192.168.137.1"                               # Windows always gives its hotspot this address


def go_back(previous: str | None, car: str | None) -> None:
    if previous and previous != car:
        speak("חוזרת ל-Wi-Fi הרגיל.")
        netsh("connect", f"name={previous}")


def stop_child(p: subprocess.Popen, web: bool) -> int:
    """Stop the program the gentle way (it stops the car and saves the videos), else force it."""
    import signal
    import urllib.request
    speak("עוצרת...")
    if web:                                                # the car first
        try:
            urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/api/kill", method="POST"),
                                   timeout=2)
        except OSError:
            pass
    try:
        if sys.platform.startswith("win"):
            p.send_signal(signal.CTRL_BREAK_EVENT)         # = Ctrl+C for this program only
        else:
            p.send_signal(signal.SIGINT)
        return p.wait(timeout=20)                          # saving the videos takes a few seconds
    except (OSError, subprocess.TimeoutExpired):
        if sys.platform.startswith("win"):
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        else:
            p.kill()
        return 1


def report_ready_watch(on_ready):
    """02-01 (go.py city): after Finish Drive the drive program keeps the app up with the report. When the
    report is ready, ON_READY runs once (back to the normal Wi-Fi: the report is on this laptop, not on the car)."""
    import json
    import urllib.request
    st = {"next": 0.0, "done": False}

    def tick():
        if st["done"] or time.monotonic() < st["next"]:
            return
        st["next"] = time.monotonic() + 2.0
        try:
            with urllib.request.urlopen(CITY_URL + "/finish/status", timeout=1) as r:
                stage = json.loads(r.read()).get("stage")
        except (OSError, ValueError):
            return
        if stage == "ready":
            st["done"] = True
            on_ready()
    return tick


def run(args: list[str], web: bool = False, high: bool = False, tick=None) -> int:
    """Run a program until it ends, Ctrl+C, or the red button in the message window.
    high (the autonomous run, 2026-12-27): on Windows the program gets high priority, so other programs
    (Zoom, Chrome, Radeon Software ...) do not slow its 25 decisions a second (run 14:01: 37 ms a frame
    instead of ~19, 349 of 1446 frames skipped). The Mac is unchanged."""
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform.startswith("win") else 0
    if high and sys.platform.startswith("win"):
        flags |= subprocess.HIGH_PRIORITY_CLASS
    p = subprocess.Popen([PY, *args], cwd=ROOT, creationflags=flags)
    try:
        while True:
            try:
                return p.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                if WINDOW is not None and WINDOW.stop_pressed():
                    return stop_child(p, web)
                if tick is not None:
                    tick()
    except KeyboardInterrupt:
        return stop_child(p, web)


CITY_URL = "http://localhost:8010"


def open_city_app() -> None:
    """go.py city: open the traffic-control app in the browser once the drive program serves it."""
    import urllib.request
    import webbrowser

    def wait_and_open():
        for _ in range(60):
            try:
                urllib.request.urlopen(CITY_URL + "/status", timeout=1)
                webbrowser.open(CITY_URL)
                return
            except OSError:
                time.sleep(0.5)

    threading.Thread(target=wait_and_open, daemon=True).start()


TRY_RUN = "run_20261227_143347"     # the best recorded run on the pink board (fix 12, 2026-12-27 14:33)


def city_try() -> None:
    """go.py city-try: the traffic-control app on a recorded run played at its own pace (no car needed)."""
    runs = [ROOT / "outputs" / TRY_RUN] + sorted((ROOT / "outputs").glob("run_*"), key=lambda q: q.stat().st_mtime)[::-1]
    run_dir = next((r for r in runs if (r / "original.mp4").exists() and (r / "commands.csv").exists()), None)
    if run_dir is None:
        speak("אין הקלטה של נסיעה בתיקייה outputs.")
        return
    speak(f"האפליקציה נפתחת בדפדפן עוד רגע ({CITY_URL}).\nנסיעה מוקלטת: {run_dir.name}. לסיום: הכפתור האדום כאן.")
    open_city_app()
    run(["tools/pink30/drive.py", "--video", str(run_dir), "--out", str(ROOT / "outputs" / "city_try"), "--no-map",
         "--config", "config/universal_pink_steady12.json", "--floor-guard", "--max-speed", "16", "--city",
         "--obstacles", "--go-around", "--realtime"])


OBJ_RUN = "web_manual_20261228_144409"   # May's manual recording of objects on the pink board (2026-12-28)


def obstacles_try() -> None:
    """go.py obstacles-try: the object detection + the app on a recording of objects (no car needed).
    In a recording the camera cannot really back up, so after a try or two it says "road blocked"."""
    runs = [ROOT / "outputs" / OBJ_RUN] + sorted((ROOT / "outputs").glob("web_manual_*"), key=lambda q: q.stat().st_mtime)[::-1]
    run_dir = next((r for r in runs if (r / "original.mp4").exists()), None)
    if run_dir is None:
        speak("אין הקלטה של חפצים בתיקייה outputs.")
        return
    speak(f"האפליקציה נפתחת בדפדפן עוד רגע ({CITY_URL}).\nהקלטה: {run_dir.name}. לסיום: הכפתור האדום כאן.")
    open_city_app()
    run(["tools/pink30/drive.py", "--video", str(run_dir), "--out", str(ROOT / "outputs" / "obstacles_try"), "--no-map",
         "--config", "config/universal_pink_steady12.json", "--floor-guard", "--max-speed", "16", "--city",
         "--obstacles", "--go-around", "--realtime"])


def city_sim() -> None:
    """go.py city-sim: the traffic-control app with the city simulator (tools/city_sim.py), no car needed."""
    speak(f"הסימולטור של העיר נפתח בדפדפן עוד רגע ({CITY_URL}).\nלחצי על הכפתורים ותראי מה האוטו עושה. לסיום: הכפתור האדום כאן.")
    open_city_app()
    run(["tools/city_sim.py"])


def obstacle_flags(a) -> list[str]:
    """The drive's object options. Objects on the road: slow down, stop before it (--obstacles); and go round it
    (--go-around). 31-12: the city goes round by default again, the same as city-try (the replay test of it), so
    the car and the test have one setting; --no-go-around: stop and wait only. obstacles: stop only, unless
    --go-around."""
    if not a.obstacles:
        return []
    return ["--obstacles"] + (["--go-around"] if (a.city or a.go_around) and not a.no_go_around else [])


def newest_run(pattern: str = "run_*") -> Path | None:
    runs = sorted((ROOT / "outputs").glob(pattern), key=lambda q: q.stat().st_mtime)
    return runs[-1] if runs else None


def open_folder(folder: Path) -> None:
    """Show the run's folder (original.mp4 = the camera, overlay.mp4 = with lines, boundaries, wheel, speed)."""
    import os
    try:
        os.startfile(str(folder))                          # Windows Explorer
    except (AttributeError, OSError):
        subprocess.Popen(["open", str(folder)])            # Mac


def stop_everything() -> None:
    """go.py stop: a second terminal can always stop the car."""
    import urllib.request
    stop_file = ROOT / "outputs" / ".stop"
    stop_file.parent.mkdir(exist_ok=True)
    stop_file.touch()                                      # the autonomous run (pipeline.run_live) stops and saves
    print(">> עוצרת את הרכב...", flush=True)
    try:                                                   # the web page: KILL (speed 0 until ARM)
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/api/kill", method="POST"),
                               timeout=2)
        print(">> האתר: KILL", flush=True)
    except OSError:
        pass
    if on_car_network():                                   # and the car itself: speed 0, straight
        sys.path.insert(0, str(ROOT / "src"))
        from mobilcar.car_link import CarLink
        from mobilcar.config import load_config
        CarLink(load_config(ROOT / "config" / "universal_pink_anchor.json").car).stop()
    for _ in range(30):                                    # a running autonomous run takes the file
        if not stop_file.exists():
            print(">> הנסיעה האוטונומית נעצרה ונשמרת.", flush=True)
            break
        time.sleep(0.1)
    stop_file.unlink(missing_ok=True)                      # no run: do not stop the next one
    print(">> הרכב עצר.", flush=True)


def main() -> None:
    global QUIET
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="web", choices=("web", "race", "city", "obstacles", "city-try", "city-sim", "obstacles-try",
                                                               "test", "stop"))
    ap.add_argument("board", nargs="?", default="pink", choices=("pink", "any", "white"),
                    help="race: pink = The Golden Demo; any (or white) = a light board of ANY colour with dark "
                         "lines (tools/pink30/any_board.py), the rest is The Golden Demo")
    ap.add_argument("--car-wifi", help="the car's Wi-Fi name (default: the saved WL_FPV_CAR_... one)")
    ap.add_argument("--stay", action="store_true", help="stay on the car's Wi-Fi at the end")
    ap.add_argument("--quiet", action="store_true", help="no window, terminal messages only")
    ap.add_argument("--fix", type=int, choices=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
                    help="race: a try at the drift after the left U (1 = far point follows the bend, "
                         "config/universal_pink_far.json; 2 = that + an earlier turn, config/universal_pink_corner.json; "
                         "3 = 2 + a stronger pull back to the centre, config/universal_pink_kp30.json; "
                         "4 = 2 + the full right steering range, config/universal_pink_rightlock.json; "
                         "5 = back on the line sooner after a blind full-lock hold, config/universal_pink_quick.json; "
                         "6 = 2 + 5 + slower in bends, faster on straights (use with --speed 24), config/universal_pink_brake.json; "
                         "7 = 5 + the delay model at 0.30 s, best in the simulator calibrated to this car, config/universal_pink_steady7.json; "
                         "8 = 7 + a steering trim for this car's right pull (straight at Wheel ~43), "
                         "config/universal_pink_steady8.json; "
                         "9 = 8 + no steering against a sharp turn the dashes show ahead, config/universal_pink_steady9.json; "
                         "10 = 9 + slower at full lock and before sharp turns, config/universal_pink_steady10.json; "
                         "11 = 10 + full right as in The Golden Demo (the trim fades out at full lock), config/universal_pink_steady11.json; "
                         "12 = 11 + stays slow (13) for 0.8 s after a sharp bend is seen, config/universal_pink_steady12.json; "
                         "13 = 12 + floor guard: driving blind at a lock towards the floor beyond the board, it steers to the other lock)")
    ap.add_argument("--golden", action="store_true",
                    help="race: The Golden Demo (config/universal_pink_anchor.json), the result handed in; "
                         "without it: Steady Drive (config/steady_drive.json)")
    ap.add_argument("--lock", action="store_true",
                    help="test: only the right-steering check (is there more range than full right today?)")
    ap.add_argument("--simple", action="store_true",
                    help="race: the simple drive (src/mobilcar/simple_drive.py, config/universal_pink_simple.json): "
                         "the wheel follows the lane it sees, pulls back to the middle, no blind full-lock holds")
    ap.add_argument("--speed", type=float,
                    help="race on the pink board: the top speed after the slow start (The Golden Demo: 22). "
                         "For trying more laps a minute: go up in small steps (23, 24 ...) and watch the turns")
    ap.add_argument("--hold-wifi", action="store_true",
                    help="while it runs: university Wi-Fi does not connect by itself, and a dropped car Wi-Fi "
                         "is joined again")
    ap.add_argument("--go-around", action="store_true",
                    help="obstacles: also go round an object (city: on by default)")
    ap.add_argument("--no-go-around", action="store_true",
                    help="city: do not go round an object, only stop before it and wait until it is taken away")
    a = ap.parse_args()
    a.city = a.what == "city"
    a.obstacles = a.city or a.what == "obstacles"
    if a.what == "obstacles":      # final project, first goal: see an object in front and stop before it
        a.what = "race"
        a.fix = a.fix or 13
        a.speed = 16.0 if a.speed is None else a.speed   # medium: it has to stop in time, not to be fast
    if a.city:                     # final project: the race (fix 13, top speed 20.5) + the simulated city's app
        a.what = "race"
        a.fix = a.fix or 13
        a.speed = 14.5 if a.speed is None else a.speed   # slow: it needs to see, not to be fast (28-12: 16 too fast)
    QUIET = a.quiet
    if a.what == "city-try":       # the city's app on a recorded run, no car and no Wi-Fi change
        city_try()
        return
    if a.what == "city-sim":       # the city's app with the simulator, no car and no Wi-Fi change
        city_sim()
        return
    if a.what == "obstacles-try":  # object detection on a recording of objects, no car and no Wi-Fi change
        obstacles_try()
        return
    if a.what == "stop":
        stop_everything()
        return

    restore_auto_wifi()                                    # a session that was killed before it could
    previous = current_wifi()
    profile = car_profile(a.car_wifi)
    guard = CarWifiGuard(profile)
    before = newest_run()
    before_web = newest_run("web_*")
    started_hotspot = False
    try:
        if a.hold_wifi:
            hold_auto_wifi(profile)
        if not join_car(profile):
            return
        if a.hold_wifi:
            guard.start()
        if a.what == "web":
            hs = hotspot("start", profile)
            started_hotspot = hs.get("STATUS") == "Success"
            speak("האתר נפתח בכרום.\n"
                  "נהיגה: M ואז החצים.  עצירה: רווח.\n"
                  "קווים / צילום נקי: V.  לסיום: הכפתור האדום כאן.")
            if hs.get("STATUS") in ("Success", "AlreadyOn"):
                speak("בטלפון:\n"
                      f"1. Wi-Fi: {hs.get('SSID', '')}\n"
                      f"   סיסמה: {hs.get('PASS', '')}\n"
                      f"2. בדפדפן: http://{HOTSPOT_IP}:8000")
            else:
                ip = my_car_address()
                if ip:
                    speak(f"בטלפון: Wi-Fi של הרכב, ואז בדפדפן: http://{ip}:8000")
            run(["run_web.py", "--source", "real", "--no-client-watchdog"], web=True)
            rec = newest_run("web_*")
            if rec is not None and rec != before_web:          # Rec was pressed on the page
                speak("ההקלטה נשמרה. פותחת את התיקייה.")
                open_folder(rec)
        elif a.what == "race":
            if not popup.ask(("שימי את הרכב על הלוח הוורוד." if a.board == "pink" else
                              "שימי את הרכב על הלוח (הוא לומד את הצבע שלו בהתחלה).") + "\n\n" +
                             ("לסיום: הכפתור Finish drive באפליקציה." if a.city else "לעצירה: Q בחלון המצלמה.")):
                speak("הריצה בוטלה.")
                return
            if a.city:   # the camera is inside the app: no second window
                speak("נוסעת! המצלמה והמפה באפליקציה בדפדפן.\nלסיום: הכפתור Finish drive באפליקציה.")
            else:
                speak("נוסעת! חלון המצלמה נפתח עוד רגע.\n"
                      "V = קווים / צילום נקי.   עצירה: Q, או הכפתור האדום כאן.")
            race = list(GOLDEN if (a.golden or a.fix or a.simple) else MAIN)
            if a.speed is not None:                        # the top speed
                race[race.index("--max-speed") + 1] = f"{a.speed:g}"
                # the slow start (first 25 s) rises with it, 1.5 below as in The Golden Demo (20.5 / 22)
                race[race.index("--start-max-speed") + 1] = f"{a.speed - 1.5:g}"
                lab = race.index("--label") + 1
                race[lab] = ("GOLDEN DEMO" if race[lab] == "THE GOLDEN DEMO" else race[lab]) + f", SPEED {a.speed:g}"
            if a.fix:
                race[race.index("--config") + 1] = FIXES[a.fix]
                race[race.index("--label") + 1] += f" - FIX {a.fix}"
                if a.fix == 13:
                    race.append("--floor-guard")
            if a.simple:
                race[race.index("--config") + 1] = "config/universal_pink_simple.json"
                race[race.index("--label") + 1] += " - SIMPLE"
            if a.board in ("any", "white"):
                race += ["--board", "any"]
                race[race.index("--label") + 1] += " - ANY BOARD"
            race += obstacle_flags(a)
            if a.city:
                race += ["--city"]
                race[race.index("--label") + 1] = "CITY - " + race[race.index("--label") + 1]
                open_city_app()
            elif a.obstacles:
                race[race.index("--label") + 1] = "OBSTACLES - " + race[race.index("--label") + 1]
            tick = None
            if a.city:
                def back_online():
                    guard.stop.set()
                    restore_auto_wifi()
                    if not a.stay:
                        go_back(previous, profile)
                        a.stay = True                  # the end does not switch the Wi-Fi a second time
                    speak("הדוח מוכן ופתוח בדפדפן. לסגירה: Close Report בדוח.")
                tick = report_ready_watch(back_online)
            run(race, high=True, tick=tick)
            after = newest_run()
            if after is not None and after != before and (a.obstacles or a.city):
                print(f"The run is saved in {after}")   # 28-12: no summary window at the end (May: not needed)
            elif after is not None and after != before:
                speak("הריצה נשמרה. הנה הסיכום.")
                out = subprocess.run([PY, "tools/run_report.py", str(after)], cwd=ROOT,
                                     capture_output=True, text=True).stdout
                print(out)
                laps = re.search(r"Pace if it had stayed in the lane: ([\d.]+) laps a minute", out)
                slow = "SLOW" in out
                msg = []
                n = re.search(r"Trouble moments \((\d+)\)", out)
                msg.append(f"{n.group(1)} רגעים בעייתיים (יציאה מהלוח או איבוד קו)." if n else "אין רגעים בעייתיים.")
                if laps:   # a pace, not a lap count: laps with an exit do not count
                    msg.append(f"קצב אפשרי אם לא היה יוצא: {laps.group(1)} סיבובים בדקה. "
                               "זה לא מספר הסיבובים שנספרים: סיבוב עם יציאה מהנתיב לא נחשב. "
                               "כמה סיבובים נקיים היו רואים רק בצילום מלמעלה.")
                dips = [int(m) for m in re.findall(r"turning RIGHT, board seen as little as (\d+) %", out)]
                if dips:                                   # the drift at the corner: higher = stayed on the board
                    msg.append(f"ציון סטייה בפינה: {round(sum(dips) / len(dips))} מתוך 100 (גבוה = סטה פחות).")
                if slow:
                    msg.append("המחשב היה איטי, ולכן הפניות התחילו מאוחר.")
                speak(" ".join(msg))
                open_folder(after)
                popup.tell("איך הלכה הריצה:\n\n" + "\n".join(msg) + "\n\n"
                           "הסרטונים נפתחו בתיקייה:\n"
                           "overlay.mp4 = עם הקווים, הגבולות וההיגוי\n"
                           "original.mp4 = הצילום הנקי")
        else:
            run(["car_calibration/mini_test.py"] + (["--lock"] if a.lock else []))
    finally:
        guard.stop.set()
        if started_hotspot:
            hotspot("stop")
        restore_auto_wifi()
        if not a.stay:
            go_back(previous, profile)
        speak("סיימנו.")
        if WINDOW is not None:
            time.sleep(1.5)
            WINDOW.close()


if __name__ == "__main__":
    main()
