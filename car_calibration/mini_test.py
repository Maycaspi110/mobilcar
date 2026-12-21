r"""Mini car test: the script talks to you, step by step, and moves the car a little. No video needed.

    .venv\Scripts\python car_calibration\mini_test.py            (laptop on the car's Wi-Fi, car on a block)
    .venv\Scripts\python car_calibration\mini_test.py --dry-run  (nothing is sent: prints what it would send)

Steps (a box pops up before each one: OK = go, Cancel = stop; Ctrl+C at any time = wheels straight + stop):
  0. is the car reachable?   (ping; no car command is sent)
  1. neutral                 wheels straight, no throttle, 2 s
  2. steering                left, right, straight (the wheels turn, the car does not drive)
  3. a tiny forward push     speed 8 % for 0.6 s, then stop
It uses the same sender as the Golden Demo (src/mobilcar/car_link.py) and the same config, so a car that
moves here gets the same bytes in a real run. It does not change any config or file.
"""
from __future__ import annotations

import argparse
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "tools"))
import popup  # noqa: E402
from mobilcar.car_link import CarLink  # noqa: E402
from mobilcar.config import load_config  # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "universal_pink_anchor.json"
SMALL_SPEED = 8.0          # % : just above the car's dead zone
PUSH_S = 0.6


class PrintSocket:
    """--dry-run: a socket that only prints."""

    def sendto(self, data, addr):
        print(f"   [dry-run] would send {data.hex(' ')} to {addr}")

    def close(self):
        pass


QUIET = False
WINDOW = None


def say(text: str) -> None:
    """The message window on top of the screen (and the terminal); --quiet: terminal only."""
    global WINDOW
    if QUIET:
        print(f"\n>> {text}")
        return
    if WINDOW is None:
        WINDOW = popup.StatusWindow("בדיקת רכב")
    WINDOW.show(text)


def ask(text: str) -> None:
    """A box on top of the screen: OK = do this step, Cancel = stop the test."""
    if QUIET:
        input(f"\n>> {text}  [Enter = go, Ctrl+C = stop] ")
    elif not popup.ask(text, "בדיקת רכב"):
        raise KeyboardInterrupt


def on_car_network(ip: str) -> tuple[bool, str]:
    """True when the laptop's route to the car is on the car's network (same /24). Sends nothing."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((ip, 9))
            mine = s.getsockname()[0]
    except OSError:
        return False, "no network"
    return mine.split(".")[:3] == ip.split(".")[:3], mine


def reachable(ip: str) -> bool:
    flag = "-n" if sys.platform.startswith("win") else "-c"
    r = subprocess.run(["ping", flag, "2", ip], capture_output=True, text=True)
    return r.returncode == 0 and "unreachable" not in r.stdout.lower()


def hold(link: CarLink, wheel: float, speed: float, seconds: float) -> None:
    """Send one command for `seconds`, feeding the link's watchdog the way the camera loop does."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        link.frame_received()
        link.set_command(wheel, speed)
        time.sleep(0.05)


def right_lock_check(link: CarLink, cfg) -> None:
    """The car drives right turns at full right lock ~30 % of the time and goes wide after the top-left U.
    Full right is sent as 0x80 + asg_steer_right_sat = 0xE0; full left as 0x01 (the radio's end). If the servo
    turns further at 0xFF, the right turns can be tighter (config car.asg_steer_right_sat 127)."""
    normal = cfg.asg_steer_right_sat
    try:
        ask("בדיקת הגה ימינה. שימי את הרכב כך שהגלגלים באוויר, והסתכלי על הגלגלים הקדמיים מלמעלה.\n"
            "1) ימינה עד הסוף כמו היום. 2) ישר. 3) ימינה עם עוד טווח.")
        say("1) ימינה כמו היום")
        hold(link, 100.0, 0.0, 2.5)
        say("2) ישר")
        hold(link, 50.0, 0.0, 1.5)
        say("3) ימינה עם עוד טווח")
        cfg.asg_steer_right_sat = 127
        hold(link, 100.0, 0.0, 2.5)
        cfg.asg_steer_right_sat = normal
        hold(link, 50.0, 0.0, 1.0)
        if QUIET:
            print(">> did the wheels turn further in 3 than in 1?")
        else:
            more = popup._dialog("בפעם השלישית הגלגלים פנו יותר ימינה מאשר בפעם הראשונה?", "בדיקת הגה",
                                 [("כן, יותר", True, "#16a34a"), ("לא, אותו דבר", False, "#6b7280")])
            say("כן: יש עוד טווח ימינה. ספרי לי, ונכין הגדרה שמשתמשת בו." if more else
                "לא: ההגה כבר בקצה. הטווח לא מגביל את הפניות ימינה.")
    except KeyboardInterrupt:
        say("עוצרת.")
    finally:
        cfg.asg_steer_right_sat = normal
        link.stop()
        if WINDOW is not None:
            time.sleep(3)
            WINDOW.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--dry-run", action="store_true", help="print the packets, send nothing")
    ap.add_argument("--quiet", action="store_true", help="no boxes on the screen, terminal only")
    ap.add_argument("--lock", action="store_true",
                    help="only the right-lock check: full right as driven today (byte 0xE0) and then the most the "
                         "radio allows (0xFF); do the wheels turn further the second time?")
    a = ap.parse_args()
    if hasattr(signal, "SIGBREAK"):                         # go.py's stop button: stop like Ctrl+C
        signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    global QUIET
    QUIET = a.quiet
    cfg = load_config(a.config).car

    say(f"בדיקת רכב קטנה. כתובת הרכב: {cfg.ip}:{cfg.port}")
    if a.dry_run:
        say("ריצת ניסיון: שום דבר לא נשלח לרכב.")
    else:
        ok, mine = on_car_network(cfg.ip)
        if not ok:
            (print if QUIET else popup.tell)(f"המחשב לא מחובר לרכב.\nהכתובת של המחשב: {mine}\nהרשת של הרכב: "
                f"{cfg.ip.rsplit('.', 1)[0]}.x\nהדליקי את הרכב, התחברי ל-Wi-Fi של הרכב (לא של האוניברסיטה), "
                "בדקי את הסוללה, ואז הריצי שוב.")
            sys.exit(1)
        say(f"מחוברת לרשת של הרכב ({mine}).")
        say("תשובת ping: " + ("כן" if reachable(cfg.ip) else "לא (הרבה רכבים לא עונים ל-ping, זה בסדר)"))
        say("שימי את הרכב על קובייה כך שהגלגלים באוויר, או במקום פתוח.")

    link = CarLink(cfg, sock=PrintSocket() if a.dry_run else None)
    link.start()
    if a.lock:
        right_lock_check(link, cfg)
        return
    try:
        ask("שלב 1: גלגלים ישרים, בלי גז, 2 שניות.")
        hold(link, 50.0, 0.0, 2.0)
        say("סיום שלב 1. הגלגלים נשארו ישרים? אם לא, צריך לכייל את הערך של \"ישר\".")

        ask("שלב 2: הגה. הגלגלים יפנו שמאלה, ימינה ואז ישר. הרכב לא נוסע.")
        for name, wheel in (("שמאלה", 0.0), ("ימינה", 100.0), ("ישר", 50.0)):
            say(name)
            hold(link, wheel, 0.0, 1.5)
        say("סיום שלב 2. הגלגלים הקדמיים פנו לשני הצדדים?")

        ask(f"שלב 3: דחיפה קטנה קדימה. מהירות {SMALL_SPEED:.0f}% למשך {PUSH_S} שניות, ואז עצירה. ידיים רחוק מהגלגלים!")
        hold(link, 50.0, SMALL_SPEED, PUSH_S)
        hold(link, 50.0, 0.0, 1.0)
        say("סיום שלב 3. הגלגלים / הרכב זזו קצת ואז עצרו?")
        say("אם הרכב לא זז: הוא מחובר אבל לא נוסע. בדקי קודם את הסוללה.")
    except KeyboardInterrupt:
        say("Ctrl+C: עוצרת את הרכב.")
    finally:
        link.stop()
        say("הרכב עצר (גלגלים ישרים, מהירות 0). סיימנו.")
        if WINDOW is not None:
            time.sleep(2)
            WINDOW.close()


if __name__ == "__main__":
    main()
