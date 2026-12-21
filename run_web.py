r"""Phone web app, started from the project root (Windows / Mac / Linux).

    .venv\Scripts\python run_web.py                  # Windows: simulator car, no real car needed
    .venv/bin/python run_web.py                      # Mac / Linux

Then open http://localhost:8000 (laptop) or http://<laptop-ip>:8000 (phone on the same Wi-Fi).

This only wraps simulator/app/web/server.py: the server, its options and its page are unchanged.
Differences from calling that module yourself:
- it works from the project root (it puts simulator/ on the import path for you);
- recordings and the download list use outputs/ (the same folder as the main project's runs),
  unless you pass --races-dir;
- it opens the page in Chrome (or the default browser) by itself (--no-browser: not) and prints the address for the phone;
- the default source is the simulator (`--source sim`); `--source real` drives the real car. With the real car it
  first checks that the laptop is on the car's Wi-Fi (it stops with a clear message if not), and manual
  reverse (hold S) is on; `--no-reverse` turns it off.

All other options are passed on, e.g. `--port 8080`, `--no-client-watchdog`, `--source video --video x.mp4`.
`python run_web.py --help` lists them.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIMULATOR = ROOT / "simulator"
CAR_IP = "172.16.11.1"


def on_car_network(car_ip: str = CAR_IP) -> tuple[bool, str]:
    """(True, our address) when the laptop's route to the car is on the car's own network (same /24).
    Nothing is sent: connecting a UDP socket only asks the OS which address it would use."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((car_ip, 9))
            mine = s.getsockname()[0]
    except OSError:
        return False, "no network"
    return mine.split(".")[:3] == car_ip.split(".")[:3], mine


def laptop_addresses() -> list[str]:
    """This laptop's IPv4 addresses that a phone on the same Wi-Fi could reach."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    for probe in (CAR_IP, "8.8.8.8"):                   # the address of the route to the car / the internet
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 9))
                found.add(s.getsockname()[0])
        except OSError:
            pass
    return sorted(a for a in found if not a.startswith(("127.", "169.254.")))


CHROME = [Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
          Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
          Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe"]


def open_browser(url: str) -> None:
    """Chrome if it is installed (the user's choice), else the default browser."""
    import subprocess
    for chrome in CHROME:
        if chrome.exists():
            try:
                subprocess.Popen([str(chrome), "--new-window", url])
                return
            except OSError:
                break
    webbrowser.open(url)


def open_when_ready(port: int, browser: bool) -> None:
    """When the server answers: print the addresses for the phone, and open the page on this laptop."""
    url = f"http://localhost:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/api/status", timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    else:
        return
    lines = ["", "=" * 60, f"  Laptop:  {url}"]
    for ip in laptop_addresses():
        note = "  <- phone on the CAR's Wi-Fi" if ip.startswith(CAR_IP.rsplit(".", 1)[0] + ".") else ""
        lines.append(f"  Phone:   http://{ip}:{port}{note}")
    lines += ["  (the phone must be on the same Wi-Fi as this laptop: with the real car, join the phone",
              "   to the CAR's Wi-Fi too; a university / guest Wi-Fi usually blocks phone -> laptop)", "=" * 60, ""]
    print("\n".join(lines), flush=True)
    if browser:
        open_browser(url)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    real = "--source=real" in args or any(a == "--source" and i + 1 < len(args) and args[i + 1] == "real"
                                          for i, a in enumerate(args))
    if real:
        if "--no-net-check" in args:
            args.remove("--no-net-check")
        else:
            ok, mine = on_car_network()
            if not ok:
                sys.exit("\nNOT CONNECTED TO THE CAR.\n"
                         f"This laptop's address is {mine}; the car's network is {CAR_IP.rsplit('.', 1)[0]}.x.\n"
                         "Turn the car on, join the CAR's Wi-Fi (not the university Wi-Fi), then run this again.\n"
                         "(Without the car there is no video, so the page stays black. --no-net-check skips this check.)")
        if "--race" in args:                               # gone: the server never races the real car
            args.remove("--race")
            print("The page's Race is off with the real car. The autonomous run is: go.py race", flush=True)
        # the page's race runs the simulator app's controller (not The Golden Demo, faster, not tuned for
        # this board: runs 2026-12-21 12:04 and 15:55 drove at speed 27-40): off with the real car
        args.append("--no-race")
        if "--no-reverse" in args:
            args.remove("--no-reverse")                    # reverse (S key) is on by default with the real car
        elif "--allow-reverse" not in args:
            args.append("--allow-reverse")
    browser = "--no-browser" not in args
    if not browser:
        args.remove("--no-browser")
    port = 8000
    for i, a in enumerate(args):
        if a == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
        elif a.startswith("--port="):
            port = int(a.split("=", 1)[1])
    if "-h" not in args and "--help" not in args:
        threading.Thread(target=open_when_ready, args=(port, browser), daemon=True).start()
    if "--races-dir" not in args:
        args += ["--races-dir", str(ROOT / "outputs")]
    sys.path.insert(0, str(SIMULATOR))
    try:
        from app.web import server
    except ModuleNotFoundError as e:
        if e.name in ("fastapi", "uvicorn", "starlette", "websockets"):
            sys.exit(f"Missing package '{e.name}'. Install the requirements once:\n"
                     f"  {sys.executable} -m pip install -r requirements.txt")
        raise
    sys.argv = ["run_web.py"] + args
    server.main()


if __name__ == "__main__":
    main()
