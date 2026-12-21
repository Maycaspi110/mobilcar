"""On-screen messages for the car scripts (go.py, mini_test.py), in Hebrew: windows that pop up on top.

- StatusWindow: a small always-on-top window that shows the latest messages while a program runs.
  It lives in its own process, so it never blocks the car's control loop.
- ask(text): a box on top with "סע" (go) / "עצור" (stop) buttons; returns True for go.
- tell(text): a box on top with an "אישור" (OK) button (waits for it).
Hebrew is shown right-to-left: every line is wrapped in a right-to-left embedding (U+202B ... U+202C), otherwise
Tk lays the parts of a mixed Hebrew / number / English line out left-to-right (checked on screen 2026-12-21).
Uses tkinter (part of Python): no extra package. Every message is also printed in the terminal.
If no window can be shown (no display), the terminal is used alone.
"""
from __future__ import annotations

import subprocess
import sys

TITLE = "הרכב"
BG, FG, YELLOW, DIM = "#10151c", "#ffffff", "#ffe066", "#c9d3df"
FONT = "Segoe UI"


def rtl(text: str) -> str:
    """Right-to-left display of every line (Hebrew with numbers / English inside)."""
    return "\n".join(f"\u202b{line}\u202c" for line in text.split("\n"))


STOP_CODE = 3                                    # the window process exits with this when the red button is pressed


class StatusWindow:
    """A message window on top of everything; show() adds a line, close() removes the window."""

    def __init__(self, title: str = TITLE):
        self.p = None
        try:
            self.p = subprocess.Popen([sys.executable, __file__, "--window", title], stdin=subprocess.PIPE,
                                      text=True, encoding="utf-8")
        except Exception:  # noqa: BLE001  no window: the terminal text is enough
            self.p = None

    def show(self, text: str) -> None:
        print(f">> {text}", flush=True)
        if self.p is not None and self.p.poll() is None:
            try:
                self.p.stdin.write(text.replace("\n", "\x1f") + "\n")   # one message = one pipe line
                self.p.stdin.flush()
            except OSError:
                pass

    def stop_pressed(self) -> bool:
        """The red button (or the window's X) was pressed: the user wants everything stopped."""
        return self.p is not None and self.p.poll() == STOP_CODE

    def close(self) -> None:
        if self.p is not None:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=3)
            except Exception:  # noqa: BLE001
                self.p.kill()


def _dialog(text: str, title: str, buttons: list[tuple[str, object, str]]):
    """A box on top of everything, Hebrew right-to-left, with the given (label, value, colour) buttons."""
    import tkinter as tk
    r = tk.Tk()
    r.title(title)
    r.attributes("-topmost", True)
    r.configure(bg=BG)
    r.resizable(False, False)
    result = {"v": buttons[-1][1]}                          # closing the window = the last button (stop)
    tk.Label(r, text=rtl(text), font=(FONT, 16), fg=FG, bg=BG, wraplength=620, justify="right",
             anchor="e", padx=24, pady=20).pack(fill="x")
    row = tk.Frame(r, bg=BG)
    row.pack(pady=(0, 18))

    def pick(v):
        result["v"] = v
        r.destroy()

    for label, value, colour in buttons:
        tk.Button(row, text=label, font=(FONT, 14, "bold"), width=8, bg=colour, fg="white",
                  activebackground=colour, relief="flat", command=lambda v=value: pick(v)).pack(side="right", padx=10)
    r.protocol("WM_DELETE_WINDOW", lambda: pick(buttons[-1][1]))
    r.update_idletasks()
    w, h = r.winfo_width(), r.winfo_height()
    r.geometry(f"+{(r.winfo_screenwidth() - w) // 2}+{(r.winfo_screenheight() - h) // 3}")
    r.lift()
    r.focus_force()
    r.mainloop()
    return result["v"]


def ask(text: str, title: str = TITLE) -> bool:
    print(f"\n>> {text}", flush=True)
    try:
        return bool(_dialog(text, title, [("סע", True, "#16a34a"), ("עצור", False, "#dc2626")]))
    except Exception:  # noqa: BLE001  no display: ask in the terminal
        try:
            input("   [Enter = go, Ctrl+C = stop] ")
            return True
        except (EOFError, KeyboardInterrupt):
            return False


def tell(text: str, title: str = TITLE) -> None:
    print(f"\n>> {text}", flush=True)
    try:
        _dialog(text, title, [("אישור", None, "#2563eb")])
    except Exception:  # noqa: BLE001
        pass


def _window(title: str) -> None:
    """The StatusWindow process: big text, newest message on top, the last 8 kept, right-to-left."""
    import threading
    import tkinter as tk
    r = tk.Tk()
    r.title(title)
    r.attributes("-topmost", True)
    r.geometry("+40+40")
    r.configure(bg=BG)
    top = tk.Label(r, text="", font=(FONT, 20, "bold"), fg=YELLOW, bg=BG,
                   wraplength=760, justify="right", anchor="e", padx=18, pady=14)
    top.pack(fill="x")
    rest = tk.Label(r, text="", font=(FONT, 12), fg=DIM, bg=BG,
                    wraplength=760, justify="right", anchor="e", padx=18, pady=10)
    rest.pack(fill="x")
    lines: list[str] = []
    code = {"v": 0}

    def stop() -> None:
        code["v"] = STOP_CODE
        r.destroy()

    tk.Button(r, text="עצירה וסיום", font=(FONT, 16, "bold"), bg="#dc2626", fg="white",
              activebackground="#dc2626", relief="flat", padx=20, pady=6, command=stop).pack(pady=(4, 14))
    r.protocol("WM_DELETE_WINDOW", stop)

    def add(msg: str) -> None:
        lines.insert(0, msg)
        del lines[8:]
        top.config(text=rtl(lines[0]))
        rest.config(text=rtl("\n".join(lines[1:])))
        r.lift()

    def reader() -> None:
        for line in sys.stdin:
            r.after(0, add, line.rstrip("\n").replace("\x1f", "\n"))
        r.after(0, r.destroy)                   # the program ended: close the window

    threading.Thread(target=reader, daemon=True).start()
    r.mainloop()
    sys.exit(code["v"])


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--window":
        sys.stdin.reconfigure(encoding="utf-8")
        _window(sys.argv[2] if len(sys.argv) > 2 else TITLE)
