"""Read single keypresses without blocking, on Windows and POSIX terminals."""

import os
import sys

ESC = "esc"
UP = "up"
DOWN = "down"
ENTER = "enter"

if os.name == "nt":
    import msvcrt
    import time

    _ARROWS = {"H": UP, "P": DOWN}

    class RawKeys:
        def __enter__(self):
            os.system("")  # enables ANSI escape codes in the Windows console
            return self

        def __exit__(self, *exc):
            pass

        def get(self, timeout):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        return _ARROWS.get(msvcrt.getwch())
                    return _translate(ch)
                time.sleep(0.02)
            return None

else:
    import select
    import termios
    import tty

    _ARROWS = {"[A": UP, "[B": DOWN}

    class RawKeys:
        def __enter__(self):
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            return self

        def __exit__(self, *exc):
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

        def _ready(self, timeout):
            return bool(select.select([sys.stdin], [], [], timeout)[0])

        def get(self, timeout):
            if not self._ready(timeout):
                return None
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                if not self._ready(0.05):
                    return ESC
                return _ARROWS.get(sys.stdin.read(2))
            return _translate(ch)


def _translate(ch):
    if ch == "\x1b":
        return ESC
    if ch in ("\r", "\n"):
        return ENTER
    if ch == "\x03":
        raise KeyboardInterrupt
    return ch.lower()
