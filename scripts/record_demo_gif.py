"""Record the README's quickstart GIF from a real run, then render it.

The GIF on the README's first screen is not a mock-up: it is what a fresh virtual
environment printed for ``pip install researchforge && researchforge demo``, at the
times it printed it. ``record`` runs the command in a real terminal (its own session
and controlling tty) and keeps every output chunk with its time; ``render`` draws
those chunks into an animated GIF. Idle gaps longer than 1.2 s are shortened, the
way asciinema's idle limit does; nothing else is changed or added, except the
prompt line naming the command. The raw recording is kept next to the GIF
(``assets/demo/quickstart.cast.json``) so anyone can check one against the other.

    python3 -m venv /tmp/rf-demo/venv
    python scripts/record_demo_gif.py record /tmp/rf-demo/venv/bin assets/demo/quickstart.cast.json
    python scripts/record_demo_gif.py render assets/demo/quickstart.cast.json \
        assets/demo/quickstart.gif

Recording needs macOS or Linux. Rendering needs Pillow and a monospace font
(Menlo on macOS; pass ``--font`` elsewhere).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pty
import re
import select
import struct
import tempfile
import termios
import time
from pathlib import Path
from typing import Any

COMMAND = "pip install researchforge && researchforge demo"
COLS, ROWS = 110, 26
IDLE_LIMIT_S = 1.2
MIN_FRAME_S = 0.06
HOLD_LAST_MS = 7000


def record(venv_bin: Path, out: Path) -> None:
    """Run COMMAND with the venv first on PATH, in an empty folder, in a real terminal."""
    env = {
        **os.environ,
        "PATH": f"{venv_bin.resolve()}:/usr/bin:/bin",
        "TERM": "xterm-256color",
        "COLUMNS": str(COLS),
        "LINES": str(ROWS),
        "VIRTUAL_ENV": str(venv_bin.resolve().parent),
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    }
    env.pop("PYTHONPATH", None)
    workdir = tempfile.mkdtemp(prefix="rf-demo-")
    start = time.monotonic()
    pid, master = pty.fork()
    if pid == 0:  # the child: a fresh session whose controlling terminal is the pty
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
        os.chdir(workdir)
        os.execve("/bin/bash", ["/bin/bash", "--noprofile", "--norc", "-c", COMMAND], env)
    events: list[list[Any]] = []
    status: int | None = None
    while True:
        try:
            ready, _, _ = select.select([master], [], [], 0.5)
            data = os.read(master, 65536) if ready else None
        except OSError:
            break  # the terminal closed: every process holding it has exited
        if data:
            events.append([round(time.monotonic() - start, 3), data.decode("utf-8", "replace")])
            continue
        if data == b"":
            break
        done, code = os.waitpid(pid, os.WNOHANG)
        if done:
            status = code
            break
    if status is None:
        status = os.waitpid(pid, 0)[1]
    if status:
        raise SystemExit(f"the command failed (wait status {status}); nothing written")
    out.write_text(json.dumps({"cols": COLS, "rows": ROWS, "cmd": COMMAND, "events": events}))
    print(f"recorded {len(events)} chunks over {events[-1][0]:.1f} s to {out}")


# ---------------------------------------------------------------------------
# Rendering: a small terminal (text, colours, carriage returns, line erases,
# cursor moves) — what pip's progress bars and the demo actually emit.
# ---------------------------------------------------------------------------

BG, FG = (13, 17, 23), (230, 237, 243)
BASE16 = [
    (13, 17, 23), (255, 123, 114), (63, 185, 80), (210, 153, 34),
    (88, 166, 255), (188, 140, 255), (57, 197, 207), (177, 186, 196),
    (110, 118, 129), (255, 161, 152), (86, 211, 100), (227, 179, 65),
    (121, 192, 255), (210, 168, 255), (86, 212, 221), (255, 255, 255),
]  # fmt: skip
Cell = tuple[str, tuple[int, ...], bool]
_TOKEN = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])|\x1b[()][A-Z0-9]|\x1b.|(.)", re.S)


def _xterm(n: int) -> tuple[int, ...]:
    if n < 16:
        return BASE16[n]
    if n < 232:
        n -= 16
        steps = [0, 95, 135, 175, 215, 255]
        return (steps[n // 36], steps[(n // 6) % 6], steps[n % 6])
    v = 8 + (n - 232) * 10
    return (v, v, v)


class Screen:
    def __init__(self, cols: int, rows: int) -> None:
        self.cols, self.rows = cols, rows
        self.lines: list[list[Cell]] = [self._blank() for _ in range(rows)]
        self.x = self.y = 0
        self.fg: tuple[int, ...] = FG
        self.bold = self.dim = False

    def _blank(self) -> list[Cell]:
        return [(" ", FG, False)] * self.cols

    def _newline(self) -> None:
        self.y += 1
        if self.y >= self.rows:
            self.lines.pop(0)
            self.lines.append(self._blank())
            self.y = self.rows - 1

    def _put(self, ch: str) -> None:
        if self.x >= self.cols:
            self.x = 0
            self._newline()
        colour = self.fg
        if self.dim:
            colour = tuple(int(c * 0.6 + b * 0.4) for c, b in zip(self.fg, BG, strict=True))
        self.lines[self.y][self.x] = (ch, colour, self.bold)
        self.x += 1

    def _sgr(self, params: str) -> None:
        ps = [int(p) if p else 0 for p in params.split(";")] if params else [0]
        i = 0
        while i < len(ps):
            p = ps[i]
            if p == 0:
                self.fg, self.bold, self.dim = FG, False, False
            elif p == 1:
                self.bold = True
            elif p == 2:
                self.dim = True
            elif p == 22:
                self.bold = self.dim = False
            elif 30 <= p <= 37:
                self.fg = BASE16[p - 30]
            elif 90 <= p <= 97:
                self.fg = BASE16[p - 90 + 8]
            elif p == 39:
                self.fg = FG
            elif p == 38 and i + 2 < len(ps) and ps[i + 1] == 5:
                self.fg = _xterm(ps[i + 2])
                i += 2
            elif p == 38 and i + 4 < len(ps) and ps[i + 1] == 2:
                self.fg = tuple(ps[i + 2 : i + 5])
                i += 4
            i += 1

    def feed(self, text: str) -> None:
        for m in _TOKEN.finditer(text):
            ch = m.group(3)
            if ch is not None:
                if ch == "\n":
                    self._newline()
                elif ch == "\r":
                    self.x = 0
                elif ch == "\t":
                    self.x = min(self.cols - 1, (self.x // 8 + 1) * 8)
                elif ch == "\b":
                    self.x = max(0, self.x - 1)
                elif ch >= " ":
                    self._put(ch)
                continue
            params, cmd = m.group(1) or "", m.group(2)
            n = int(params) if params.isdigit() else 1
            if cmd == "m":
                self._sgr(params)
            elif cmd == "K":
                mode = int(params or 0)
                span = (
                    range(self.x, self.cols)
                    if mode == 0
                    else range(0, self.x + 1)
                    if mode == 1
                    else range(self.cols)
                )
                for i in span:
                    self.lines[self.y][i] = (" ", FG, False)
            elif cmd == "A":
                self.y = max(0, self.y - n)
            elif cmd == "B":
                self.y = min(self.rows - 1, self.y + n)
            elif cmd == "C":
                self.x = min(self.cols - 1, self.x + n)
            elif cmd == "D":
                self.x = max(0, self.x - n)
            elif cmd == "G":
                self.x = max(0, n - 1)


def render(cast_path: Path, out: Path, font_path: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    cast = json.loads(cast_path.read_text())
    font = ImageFont.truetype(font_path, 15)
    bold = ImageFont.truetype(font_path, 15, index=1) if font_path.endswith(".ttc") else font
    cw, ch, pad, bar = round(font.getlength("M")), 20, 16, 30
    screen = Screen(cast["cols"], cast["rows"])

    def image() -> Any:
        w, h = pad * 2 + cw * screen.cols, bar + pad * 2 + ch * screen.rows
        img = Image.new("RGB", (w, h), BG)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, w, bar], fill=(22, 27, 34))
        for i, dot in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            draw.ellipse([14 + i * 20, 10, 26 + i * 20, 22], fill=dot)
        for y, line in enumerate(screen.lines):
            for x, (glyph, colour, is_bold) in enumerate(line):
                if glyph != " ":
                    draw.text(
                        (pad + x * cw, bar + pad + y * ch),
                        glyph,
                        fill=colour,
                        font=bold if is_bold else font,
                    )
        return img

    screen.feed(f"\x1b[32m$\x1b[0m \x1b[1m{cast['cmd']}\x1b[0m\r\n")
    frames, durations = [image()], [1200]
    last, pending = 0.0, 0.0
    for at, chunk in cast["events"]:
        screen.feed(chunk)
        pending += min(IDLE_LIMIT_S, at - last)
        last = at
        if pending < MIN_FRAME_S:
            continue
        durations[-1] += int(pending * 1000)
        pending = 0.0
        frames.append(image())
        durations.append(60)
    durations[-1] = HOLD_LAST_MS
    paletted = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    paletted[0].save(
        out,
        save_all=True,
        append_images=paletted[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"{len(frames)} frames, {sum(durations) / 1000:.1f} s, {out.stat().st_size:,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("venv_bin", type=Path)
    rec.add_argument("out", type=Path)
    ren = sub.add_parser("render")
    ren.add_argument("cast", type=Path)
    ren.add_argument("out", type=Path)
    ren.add_argument("--font", default="/System/Library/Fonts/Menlo.ttc")
    args = parser.parse_args()
    if args.step == "record":
        record(args.venv_bin, args.out)
    else:
        render(args.cast, args.out, args.font)


if __name__ == "__main__":
    main()
