"""Records a player's controller during a run of the victory runtime, and replays a recording later.

    python tools/padtape.py record <game folder> [-- more xsr arguments]
    python tools/padtape.py replay <game folder> [recording.jsonl] [-- more xsr arguments]
    python tools/padtape.py show   [recording.jsonl]

record: the game starts through `xsr run --runtime victory` and reads the real controllers as always; the runtime
itself polls the four XInput slots about 120 times a second and writes every change (buttons, triggers, sticks,
a pad arriving or leaving) with the seconds since the title first read its input, one JSON object per line, to
<folder>/rec-<date>-<time>.jsonl. The file is complete when the game exits (each line is flushed as written).
replay: the same run, with the title given what the recording holds at the same seconds; nobody has to hold the
controller. Without a file name the newest recording is used.

The folder is XSR_INPUT_DIR, else D:\\xseries\\input when there is a D: drive, else <repository>/.local/input.
Both need the runtime's diagnostics build: `set XSR_VICTORY_DIAG=1` then `python build.py victory`.
Replay follows the clock, not the screen: a run that loads slower than the recorded one drifts.
"""
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def folder() -> Path:
    if os.environ.get("XSR_INPUT_DIR"):
        return Path(os.environ["XSR_INPUT_DIR"])
    return Path(r"D:\xseries\input") if os.name == "nt" and Path("D:/").exists() else REPO / ".local" / "input"


def newest() -> Path:
    files = sorted(folder().glob("rec-*.jsonl"), key=lambda f: f.stat().st_mtime)
    if not files:
        sys.exit(f"no recording in {folder()}")
    return files[-1]


def show(path: Path):
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    presses = sum(1 for a, b in zip(events, events[1:]) if b["slot"] == a["slot"] and b["buttons"] & ~a["buttons"])
    last = events[-1]["t"] if events else 0.0
    print(f"{path}: {len(events)} changes over {last:.1f} s, slots {sorted({e['slot'] for e in events})}, "
          f"about {presses} button presses")


def run(mode: str, args: list[str]) -> int:
    extra = []
    if "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1:]
    if not args:
        sys.exit(__doc__)
    game = args[0]
    env = dict(os.environ)
    if mode == "record":
        folder().mkdir(parents=True, exist_ok=True)
        tape = folder() / f"rec-{datetime.datetime.now():%Y%m%d-%H%M%S}.jsonl"
        env["VICTORY_PAD_RECORD"] = str(tape)
        env.pop("VICTORY_PAD_REPLAY", None)
        env.pop("VICTORY_KEYS", None)
    else:
        tape = Path(args[1]) if len(args) > 1 else newest()
        if not tape.is_file():
            sys.exit(f"{tape}: not found")
        env["VICTORY_PAD_REPLAY"] = str(tape)
        env.pop("VICTORY_PAD_RECORD", None)
    xsr = REPO / "build" / ("xsr.exe" if os.name == "nt" else "xsr")
    print(f"{mode}: {tape}", flush=True)
    code = subprocess.run([str(xsr), "run", game, "--runtime", "victory", *extra], env=env).returncode
    if tape.is_file():
        show(tape)
    elif mode == "record":
        print("nothing was recorded: is the runtime the diagnostics build (XSR_VICTORY_DIAG=1 python build.py victory)?")
    return code


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("record", "replay", "show"):
        sys.exit(__doc__)
    if a[0] == "show":
        show(Path(a[1]) if len(a) > 1 else newest())
        return
    sys.exit(run(a[0], a[1:]))


if __name__ == "__main__":
    main()
