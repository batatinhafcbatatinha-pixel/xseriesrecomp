"""End-to-end test of the front end with stand-in titles (no game needed).

    python tests/synthetic_title.py

Builds xsr's example executable, lays it out like a dumped Series package
(MicrosoftGame.config + executable + a data folder), then checks: inspect recognises the
console, run --plan-only writes the plan and the imports left to the runtime and starts
nothing, the launcher's path (tools/xsport build) does the same, and the package is never
modified. Starting a title needs the runtime and a real dump, which no test here has.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
XSR = REPO / "build" / ("xsr.exe" if os.name == "nt" else "xsr")
CONFIG = """<?xml version="1.0" encoding="utf-8"?>
<Game configVersion="1">
  <Identity Name="Xsr.Synthetic" Publisher="CN=xsr" Version="0.0.1.0"/>
  <ExecutableList><Executable Name="bin\\title.exe" TargetDeviceFamily="Scarlett" Id="Game"/></ExecutableList>
  <TitleId>00000000</TitleId>
</Game>
"""


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def xsr(*args):
    r = subprocess.run([str(XSR), *map(str, args)], capture_output=True, text=True, cwd=REPO)
    return r.returncode, r.stdout + r.stderr


def make_title(base: Path, exe: Path) -> Path:
    game = base / "game"
    (game / "bin").mkdir(parents=True)
    (game / "data").mkdir()
    (game / "MicrosoftGame.config").write_text(CONFIG)
    shutil.copy2(exe, game / "bin" / "title.exe")
    (game / "data" / "level.bin").write_bytes(os.urandom(4096))
    return game


def main():
    tgt = Path(os.environ.get("XSR_TARGET") or (REPO / "build" / "target")).parent / "target-xsr"
    subprocess.run(["cargo", "build", "--release", "--examples"], cwd=REPO, check=True, env=dict(os.environ, CARGO_TARGET_DIR=str(tgt)))
    ex = tgt / "release" / "examples"
    fails = 0

    def check(cond, what, out=""):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + what)
        if not cond:
            fails += 1
            print(out)

    with tempfile.TemporaryDirectory(dir=tgt.parent) as td:
        game = make_title(Path(td) / "a", ex / ("synthetic_title.exe" if os.name == "nt" else "synthetic_title"))
        before = tree_hash(game)
        rc, out = xsr("inspect", game)
        check(rc == 0 and "Xbox Series X|S" in out and "d3d12_xs.dll" in out, "inspect: Series title recognised", out)
        run_dir = Path(td) / "run"
        rc, out = xsr("run", game, "--run-dir", run_dir, "--plan-only")
        state = run_dir / ".xsr"
        plan = state / "plan.json"
        check(rc == 0 and plan.exists() and '"runtime": "victory"' in plan.read_text(), "run --plan-only: writes the plan", out)
        missing = state / "missing_imports.txt"
        check(missing.exists() and "d3d12_xs.dll!GetFrameBufferPreserveMemorySizeBytes" in missing.read_text(),
              "run --plan-only: records the imports left to the runtime", out)
        check(not (run_dir / "victory").exists(), "run --plan-only: starts nothing")
        rc, out = xsr("run", game, "--runtime", "other", "--plan-only")
        check(rc != 0 and "only runtime" in out, "run: another runtime name is refused", out)

        # The launcher's path (tools/xsport).
        port = Path(td) / "port"
        shutil.copytree(game, port / "game_files")
        r = subprocess.run([sys.executable, str(REPO / "tools" / "xsport" / "xsport.py"), "build", "--port", str(port)],
                           capture_output=True, text=True, env=dict(os.environ, XSPORT_NO_RUNTIME_BUILD="1"))
        check(r.returncode == 0 and (port / "build" / "run" / ".xsr" / "plan.json").exists(), "xsport build: the plan is written",
              r.stdout + r.stderr)
        check(tree_hash(game) == before, "package folder unchanged")
    print("all passed" if not fails else f"{fails} failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
