"""Builds xseriesrecomp: the runtime (runtime/), the PC host DLL and the xsr front end.

    python build.py                 victory + host + xsr (everything)
    python build.py victory|host|xsr ...
                                    victory = the runtime in runtime/ (build/victory/victory.exe)
                                    host    = xsr_host.dll (presentation and controllers, from tools/port-installer)
                                    xsr     = the front end (build/xsr.exe)
    python build.py --jobs 4        fewer parallel jobs when memory is short
    python build.py --help          this text

Environment:
    XSR_TARGET          cargo target folder (default <repo>/build/target); the steps use folders next to it
    XSR_DEPS            downloaded build dependencies (default next to the target folder)
    XSR_VICTORY_DIAG=1  builds the runtime's diagnostics profile (scripted input, frame capture, debug layer)
    XSR_VICTORY_TABLES  where the BCPack table file is (see docs/SOURCES.md); default <deps>/victory/
    XSR_PORT_INSTALLER  another checkout of port-installer for the host step

The runtime is built on Windows only. On Linux and macOS (not tested) the host DLL is cross-compiled with the
MinGW-w64 compiler and xsr is built for the system itself. Builds only from this repository's sources and pinned
public dependencies; nothing from a game or a console is used or downloaded.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
RUNTIME = REPO / "runtime"
WINDOWS = os.name == "nt"
MINGW = "x86_64-w64-mingw32-gcc"


def target_dir() -> Path:
    return Path(os.environ["XSR_TARGET"]) if os.environ.get("XSR_TARGET") else REPO / "build" / "target"


def deps_dir() -> Path:
    return Path(os.environ.get("XSR_DEPS") or (target_dir().parent / "deps"))


def need_mingw():
    if not shutil.which(MINGW):
        sys.exit(f"{MINGW} was not found: install MinGW-w64 (apt install mingw-w64, dnf install mingw64-gcc, "
                 "pacman -S mingw-w64-gcc, brew install mingw-w64)")


def run(cmd, cwd=None, env=None):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env)
    if r.returncode != 0:
        sys.exit(f"failed ({r.returncode}): {cmd[0]}")


def build_xsr(jobs: int):
    tgt = target_dir().parent / "target-xsr"
    run(["cargo", "build", "--release", "-j", str(jobs)], cwd=REPO, env=dict(os.environ, CARGO_TARGET_DIR=str(tgt)))
    (REPO / "build").mkdir(exist_ok=True)
    name = "xsr.exe" if WINDOWS else "xsr"
    shutil.copy2(tgt / "release" / name, REPO / "build" / name)
    print(f"xsr: {REPO / 'build' / name}")


VICTORY_TABLES = Path("crates") / "victory-formats" / "src" / "bcpack-tables.bin"


def build_victory(jobs: int):
    """runtime/: a Rust loader runtime (its own pinned toolchain, taken by rustup from rust-toolchain.toml)."""
    if not WINDOWS:
        sys.exit("victory: only built on Windows so far")
    tables = RUNTIME / VICTORY_TABLES
    if not tables.is_file():
        # The one file of the runtime this repository does not carry: constant tables of a texture compression
        # format, which the runtime's asset policy says its licence does not cover. The build embeds it, so it
        # has to be supplied: XSR_VICTORY_TABLES, or <deps>/victory/bcpack-tables.bin.
        have = Path(os.environ.get("XSR_VICTORY_TABLES") or (deps_dir() / "victory" / tables.name))
        if not have.is_file():
            sys.exit(f"victory: {tables.name} is not part of this repository (see docs/SOURCES.md). Put the file "
                     f"at {have}, or name it with XSR_VICTORY_TABLES, and build again.")
        shutil.copy2(have, tables)
    diag = os.environ.get("XSR_VICTORY_DIAG") == "1"
    target = target_dir().parent / "target-victory"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    run(["cargo", "build", "-p", "victory", "-j", str(jobs),
         *(["--profile", "diag", "--features", "diagnostics"] if diag else ["--release"])], cwd=RUNTIME, env=env)
    out = REPO / "build" / "victory"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target / ("diag" if diag else "release") / "victory.exe", out / "victory.exe")
    print(f"victory: {out / 'victory.exe'}{' (diagnostics)' if diag else ''}")


# SDL3 (zlib licence) and the community controller database, the same pinned files port_input uses elsewhere.
SDL_ZIP = ("https://github.com/libsdl-org/SDL/releases/download/release-3.2.26/SDL3-3.2.26-win32-x64.zip",
           "866bd702f16cc767420ed401e8c5663679833a0de56892f03e4ef3e9c0a5a333")
PAD_DB = ("https://raw.githubusercontent.com/mdqinc/SDL_GameControllerDB/22a98f6339abf4b6ca6cb061443a70e4f7ab252d/gamecontrollerdb.txt",
          "0f17831b6a9e0e9fc2f52bf8ab1bef1d30ffd307d966c2118e556db345ea7e96")


def fetch(url: str, sha256: str, dest: Path) -> Path:
    import hashlib
    import urllib.request
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "build"}), timeout=120).read()
        if hashlib.sha256(data).hexdigest() != sha256:
            sys.exit(f"{url}: unexpected contents (hash differs from the pinned one)")
        dest.write_bytes(data)
    return dest


def port_installer() -> Path:
    for d in (os.environ.get("XSR_PORT_INSTALLER"), REPO / "tools" / "port-installer", REPO.parent / "port-installer"):
        if d and (Path(d) / "gfx" / "port_gfx.c").is_file():
            return Path(d)
    sys.exit("port-installer is missing: git submodule update --init tools/port-installer")


def vcvars() -> Path:
    roots = [Path(os.environ.get(v, "")) / "Microsoft Visual Studio" for v in ("ProgramFiles(x86)", "ProgramFiles")]
    for root in roots:
        for f in sorted(root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"), reverse=True):
            return f
    sys.exit("the MSVC build tools (vcvars64.bat) were not found")


def build_host(jobs: int):
    """xsr_host.dll: port_gfx + port_input from port-installer with host/xsr_host.c, and what it loads."""
    pi = port_installer()
    work = target_dir().parent / "host"
    work.mkdir(parents=True, exist_ok=True)
    out = REPO / "build" / "host"
    out.mkdir(parents=True, exist_ok=True)
    inc = [pi / "gfx", pi / "gfx" / "third_party", pi / "input"]
    src = [REPO / "host" / "xsr_host.c", pi / "gfx" / "port_gfx.c", pi / "input" / "port_input.c"]
    if WINDOWS:
        flags = " ".join(f'/I "{i}"' for i in inc) + " " + " ".join(f'"{f}"' for f in src)
        cl = f'cl /nologo /O2 /W3 /LD /MT /D_CRT_SECURE_NO_WARNINGS {flags} /Fe:xsr_host.dll user32.lib advapi32.lib'
        bat = work / "build_host.cmd"
        bat.write_text(f'@echo off\r\ncall "{vcvars()}" >nul\r\ncd /d "{work}"\r\n{cl}\r\n', encoding="utf-8", newline="")
        run(["cmd", "/C", str(bat)])
    else:
        # The same DLL for Wine, with the MinGW-w64 compiler (nothing of it is needed at run time).
        need_mingw()
        run([MINGW, "-O2", "-shared", "-static-libgcc", "-o", work / "xsr_host.dll", *[f"-I{i}" for i in inc], *src,
             "-luser32", "-ladvapi32", "-lgdi32"])
    if work.resolve() != out.resolve():   # with the default XSR_TARGET both are <repo>/build/host
        shutil.copy2(work / "xsr_host.dll", out / "xsr_host.dll")
    deps = deps_dir() / "host"
    try:
        import zipfile
        z = fetch(*SDL_ZIP, deps / "SDL3.zip")
        with zipfile.ZipFile(z) as f:
            (out / "SDL3.dll").write_bytes(f.read("SDL3.dll"))
            (out / "SDL3-LICENSE.txt").write_bytes(f.read("LICENSE.txt"))
        shutil.copy2(fetch(*PAD_DB, deps / "gamecontrollerdb.txt"), out / "gamecontrollerdb.txt")
    except OSError as e:
        print(f"host: SDL3 was not fetched ({e}); controllers then go through the title's own input only")
    print(f"host: {', '.join(sorted(f.name for f in out.iterdir()))} in {out}")


STEPS = {"victory": build_victory, "host": build_host, "xsr": build_xsr}


def main():
    args = sys.argv[1:]
    if any(a in ("-h", "--help", "help") for a in args):
        print(__doc__)
        return
    jobs = max(1, (os.cpu_count() or 4) // 2)
    if "--jobs" in args:
        i = args.index("--jobs")
        jobs = int(args[i + 1])
        del args[i : i + 2]
    if not args or args == ["all"]:
        args = list(STEPS)
    for a in args:
        if a not in STEPS:
            sys.exit(f"unknown step {a}; choose from {', '.join(STEPS)} or all (--help)")
    for a in args:
        print(f"== {a}", flush=True)
        STEPS[a](jobs)


if __name__ == "__main__":
    main()
