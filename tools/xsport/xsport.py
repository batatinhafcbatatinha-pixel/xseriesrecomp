"""xsport: what the launcher (port-installer) runs for a game of this repository.

    python xsport.py build --port <folder>    builds the runtime and xsr when they are not built yet, checks the
                                              dump and writes the plan (nothing of the dump is changed)
    python xsport.py play  --port <folder>    starts the game on the runtime with the player's settings
    python xsport.py env   --port <folder>    prints the variables the settings turn into

<folder> is the game folder the launcher made (.local/ports/<id>): game_files (the dump, or a link to it),
pc-settings.ini (the launcher's settings page, see launcher.json), optional env.txt (NAME=VALUE lines, per game;
the runtime's VICTORY_* switches go there, docs/RUNTIME-SWITCHES.md).

Files the player provides (NVIDIA's Streamline and DLSS files, ReShade with DLSS5-Feeder) are found by the launcher
(launcher.json "requires_files") and their folders written to the ini (dlss_dir, framegen_dir, dlss5_dir). Each is
checked again here: a setting whose files are missing is left out with a line in the log.

The runtime reads the dump in place; its cache and data folders are under build/run/victory.
Linux and macOS (not tested): the game and the runtime are Windows programs, so they run in Wine (XSR_WINE names
another one, for example a Proton's; the prefix is .local/wine unless WINEPREFIX is set).
"""
import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WINDOWS = os.name == 'nt'
TOOLS = REPO / '.local' / 'tools'
# launcher.json "console": the console model the title sees.
CONSOLE = {0: 'series-x', 1: 'series-s'}
# launcher.json "upscaler": 0 the title's own path (nothing set), 1 the title's own FidelityFX (FSR) upscaler, 2 DLSS.
UPSCALER = {0: 'game', 1: 'fsr', 2: 'dlss'}
# "dlss_mode" and "dlss_preset": VICTORY_DLSS_MODE and VICTORY_DLSS_PRESET.
DLSS_MODE = {0: 'dlaa', 1: 'quality', 2: 'balanced', 3: 'performance', 4: 'ultraperformance'}
DLSS_PRESET = {0: 'default', 1: 'j', 2: 'k', 3: 'l', 4: 'm', 5: 'e', 6: 'f'}
# "framegen_x": frames shown for each one rendered (the runtime takes 2 to 6, at most what the card reports).
FRAMEGEN_X = (2, 3, 4, 5, 6)
# The files each option needs, as launcher.json's requires_files lists them ("a|b": either name).
DLSS_FILES = ['sl.interposer.dll', 'sl.common.dll', 'sl.dlss.dll', 'nvngx_dlss.dll']
FRAMEGEN_FILES = ['sl.interposer.dll', 'sl.common.dll', 'sl.dlss_g.dll', 'nvngx_dlssg.dll']
DLSS5_FILES = ['ReShade64.dll|dxgi.dll', 'dlss5-feed.addon64']
# A frame generation mod beside the Streamline files, loaded by the runtime (VICTORY_MFG_UNLOCKER_DLL).
MFG_NAMES = ['MFGUnlocker.dll', 'version.dll']
DLSS5_MARKER = 'dlss5-files.txt'
# Quick settings (launcher.json "Display" and "Controls"); 0 or the item's default sets nothing (the runtime as it is).
# "frame_cap": VICTORY_FRAME_INTERVAL_MS, our frame clock with the title's own rate patched to match
# (victory-gpu frame.rs, victory-loader frame_rate.rs); 1 ms is the "no cap" of the runtime's F1 menu (1000 a second).
FRAME_CAP = {0: None, 1: '16.667', 2: '8.333', 3: '1'}
# "overlay": 1 (default) the frames-a-second line at the top; 0 none (VICTORY_FPS_LINE=0); 2 the stats panel (VICTORY_PANEL=1).
OVERLAY = {0: {'VICTORY_FPS_LINE': '0'}, 1: {}, 2: {'VICTORY_PANEL': '1'}}
# "fullscreen" and "mouse_capture": on is =1 (victory-hle lifecycle.rs reads exactly "1").
SWITCHES = {'fullscreen': 'VICTORY_FULLSCREEN', 'mouse_capture': 'VICTORY_MOUSE_CAPTURE'}
# "input": what the host DLL (build/host/xsr_host.dll, beside victory.exe at play) reads, as XSR_INPUT. 0: none, the
# runtime's own XInput / HID pads and its keyboard pad (no XSR_INPUT). Default 2, as the launcher had before.
INPUT = {0: None, 1: 'pads', 2: 'all', 3: 'kbm'}
INPUT_DEFAULT = 2
# "volume": percent, VICTORY_VOLUME when below 100 (victory-hle audio_out.rs: the mastering voice and WASAPI samples).
VOLUMES = (100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0)
# What goes beside victory.exe from build/host (build.py host): the DLL, SDL3 and the controller database.
HOST_FILES = ['xsr_host.dll', 'SDL3.dll', 'gamecontrollerdb.txt', 'SDL3-LICENSE.txt']


def log(text):
    print(text, flush=True)


def read_settings(port):
    values = {}
    ini = port / 'pc-settings.ini'
    if ini.is_file():
        for line in ini.read_text(encoding='utf-8', errors='replace').splitlines():
            line = line.strip()
            if not line or line[0] in '#;[' or '=' not in line:
                continue
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip()
    return values


def number(values, key, default):
    try:
        return int(values.get(key, default))
    except ValueError:
        return default


def has_files(folder, names):
    """Every name (or one of "a|b") is a file in folder."""
    if not folder:
        return False
    d = Path(folder)
    return d.is_dir() and all(any((d / n.strip()).is_file() for n in entry.split('|')) for entry in names)


def settings_env(port, notes=None):
    """The variables for the player's settings (launcher.json "groups"). Why a setting was left out goes to notes."""
    notes = [] if notes is None else notes
    v = read_settings(port)
    env = {}
    console = CONSOLE.get(number(v, 'console', 0))
    if console and console != 'series-x':
        env['XSR_VICTORY_ARGS'] = f'--console {console}'

    upscaler = UPSCALER.get(number(v, 'upscaler', 0), 'game')
    dlss_dir, fg_dir = v.get('dlss_dir', ''), v.get('framegen_dir', '')
    dlss = upscaler == 'dlss' and has_files(dlss_dir, DLSS_FILES)
    if upscaler == 'dlss' and not dlss:
        notes.append('DLSS: the NVIDIA files were not found (select their folder in the launcher); '
                     "the game's own upscaling is used.")
    if dlss:
        env['VICTORY_DLSS'] = '1'
        env['VICTORY_STREAMLINE_DIR'] = str(Path(dlss_dir))
        mode = DLSS_MODE.get(number(v, 'dlss_mode', 1), 'quality')
        if mode != 'quality':
            env['VICTORY_DLSS_MODE'] = mode
        preset = DLSS_PRESET.get(number(v, 'dlss_preset', 0), 'default')
        if preset != 'default':
            env['VICTORY_DLSS_PRESET'] = preset
    elif upscaler == 'fsr':
        env['VICTORY_FSR_PATH'] = '1'

    if number(v, 'framegen', 0) == 1:
        if not has_files(fg_dir, FRAMEGEN_FILES):
            notes.append('Frame generation: the NVIDIA files were not found (select their folder in the launcher); '
                         'it stays off.')
        elif dlss and not has_files(fg_dir, DLSS_FILES) and not has_files(dlss_dir, FRAMEGEN_FILES):
            # The runtime loads one Streamline folder for both.
            notes.append('Frame generation: the DLSS files and the frame generation files are in different folders; '
                         'put them in one (a Streamline SDK bin/x64 has both). Frame generation stays off.')
        else:
            if not dlss or has_files(fg_dir, DLSS_FILES):
                env['VICTORY_STREAMLINE_DIR'] = str(Path(fg_dir))
            x = number(v, 'framegen_x', 2)
            env['VICTORY_FRAMEGEN'] = '1'
            env['VICTORY_FRAMEGEN_X'] = str(x if x in FRAMEGEN_X else 2)
            env['VICTORY_THIN'] = '1'   # frame generation needs the line of submissions
            here = Path(env['VICTORY_STREAMLINE_DIR'])
            mod = next((here / n for n in MFG_NAMES if (here / n).is_file()), None)
            if mod:
                env['VICTORY_MFG_UNLOCKER_DLL'] = str(mod)

    if number(v, 'dlss5', 0) == 1 and not has_files(v.get('dlss5_dir', ''), DLSS5_FILES):
        notes.append('DLSS 5: ReShade and DLSS5-Feeder were not found (select their folder in the launcher); not used.')

    cap = FRAME_CAP.get(number(v, 'frame_cap', 0))
    if cap:
        env['VICTORY_FRAME_INTERVAL_MS'] = cap
    env.update(OVERLAY.get(number(v, 'overlay', 1), {}))
    for key, var in SWITCHES.items():
        if number(v, key, 0) == 1:
            env[var] = '1'
    volume = number(v, 'volume', 100)
    if volume in VOLUMES and volume < 100:
        env['VICTORY_VOLUME'] = str(volume)
    return env


def input_env(port):
    """The host DLL's variables: what it reads for controllers (launcher.json "input") and where the launcher's
    Controllers page wrote input.ini ([input], [audio], [asio]): the port folder."""
    env = {'PORT_INPUT_GAME_DIR': str(port)}
    mode = INPUT.get(number(read_settings(port), 'input', INPUT_DEFAULT), INPUT[INPUT_DEFAULT])
    if mode:
        env['XSR_INPUT'] = mode
    return env


def host_dir():
    return REPO / 'build' / 'host'


def stage_host(folder, source=None):
    """Copies the host DLL, SDL3 and the controller database beside the runtime (folder) when they were built and
    differ from what is there. True when xsr_host.dll is there afterwards."""
    source = host_dir() if source is None else source
    for name in HOST_FILES:
        src, dst = source / name, folder / name
        if not src.is_file():
            continue
        try:
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size or dst.read_bytes() != src.read_bytes():
                shutil.copy2(src, dst)
        except OSError as e:
            log(f'{name} could not be placed beside the runtime ({e}).')
    return (folder / 'xsr_host.dll').is_file()


def dlss5_source(port):
    """The folder with ReShade and DLSS5-Feeder while the DLSS 5 option is on and they are there, else None."""
    v = read_settings(port)
    folder = v.get('dlss5_dir', '')
    return Path(folder) if number(v, 'dlss5', 0) == 1 and has_files(folder, DLSS5_FILES) else None


def dlss5_files(source):
    """What goes beside the runtime from the player's folder: relative source path -> relative target path. ReShade
    becomes dxgi.dll (Windows loads it from the program's folder); the add-ons, NVIDIA's neural runtime, ReShade's
    ini and its shaders keep their names."""
    files = {}
    reshade = 'ReShade64.dll' if (source / 'ReShade64.dll').is_file() else 'dxgi.dll'
    files[reshade] = 'dxgi.dll'
    for f in sorted(source.iterdir()):
        name = f.name.lower()
        if f.is_file() and (f.suffix.lower() == '.addon64' or name.startswith('nvngx_dlssnr') or name == 'reshade.ini'):
            files[f.name] = f.name
    if (source / 'reshade-shaders').is_dir():
        for f in sorted((source / 'reshade-shaders').rglob('*')):
            if f.is_file():
                rel = f.relative_to(source).as_posix()
                files[rel] = rel
    elif (source / 'DLSS5_Feed.fx').is_file():
        files['DLSS5_Feed.fx'] = 'reshade-shaders/Shaders/DLSS5_Feed.fx'
    return files


def stage_dlss5(folder, source):
    """Places the DLSS 5 files beside the runtime (folder) from source, or with source None takes away what an
    earlier start placed (listed in dlss5-files.txt there). Never over a file it did not place. True when placed."""
    marker = folder / DLSS5_MARKER
    try:
        if marker.is_file():
            for rel in marker.read_text(encoding='utf-8').splitlines():
                target = folder / rel
                if rel and target.is_file():
                    target.unlink()
            marker.unlink()
        if source is None:
            return False
        placed = []
        try:
            for rel, to in dlss5_files(source).items():
                target = folder / to
                if target.exists():
                    log(f'DLSS 5: {target} is already there and not ours; left as it is.')
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / rel, target)
                placed.append(to)
        finally:
            if placed:
                marker.write_text('\n'.join(placed) + '\n', encoding='utf-8')
        if placed:
            log(f'DLSS 5: ReShade and DLSS5-Feeder placed beside the runtime from {source}.')
        return bool(placed)
    except OSError as e:
        log(f'DLSS 5: the files could not be placed ({e}); not used.')
        return False


def cargo_env():
    """An environment where cargo runs: the system's Rust, else one installed under .local/tools/rust."""
    env = dict(os.environ)
    if shutil.which('cargo'):
        return env
    home = TOOLS / 'rust'
    env['RUSTUP_HOME'] = str(home / 'rustup')
    env['CARGO_HOME'] = str(home / 'cargo')
    env['PATH'] = str(home / 'cargo' / 'bin') + os.pathsep + env.get('PATH', '')
    if not (home / 'cargo' / 'bin' / ('cargo.exe' if WINDOWS else 'cargo')).is_file():
        log('Installing Rust (rustup, from rust-lang.org) under .local/tools/rust ...')
        home.mkdir(parents=True, exist_ok=True)
        init = home / ('rustup-init.exe' if WINDOWS else 'rustup-init.sh')
        with urllib.request.urlopen('https://win.rustup.rs/x86_64' if WINDOWS else 'https://sh.rustup.rs', timeout=120) as r:
            init.write_bytes(r.read())
        start = [str(init)] if WINDOWS else ['sh', str(init)]
        code = subprocess.run([*start, '-y', '--profile', 'minimal', '--no-modify-path'], env=env).returncode
        init.unlink(missing_ok=True)
        if code != 0:
            raise SystemExit('Rust could not be installed; install it from https://rustup.rs and try again.')
    return env


def xsr_exe():
    return REPO / 'build' / ('xsr.exe' if WINDOWS else 'xsr')


def runtime_exe():
    return REPO / 'build' / 'victory' / 'victory.exe'


def wine_env(env):
    """Linux / macOS: what Wine needs added to the game's variables. Stops when there is no Wine."""
    wine = env.get('XSR_WINE') or shutil.which('wine') or shutil.which('wine64')
    if not wine:
        raise SystemExit('Wine was not found. Install it (Linux: the wine package of your distribution, or set '
                         'XSR_WINE to the wine of a Proton; macOS: CrossOver, the Game Porting Toolkit or '
                         'brew install --cask wine-stable) and start the game again.')
    env['XSR_WINE'] = wine
    prefix = Path(env.get('WINEPREFIX') or (REPO / '.local' / 'wine'))
    prefix.mkdir(parents=True, exist_ok=True)
    env['WINEPREFIX'] = str(prefix)
    env.setdefault('WINEDEBUG', '-all')


def ensure_built():
    steps = []
    if not runtime_exe().is_file() and not os.environ.get('XSPORT_NO_RUNTIME_BUILD'):   # the tests skip the long build
        steps.append('victory')
    if not xsr_exe().is_file():
        steps.append('xsr')
    if steps:
        log('Building (' + ', '.join(steps) + '): the first time takes a while ...')
        code = subprocess.run([sys.executable, str(REPO / 'build.py'), *steps], cwd=REPO, env=cargo_env()).returncode
        if code != 0:
            raise SystemExit('The build failed (see the lines above).')
    if WINDOWS and not (host_dir() / 'xsr_host.dll').is_file() and not os.environ.get('XSPORT_NO_RUNTIME_BUILD'):
        # Controllers, the sound device and ASIO: the game runs without it, so a failed build only says so.
        log('Building the host DLL (controllers and sound) ...')
        if subprocess.run([sys.executable, str(REPO / 'build.py'), 'host'], cwd=REPO).returncode != 0:
            log('The host DLL was not built: the runtime reads controllers and plays sound its own way.')


def game_dir(port):
    game = port / 'game_files'
    if not game.exists():
        raise SystemExit(f'{game}: not found (game_files must be the dump folder that holds MicrosoftGame.config)')
    return game.resolve()


def run_dir(port):
    return port / 'build' / 'run'


def build(port):
    ensure_built()
    game = game_dir(port)
    log('Checking the dump ...')
    subprocess.run([str(xsr_exe()), 'inspect', str(game)], cwd=REPO)
    code = subprocess.run([str(xsr_exe()), 'run', str(game), '--run-dir', str(run_dir(port)), '--plan-only'], cwd=REPO).returncode
    if code == 3:
        raise SystemExit('This dump has no executable (an incomplete dump): there is nothing to start yet.')
    if code != 0 or not (run_dir(port) / '.xsr' / 'plan.json').is_file():
        raise SystemExit(f'The plan was not written (xsr ended with {code}).')
    log('Ready.')
    return 0


def play(port):
    if not xsr_exe().is_file() or not (run_dir(port) / '.xsr' / 'plan.json').is_file():
        raise SystemExit('Not prepared yet: install the game in the launcher first.')
    ensure_built()
    env = dict(os.environ)
    notes = []
    env.update(settings_env(port, notes))
    env.update(input_env(port))
    for line in notes:
        log(line)
    dlss5 = stage_dlss5(runtime_exe().parent, dlss5_source(port))
    if not stage_host(runtime_exe().parent) and env.get('XSR_INPUT'):
        log('Controllers: the host DLL is not built (python build.py host); the runtime reads them its own way.')
    if not WINDOWS:
        wine_env(env)
        if dlss5:
            # ReShade is the dxgi.dll beside the runtime: Wine must load it before its own.
            old = env.get('WINEDLLOVERRIDES')
            env['WINEDLLOVERRIDES'] = 'dxgi=n,b' + (';' + old if old else '')
    extra = port / 'env.txt'
    if extra.is_file():
        for line in extra.read_text(encoding='utf-8', errors='replace').splitlines():
            line = line.strip()
            if line and line[0] not in '#;' and '=' in line:
                key, value = line.split('=', 1)
                env.setdefault(key.strip(), value.strip())
    log_file = port / 'build' / 'game-log.txt'
    cmd = [str(xsr_exe()), 'run', str(game_dir(port)), '--run-dir', str(run_dir(port))]
    with open(log_file, 'w', encoding='utf-8', errors='replace') as f:
        code = subprocess.run(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        tail = log_file.read_text(encoding='utf-8', errors='replace').splitlines()
        print('\n'.join(tail[-15:]))
        print(f'(log: {log_file})')
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['build', 'play', 'env'])
    parser.add_argument('--port', required=True, help='the game folder made by the launcher')
    args = parser.parse_args()
    port = Path(args.port).resolve()
    if args.command == 'build':
        return build(port)
    if args.command == 'env':
        notes = []
        for key, value in sorted({**settings_env(port, notes), **input_env(port)}.items()):
            print(f'{key}={value}')
        for line in notes:
            print(line, file=sys.stderr)
        return 0
    return play(port)


if __name__ == '__main__':
    sys.exit(main())
