"""xsport: what the launcher (port-installer) runs for a game of this repository.

    python xsport.py build --port <folder>    builds the runtime and xsr when they are not built yet, checks the
                                              dump and writes the plan (nothing of the dump is changed)
    python xsport.py play  --port <folder>    starts the game on the runtime with the player's settings
    python xsport.py env   --port <folder>    prints the variables the settings turn into

<folder> is the game folder the launcher made (.local/ports/<id>): game_files (the dump, or a link to it),
pc-settings.ini (the launcher's settings page, see launcher.json), optional env.txt (NAME=VALUE lines, per game;
the runtime's VICTORY_* switches go there, docs/RUNTIME-SWITCHES.md).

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


def settings_env(port):
    """The variables for the player's settings (launcher.json "groups")."""
    v = read_settings(port)
    env = {}
    console = CONSOLE.get(number(v, 'console', 0))
    if console and console != 'series-x':
        env['XSR_VICTORY_ARGS'] = f'--console {console}'
    return env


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
    env.update(settings_env(port))
    if not WINDOWS:
        wine_env(env)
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
        for key, value in sorted(settings_env(port).items()):
            print(f'{key}={value}')
        return 0
    return play(port)


if __name__ == '__main__':
    sys.exit(main())
