"""Checks the PC side without a game: the keyboard-and-mouse pad of xsr_host.dll and the variables
tools/xsport makes from the launcher's settings.

    python tests/pc_options.py        (after python build.py host)
"""
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
failed = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what)
    if not ok:
        failed.append(what)


class Pad(ctypes.Structure):
    _fields_ = [('connected', ctypes.c_int), ('buttons', ctypes.c_uint), ('lx', ctypes.c_float), ('ly', ctypes.c_float),
                ('rx', ctypes.c_float), ('ry', ctypes.c_float), ('lt', ctypes.c_float), ('rt', ctypes.c_float)]


A, B, START, UP, LT, RT = 1 << 0, 1 << 1, 1 << 7, 1 << 10, 1 << 15, 1 << 16


def host_tests():
    dll = REPO / 'build' / 'host' / 'xsr_host.dll'
    if not dll.is_file():
        check(False, f'{dll} is built (python build.py host)')
        return
    h = ctypes.CDLL(str(dll))
    h.xsr_input_simulate.argtypes = [ctypes.c_char_p, ctypes.c_long, ctypes.c_long, ctypes.c_float, ctypes.POINTER(Pad)]
    h.xsr_key_code.argtypes = [ctypes.c_char_p]

    def pad(keys, dx=0, dy=0, dt=4.0):
        p = Pad()
        h.xsr_input_simulate(keys.encode(), dx, dy, dt, ctypes.byref(p))
        return p

    p = pad('forward')
    check(p.connected == 1 and p.ly == -1.0 and p.lx == 0.0, 'kbm: forward is the left stick up')
    p = pad('forward,strafe_right')
    check(abs(p.lx - 0.7071) < 0.001 and abs(p.ly + 0.7071) < 0.001, 'kbm: a diagonal keeps the stick on the circle')
    p = pad('forward,back')
    check(p.ly == 0.0, 'kbm: opposite keys cancel')
    p = pad('a,menu,up,rt')
    check(p.buttons == A | START | UP | RT and p.rt == 1.0 and p.lt == 0.0, 'kbm: buttons and a trigger')
    p = pad('lt,b')
    check(p.buttons == B | LT and p.lt == 1.0, 'kbm: the other trigger')
    p = pad('', dx=0, dy=0)
    check(p.rx == 0.0 and p.ry == 0.0 and p.buttons == 0, 'kbm: nothing held, mouse still: a centred pad')
    slow, fast = pad('', dx=2), pad('', dx=40)
    check(0.0 < slow.rx < fast.rx <= 1.0, 'kbm: a faster mouse deflects the right stick more, up to its end')
    p = pad('', dx=-400, dy=400)
    check(p.rx == -1.0 and p.ry == 1.0, 'kbm: the stick never passes its end')
    codes = {b'w': 0x57, b'7': 0x37, b'space': 0x20, b'f10': 0x79, b'mouse2': 0x02, b'none': 0, b'nonsense': -1}
    check(all(h.xsr_key_code(k) == v for k, v in codes.items()), 'kbm: key names')
    for name in ('xsr_gfx_open', 'xsr_gfx_present', 'xsr_gfx_close', 'xsr_gfx_info', 'xsr_input_start', 'xsr_input_poll',
                 'xsr_input_rumble', 'xsr_input_pause'):
        check(hasattr(h, name), f'xsr_host.dll exports {name}')
    for f in ('SDL3.dll', 'gamecontrollerdb.txt'):
        check((dll.parent / f).is_file(), f'{f} is next to xsr_host.dll')
    for name in ('xsr_audio_output', 'xsr_audio_endpoint', 'xsr_asio_start', 'xsr_asio_has', 'xsr_asio_write_s16',
                 'xsr_asio_stop'):
        check(hasattr(h, name), f'xsr_host.dll exports {name}')
    # The chosen output, from input.ini in PORT_INPUT_GAME_DIR (the DLL's C library reads its environment when it
    # is loaded, so in a process of its own).
    probe = ('import ctypes, sys; h = ctypes.CDLL(sys.argv[1]); h.xsr_audio_output.restype = ctypes.c_char_p; '
             'h.xsr_audio_endpoint.restype = ctypes.c_void_p; '
             'print(h.xsr_audio_output().decode(), h.xsr_audio_endpoint() is None, h.xsr_asio_start(), h.xsr_asio_has(3), '
             'sep="|")')
    for asio, want in (('', '0|0'), ('[asio]\ndriver = No Such ASIO Driver (Test)\n', '0|0')):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'input.ini').write_text('[audio]\noutput = No Such Speakers (Test)\n' + asio, encoding='utf-8')
            env = dict(__import__('os').environ, PORT_INPUT_GAME_DIR=d, APPDATA=d)
            out = subprocess.run([sys.executable, '-c', probe, str(dll)], env=env, capture_output=True, text=True).stdout.strip()
        check(out == 'No Such Speakers (Test)|True|' + want,
              f'audio: the chosen output is read, one not connected has no endpoint, an ASIO driver that is not there '
              f'does not run ({out!r})')


def env_of(settings):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'pc-settings.ini').write_text('[opcoes]\n' + ''.join(f'{k}={v}\n' for k, v in settings.items()), encoding='utf-8')
        out = subprocess.run([sys.executable, str(REPO / 'tools' / 'xsport' / 'xsport.py'), 'env', '--port', d],
                             capture_output=True, text=True, check=True).stdout
    return dict(line.split('=', 1) for line in out.splitlines() if '=' in line)


def settings_tests():
    cfg = json.loads((REPO / 'launcher.json').read_text(encoding='utf-8'))
    items = [i for g in cfg['groups'] for i in g['items']]
    check(len({i['key'] for i in items}) == len(items), 'launcher.json: setting keys are unique')
    check(all(i['default'] in [c['v'] for c in i['choices']] for i in items), 'launcher.json: every default is one of its choices')
    check(all(i.get('pt') and i.get('en') and i.get('help_pt') and i.get('help_en') for i in items), 'launcher.json: both languages')

    e = env_of({})
    e.pop('PORT_INPUT_GAME_DIR', None)
    check(e == {'XSR_INPUT': 'all'}, 'defaults: Series X, every controller and keyboard and mouse through the host DLL')
    e = env_of({'console': 1})
    check(e.get('XSR_VICTORY_ARGS') == '--console series-s', 'Series S is passed to the runtime')
    sys.path.insert(0, str(REPO / 'tools' / 'xsport'))
    import xsport
    vals = [c['v'] for i in items if i['key'] == 'console' for c in i['choices']]
    check(sorted(vals) == sorted(xsport.CONSOLE), 'launcher.json and xsport agree on console')

if __name__ == '__main__':
    host_tests()
    settings_tests()
    print('all passed' if not failed else f'{len(failed)} FAILED')
    sys.exit(1 if failed else 0)
