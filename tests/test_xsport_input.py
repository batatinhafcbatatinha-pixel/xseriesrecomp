"""The launcher's Input setting and the host DLL beside the runtime, as tools/xsport makes them. No game, no DLL: the
files are empty stand-ins.

    python -m pytest tests/test_xsport_input.py      (or: python tests/test_xsport_input.py)
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools' / 'xsport'))
import xsport  # noqa: E402


def input_env(settings):
    with tempfile.TemporaryDirectory() as t:
        port = Path(t)
        (port / 'pc-settings.ini').write_text('[opcoes]\n' + ''.join(f'{k}={v}\n' for k, v in settings.items()),
                                              encoding='utf-8')
        env = xsport.input_env(port)
        assert env.pop('PORT_INPUT_GAME_DIR') == str(port), 'the launcher writes input.ini in the port folder'
        return env


def test_input_modes():
    assert input_env({}) == {'XSR_INPUT': 'all'}, 'every controller + keyboard and mouse by default'
    assert input_env({'input': 2}) == {'XSR_INPUT': 'all'}
    assert input_env({'input': 1}) == {'XSR_INPUT': 'pads'}
    assert input_env({'input': 3}) == {'XSR_INPUT': 'kbm'}
    assert input_env({'input': 0}) == {}, "Windows' own XInput: the runtime's own path, no DLL input"
    assert input_env({'input': 7}) == {'XSR_INPUT': 'all'}, 'an unknown value is the default'


def test_launcher_json_agrees_with_xsport():
    cfg = json.loads((REPO / 'launcher.json').read_text(encoding='utf-8'))
    items = {i['key']: i for g in cfg['groups'] for i in g['items']}
    assert sorted(c['v'] for c in items['input']['choices']) == sorted(xsport.INPUT)
    assert items['input']['default'] == xsport.INPUT_DEFAULT


def test_host_files_go_beside_the_runtime():
    with tempfile.TemporaryDirectory() as t:
        host = Path(t) / 'host'
        runtime = Path(t) / 'victory'
        host.mkdir()
        runtime.mkdir()
        assert not xsport.stage_host(runtime, host), 'nothing built: nothing placed'
        for name in xsport.HOST_FILES:
            (host / name).write_bytes(name.encode())
        assert xsport.stage_host(runtime, host)
        assert {p.name for p in runtime.iterdir()} == set(xsport.HOST_FILES)
        # A newer build replaces the copy; the same one is left alone.
        (host / 'xsr_host.dll').write_bytes(b'newer build')
        before = (runtime / 'SDL3.dll').stat().st_mtime_ns
        assert xsport.stage_host(runtime, host)
        assert (runtime / 'xsr_host.dll').read_bytes() == b'newer build'
        assert (runtime / 'SDL3.dll').stat().st_mtime_ns == before


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('PASS', name)
            except AssertionError as e:
                failed += 1
                print('FAIL', name, e)
    print('all passed' if not failed else f'{failed} FAILED')
    sys.exit(1 if failed else 0)
