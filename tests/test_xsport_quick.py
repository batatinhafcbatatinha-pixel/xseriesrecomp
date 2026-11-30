"""The launcher's quick settings (frame cap, overlay, fullscreen, mouse capture, volume) as tools/xsport turns them into the
runtime's variables. No game: only the variables are checked.

    python -m pytest tests/test_xsport_quick.py      (or: python tests/test_xsport_quick.py)
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools' / 'xsport'))
import xsport  # noqa: E402


def env_for(settings):
    with tempfile.TemporaryDirectory() as t:
        port = Path(t)
        (port / 'pc-settings.ini').write_text('[opcoes]\n' + ''.join(f'{k}={v}\n' for k, v in settings.items()),
                                              encoding='utf-8')
        notes = []
        return xsport.settings_env(port, notes)


def items():
    cfg = json.loads((REPO / 'launcher.json').read_text(encoding='utf-8'))
    return {i['key']: i for g in cfg['groups'] for i in g['items']}


def test_defaults_are_todays_runtime():
    # Every item at its launcher default sets nothing: the runtime behaves as without the launcher.
    defaults = {key: item['default'] for key, item in items().items()
                if key in ('frame_cap', 'overlay', 'fullscreen', 'mouse_capture', 'volume')}
    assert len(defaults) == 5
    assert env_for(defaults) == {}
    assert env_for({}) == {}


def test_frame_cap():
    assert env_for({'frame_cap': 1}) == {'VICTORY_FRAME_INTERVAL_MS': '16.667'}
    assert env_for({'frame_cap': 2}) == {'VICTORY_FRAME_INTERVAL_MS': '8.333'}
    assert env_for({'frame_cap': 3}) == {'VICTORY_FRAME_INTERVAL_MS': '1'}
    assert env_for({'frame_cap': 9}) == {}, 'an unknown value leaves the game its own rate'
    assert env_for({'frame_cap': 'x'}) == {}


def test_overlay():
    assert env_for({'overlay': 0}) == {'VICTORY_FPS_LINE': '0'}
    assert env_for({'overlay': 1}) == {}
    assert env_for({'overlay': 2}) == {'VICTORY_PANEL': '1'}


def test_switches():
    assert env_for({'fullscreen': 1}) == {'VICTORY_FULLSCREEN': '1'}
    assert env_for({'mouse_capture': 1}) == {'VICTORY_MOUSE_CAPTURE': '1'}
    assert env_for({'fullscreen': 0, 'mouse_capture': 0}) == {}


def test_volume():
    assert env_for({'volume': 100}) == {}
    assert env_for({'volume': 50}) == {'VICTORY_VOLUME': '50'}
    assert env_for({'volume': 0}) == {'VICTORY_VOLUME': '0'}, 'muted'
    assert env_for({'volume': 55}) == {}, 'a value the launcher does not offer is full volume'


def test_launcher_json_agrees_with_xsport():
    it = items()
    values = lambda key: sorted(c['v'] for c in it[key]['choices'])  # noqa: E731
    assert values('frame_cap') == sorted(xsport.FRAME_CAP)
    assert values('overlay') == sorted(xsport.OVERLAY)
    assert values('volume') == sorted(xsport.VOLUMES) and it['volume']['default'] == 100
    for key in xsport.SWITCHES:
        assert values(key) == [0, 1]
    for item in it.values():
        assert item['default'] in [c['v'] for c in item['choices']], item['key']
        assert item.get('pt') and item.get('en') and item.get('help_pt') and item.get('help_en'), item['key']
    assert len(it) == sum(len(g['items']) for g in json.loads((REPO / 'launcher.json').read_text(encoding='utf-8'))['groups']), \
        'setting keys are unique'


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
