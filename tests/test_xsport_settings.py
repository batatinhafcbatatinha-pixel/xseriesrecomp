"""The launcher settings that need the player's own files (upscaler, frame generation, DLSS 5) as tools/xsport turns
them into the runtime's variables, and the DLSS 5 files placed beside the runtime and taken away again. No game, no
GPU: the files are empty stand-ins.

    python -m pytest tests/test_xsport_settings.py      (or: python tests/test_xsport_settings.py)
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools' / 'xsport'))
import xsport  # noqa: E402


def folder_with(root, name, files):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_bytes(b'x')
    return d


def env_for(root, settings):
    port = Path(root) / 'port'
    port.mkdir(exist_ok=True)
    (port / 'pc-settings.ini').write_text(''.join(f'{k}={v}\n' for k, v in settings.items()), encoding='utf-8')
    notes = []
    return xsport.settings_env(port, notes), notes


def test_defaults_set_nothing():
    with tempfile.TemporaryDirectory() as t:
        env, notes = env_for(t, {})
        assert env == {} and notes == []


def test_framegen_with_files():
    with tempfile.TemporaryDirectory() as t:
        sl = folder_with(t, 'sdk/bin/x64', xsport.FRAMEGEN_FILES)
        env, notes = env_for(t, {'framegen': 1, 'framegen_x': 4, 'framegen_dir': sl})
        assert env['VICTORY_FRAMEGEN'] == '1' and env['VICTORY_FRAMEGEN_X'] == '4'
        assert env['VICTORY_STREAMLINE_DIR'] == str(sl) and env['VICTORY_THIN'] == '1'
        assert 'VICTORY_MFG_UNLOCKER_DLL' not in env and 'VICTORY_DLSS' not in env and notes == []
        env, _ = env_for(t, {'framegen': 1, 'framegen_x': 9, 'framegen_dir': sl})
        assert env['VICTORY_FRAMEGEN_X'] == '2', 'a multiplier the runtime does not take falls back to 2'
        (sl / 'version.dll').write_bytes(b'x')
        env, _ = env_for(t, {'framegen': 1, 'framegen_dir': sl})
        assert env['VICTORY_MFG_UNLOCKER_DLL'] == str(sl / 'version.dll'), 'an unlocker in the same folder is passed'


def test_framegen_without_files_is_ignored():
    with tempfile.TemporaryDirectory() as t:
        partial = folder_with(t, 'partial', xsport.FRAMEGEN_FILES[:2])
        for folder in ('', partial, Path(t) / 'gone'):
            env, notes = env_for(t, {'framegen': 1, 'framegen_dir': folder})
            assert env == {} and len(notes) == 1 and 'Frame generation' in notes[0]
        env, notes = env_for(t, {'framegen': 0, 'framegen_dir': partial})
        assert env == {} and notes == [], 'off: nothing said'


def test_upscalers():
    with tempfile.TemporaryDirectory() as t:
        env, _ = env_for(t, {'upscaler': 1})
        assert env == {'VICTORY_FSR_PATH': '1'}
        sl = folder_with(t, 'sl', xsport.DLSS_FILES)
        env, notes = env_for(t, {'upscaler': 2, 'dlss_dir': sl})
        assert env == {'VICTORY_DLSS': '1', 'VICTORY_STREAMLINE_DIR': str(sl)} and notes == [], 'quality and the default model set nothing more'
        env, _ = env_for(t, {'upscaler': 2, 'dlss_dir': sl, 'dlss_mode': 4, 'dlss_preset': 2})
        assert env['VICTORY_DLSS_MODE'] == 'ultraperformance' and env['VICTORY_DLSS_PRESET'] == 'k'
        env, notes = env_for(t, {'upscaler': 2, 'dlss_dir': Path(t) / 'none', 'dlss_mode': 0})
        assert env == {} and len(notes) == 1 and 'DLSS' in notes[0], 'DLSS without its files: the game upscales'


def test_dlss_and_framegen_share_one_folder():
    with tempfile.TemporaryDirectory() as t:
        both = folder_with(t, 'both', set(xsport.DLSS_FILES + xsport.FRAMEGEN_FILES))
        env, notes = env_for(t, {'upscaler': 2, 'dlss_dir': both, 'framegen': 1, 'framegen_dir': both, 'framegen_x': 3})
        assert env['VICTORY_DLSS'] == '1' and env['VICTORY_FRAMEGEN_X'] == '3' and env['VICTORY_STREAMLINE_DIR'] == str(both)
        only_sr = folder_with(t, 'sr', xsport.DLSS_FILES)
        only_fg = folder_with(t, 'fg', xsport.FRAMEGEN_FILES)
        env, notes = env_for(t, {'upscaler': 2, 'dlss_dir': only_sr, 'framegen': 1, 'framegen_dir': only_fg})
        assert env['VICTORY_DLSS'] == '1' and 'VICTORY_FRAMEGEN' not in env and len(notes) == 1


def test_dlss5_staging():
    with tempfile.TemporaryDirectory() as t:
        src = folder_with(t, 'reshade', ['ReShade64.dll', 'dlss5-feed.addon64', 'neural.addon64',
                                         'reshade-shaders/Shaders/DLSS5_Feed.fx', 'unrelated.zip'])
        runtime = folder_with(t, 'runtime', ['victory.exe', 'D3D12/D3D12Core.dll'])
        env, notes = env_for(t, {'dlss5': 1, 'dlss5_dir': src})
        assert env == {} and notes == []
        port = Path(t) / 'port'
        assert xsport.dlss5_source(port) == src
        assert xsport.stage_dlss5(runtime, xsport.dlss5_source(port))
        placed = {p.relative_to(runtime).as_posix() for p in runtime.rglob('*') if p.is_file()}
        assert {'dxgi.dll', 'dlss5-feed.addon64', 'neural.addon64', 'reshade-shaders/Shaders/DLSS5_Feed.fx'} <= placed
        assert 'unrelated.zip' not in placed and 'ReShade64.dll' not in placed
        # Off: what was placed goes, the runtime's own files stay.
        (port / 'pc-settings.ini').write_text(f'dlss5=0\ndlss5_dir={src}\n', encoding='utf-8')
        assert xsport.dlss5_source(port) is None
        assert not xsport.stage_dlss5(runtime, None)
        left = {p.relative_to(runtime).as_posix() for p in runtime.rglob('*') if p.is_file()}
        assert left == {'victory.exe', 'D3D12/D3D12Core.dll'}


def test_dlss5_never_over_a_file_it_did_not_place():
    with tempfile.TemporaryDirectory() as t:
        src = folder_with(t, 'reshade', ['dxgi.dll', 'dlss5-feed.addon64'])
        runtime = folder_with(t, 'runtime', ['dxgi.dll'])
        (runtime / 'dxgi.dll').write_bytes(b'mine')
        xsport.stage_dlss5(runtime, src)
        xsport.stage_dlss5(runtime, None)
        assert (runtime / 'dxgi.dll').read_bytes() == b'mine'
        assert not (runtime / 'dlss5-feed.addon64').exists()


def test_dlss5_missing_files():
    with tempfile.TemporaryDirectory() as t:
        src = folder_with(t, 'reshade', ['ReShade64.dll'])
        env, notes = env_for(t, {'dlss5': 1, 'dlss5_dir': src})
        assert len(notes) == 1 and 'DLSS 5' in notes[0]
        assert xsport.dlss5_source(Path(t) / 'port') is None


def test_launcher_json_agrees_with_xsport():
    cfg = json.loads((REPO / 'launcher.json').read_text(encoding='utf-8'))
    items = {i['key']: i for g in cfg['groups'] for i in g['items']}
    values = lambda key: sorted(c['v'] for c in items[key]['choices'])  # noqa: E731
    assert values('upscaler') == sorted(xsport.UPSCALER)
    assert values('dlss_mode') == sorted(xsport.DLSS_MODE)
    assert values('dlss_preset') == sorted(xsport.DLSS_PRESET)
    assert values('framegen_x') == sorted(xsport.FRAMEGEN_X)
    reqs = {}
    for g in cfg['groups']:
        for holder in [g] + g['items'] + [c for i in g['items'] for c in i['choices']]:
            if 'requires_files' in holder:
                reqs[holder['requires_files']['id']] = holder['requires_files']
    assert reqs['dlss']['files'] == xsport.DLSS_FILES and reqs['dlss']['key'] == 'dlss_dir'
    assert reqs['framegen']['files'] == xsport.FRAMEGEN_FILES and reqs['framegen']['key'] == 'framegen_dir'
    assert reqs['dlss5']['files'] == xsport.DLSS5_FILES and reqs['dlss5']['key'] == 'dlss5_dir'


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
