"""shaderbench driver: every program x every variant, one command.

    python tools/shaderbench/run.py OUTDIR FILE.cdxil [FILE.cdxil ...] [--trace] [--reps N] [--fill KIND]
        [--extra-dir DIR [--only-extra]] [--trace-only] [--keep-trace]

For each program: each variant is translated in its own process (`--emit-only`, the translator's
switches are read once per process) into OUTDIR/<hash>.<variant>.dxil; then ONE process times the
base translation and every variant whose bindings agree with the base (same root signature and
resources), so the variants share the same synthetic data. Variants whose bindings differ are timed
in their own process. Results: OUTDIR/results.jsonl (one line per program and variant) and a table
OUTDIR/table.md.

--trace: a run of the program's distinct variants under Nsight Graphics GPU Trace (ngfx-mcp, collect
mode), read by sass_counts.py into OUTDIR/sass-<hash>.json (the driver's machine code per variant:
SASS instruction count and mix, stall reasons); the trace file is then deleted (--keep-trace keeps
it).

Environment: SHADERBENCH (the exe, default target-gmem debug), NGFX_MCP (the ngfx-mcp.exe).
"""
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get('SHADERBENCH', os.path.join(HERE, '..', '..', 'target', 'release', 'shaderbench.exe'))
# The translator settings of today's runs (profile defaults that touch translation).
BASE = {'VICTORY_WAVE_PAIRS': '1', 'VICTORY_PORT_CONSTANTS': '0'}
VARIANTS = [
    ('ceiling', {'VICTORY_SHADER_CEILING': 'legacy,quiet,minmax'}),
    ('pipe', {'VICTORY_SHADER_PIPE': '1'}),
    ('gmem', {'VICTORY_GPU_MEM': '1'}),
    ('ir', {'VICTORY_SHADER_IR': '1'}),
    ('mem', {'VICTORY_SHADER_MEM': '1'}),
]


def env_of(extra):
    e = {k: v for k, v in os.environ.items() if not k.startswith('VICTORY_')}
    e.update(BASE)
    e.update(extra)
    e['VICTORY_SHADER_CENSUS'] = '1'
    return e


def run(args, extra, timeout=600):
    r = subprocess.run([EXE] + args, env=env_of(extra), capture_output=True, text=True, timeout=timeout)
    lines = [json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]
    if r.returncode != 0 or not lines:
        return None, (r.stderr or r.stdout).strip()[-400:]
    return lines, None


def trace(outdir, h, args):
    """The timing process under GPU Trace; returns the trace path or None."""
    sys.path.insert(0, HERE)
    from ngfx import Mcp
    m = Mcp()
    env = env_of({})
    call = {
        'executable': EXE, 'arguments': args, 'working_dir': outdir,
        'environment': {k: v for k, v in env.items() if k.startswith('VICTORY_')},
        'mode': 'collect', 'output_dir': outdir, 'output_file': f'trace-{h}',
        'connection_timeout_ms': 120000, 'timeout_ms': 600000, 'hide_console': True,
        'trace_configuration': {
            # the whole run: the uploads, then one list per program (warm-up and timed)
            'limit_submits': 5000, 'duration_ms': 10000,
            'architectures': [{'architecture': 'Ampere GA10x', 'real_time_shader_profiler': True,
                               'per_line_active_threads_per_warp': True}],
        },
    }
    r = m.call('gpu_trace.launch_session', call)
    m.close()
    return r


def main():
    argv = sys.argv[1:]
    outdir = os.path.abspath(argv.pop(0))
    do_trace = '--trace' in argv or '--trace-only' in argv
    reps, fill = '40', 'mix'
    if '--reps' in argv:
        reps = argv[argv.index('--reps') + 1]
    if '--fill' in argv:
        fill = argv[argv.index('--fill') + 1]
    files = [a for a in argv if a.endswith('.cdxil')]
    os.makedirs(outdir, exist_ok=True)
    out = open(os.path.join(outdir, 'results.jsonl'), 'a', encoding='utf-8')
    for f in files:
        h = re.search(r'([0-9a-f]{16})\.cdxil$', f).group(1)
        common = ['--reps', reps, '--fill', fill, '--name', h]
        base, e = run([f, '--emit-only', '--dump', os.path.join(outdir, f'{h}.base.dxil')], {})
        if not base:
            print(h, 'base does not translate:', e)
            continue
        same, apart = [], []
        census = {'base': base[0]}
        # --only-extra: the base and the --extra-dir programs, none of the switches' variants.
        for name, extra in ([] if '--only-extra' in argv else VARIANTS):
            path = os.path.join(outdir, f'{h}.{name}.dxil')
            v, e = run([f, '--emit-only', '--dump', path, '--name', name], extra)
            if not v:
                print(h, name, 'does not translate:', e)
                continue
            census[name] = v[0]
            (same if v[0]['bindings'] == base[0]['bindings'] else apart).append((name, path, extra))
        # --extra-dir DIR: DIR/<hash>.<name>.dxil made elsewhere (another code generator) with the
        # same bindings, timed and traced as variants `x.<name>`.
        if '--extra-dir' in argv:
            xd = argv[argv.index('--extra-dir') + 1]
            for xf in sorted(glob.glob(os.path.join(xd, f'{h}.*.dxil'))):
                xn = 'x.' + os.path.basename(xf)[len(h) + 1:-len('.dxil')]
                same.append((xn, xf, {}))
        # Only what the device takes (a variant it refuses is listed and left out).
        chk, e = run([f, '--check', '--name', h, '--variants', ','.join(p for _, p, _ in same)], {})
        refused = {l['variant'] for l in (chk or []) if 'error' in l}
        for l in (chk or []):
            if 'error' in l:
                print(h, 'refused:', l['variant'], l['error'][:200])
        same = [x for x in same if x[1].replace('\\', '/') not in refused]
        args = [f] + common + ['--variants', ','.join(p for _, p, _ in same)]
        if do_trace:
            # Programs of distinct code only, in this order (sass_counts.py maps by it).
            seen, order = {open(os.path.join(outdir, f'{h}.base.dxil'), 'rb').read(): 'base'}, ['base']
            same_as = {}
            for name, path, _ in same:
                code = open(path, 'rb').read()
                if code in seen:
                    same_as[name] = seen[code]
                else:
                    seen[code] = name
                    order.append(name)
            # Five programs a trace (sample shares 4x apart name them), the base first in each.
            merged = {'programs': [], 'same_as': same_as}
            rest = order[1:]
            for c, chunk in enumerate([rest[i:i + 4] for i in range(0, len(rest), 4)] or [[]]):
                names = ['base'] + chunk
                json.dump({'order': names, 'same_as': same_as}, open(os.path.join(outdir, f'trace-{h}.order.json'), 'w'))
                paths = {n: p for n, p, _ in same}
                files = [paths[n] for n in chunk]
                targs = [f, '--reps', '1', '--cover', '160,90', '--fill', fill, '--name', h, '--stagger', '--variants', ','.join(files)]
                # (Up to three tries: the profiler now and then misses a whole trace.)
                for attempt in range(3):
                    r = trace(outdir, h, targs)
                    print(h, 'trace', c, 'try', attempt, json.dumps(r)[:160])
                    tpath = os.path.join(outdir, f'trace-{h}.ngfx-gputrace')
                    if not os.path.exists(tpath):
                        continue
                    so = subprocess.run([sys.executable, os.path.join(HERE, 'sass_counts.py'), tpath], capture_output=True, text=True, timeout=1800)
                    if '--keep-trace' not in argv:
                        os.remove(tpath)
                    try:
                        part = json.loads(so.stdout)['programs']
                    except ValueError:
                        print(h, 'sass_counts failed:', so.stderr[-300:])
                        continue
                    # The base is in every trace: the same code must come out named base in each.
                    hb = [p['module_hash'] for p in part if p.get('variant') == 'base']
                    if not hb:
                        print(h, 'trace', c, 'not named (a shader without samples)')
                        continue
                    if not merged.get('base_hash'):
                        merged['base_hash'] = hb[0]
                    elif hb != [merged.get('base_hash')]:
                        print(h, 'trace', c, 'MAPPING SUSPECT: base named', hb, 'not', merged.get('base_hash'))
                        for p in part:
                            p['mapping_suspect'] = True
                    have = {p.get('variant') for p in merged['programs']}
                    merged['programs'] += [p for p in part if p.get('variant') not in have]
                    break
            json.dump(merged, open(os.path.join(outdir, f'sass-{h}.json'), 'w'), indent=1)
        if '--trace-only' in argv:
            continue
        lines, e = run(args, {})
        if not lines:
            print(h, 'timing failed:', e)
            continue
        by_path = {p.replace('\\', '/'): n for n, p, _ in same}
        lines = [l for l in lines if 'ms_median' in l]
        names = [by_path.get(l['variant'], 'base') if l['variant'] else 'base' for l in lines]
        for n, l in zip(names, lines):
            l['variant'] = n
            l['census'] = census.get(n, {})
            out.write(json.dumps(l) + '\n')
        for name, path, extra in apart:
            l2, e = run([f] + common, extra)
            if l2:
                l2[0]['variant'] = name + ' (own bindings)'
                l2[0]['census'] = census.get(name, {})
                out.write(json.dumps(l2[0]) + '\n')
            else:
                print(h, name, 'failed:', e)
        out.flush()
        print(h, ' '.join(f"{n}={l['ms_median']:.4f}" for n, l in zip(names, lines)))
    out.close()
    table(outdir)


def table(outdir):
    rows = [json.loads(l) for l in open(os.path.join(outdir, 'results.jsonl'), encoding='utf-8')]
    by = {}
    for r in rows:
        by.setdefault(r['name'], {})[r['variant']] = r
    cols = ['base'] + [n for n, _ in VARIANTS]
    with open(os.path.join(outdir, 'table.md'), 'w', encoding='utf-8') as t:
        t.write('| program | DXIL instr (base) | ' + ' | '.join(f'{c} ms' for c in cols) + ' |\n')
        t.write('|---' * (len(cols) + 2) + '|\n')
        for h, v in by.items():
            b = v.get('base', {})
            cells = []
            for c in cols:
                r = v.get(c) or v.get(c + ' (own bindings)')
                cells.append(f"{r['ms_median']:.4f}" if r else '-')
            t.write(f"| {h} | {b.get('total', '-')} | " + ' | '.join(cells) + ' |\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--table']:
        table(sys.argv[2])
    else:
        main()
