"""Joins a run.py output folder into one table per program and variant.

    python summarize.py OUTDIR [--game GAME.json] [--trace GAME.ngfx-gputrace]

OUTDIR: results.jsonl (bench times, DXIL census) and sass-<hash>.json (sass_counts.py, driver
machine code per variant). --game: [[ms_a_frame, commands, kind, "[compute <hash>]"], ...] (card
time per program in a run of the title). --trace: a GPU Trace of the title; the base variant's
DXIL module hash names the same shader there, whose stall reasons are added. Writes
OUTDIR/summary.md and OUTDIR/summary.json.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ISSUE = ('Selected', 'Not Selected', 'Wait', 'Math Pipe Throttle', 'Branch Resolving', 'No Instructions',
         'Dispatch Stall', 'Short Scoreboard', 'MIO Throttle')
MEMORY = ('Long Scoreboard', 'LG Throttle', 'Texture Throttle', 'Immediate Constant Cache Miss', 'Drain')
SYNC = ('Barrier', 'Memory Barrier', 'Sleeping', 'Miscellaneous')


def game_stalls(trace, hashes):
    from ngfx import Mcp
    m = Mcp()
    tid = m.call('gpu_trace.open_trace', {'path': trace})['trace_id']
    names = {r['type_index']: r.get('name') for r in m.call('gpu_trace.get_shader_catalog', {
        'trace_id': tid, 'device_index': 0, 'query': 'stall_reason_types', 'limit': 100}).get('records', [])}
    shaders = []
    off = 0
    while True:
        r = m.call('gpu_trace.get_shader_catalog', {'trace_id': tid, 'device_index': 0, 'query': 'shaders', 'limit': 1000, 'offset': off})
        recs = r.get('records', [])
        shaders += recs
        off += len(recs)
        if not recs or not r.get('records_truncated'):
            break
    out = {}
    for s in shaders:
        h = s.get('shader_module_hash', '').removeprefix('0x')
        if h not in hashes:
            continue
        i = s['shader_index']
        perf = m.call('gpu_trace.get_shader_profile', {'trace_id': tid, 'device_index': 0, 'kind': 'shader', 'shader_index': i, 'query': 'performance'})
        mix = m.call('gpu_trace.get_shader_analysis', {'trace_id': tid, 'device_index': 0, 'kind': 'shader', 'shader_index': i, 'query': 'instruction_mix', 'limit': 5})
        p = perf.get('performance', {})
        out[h] = {'shader_index': i, 'samples': p.get('sample_count'),
                  'sass_instructions': (mix.get('instruction_mix') or {}).get('total_instruction_count'),
                  'stalls': {names.get(x['type_index'], x['type_index']): round(x['percent_of_scope'], 1) for x in p.get('stall_reasons', [])}}
    m.close()
    return out


def main():
    a = sys.argv[1:]
    outdir = a[0]
    game = {}
    if '--game' in a:
        for ms, _, _, what in json.load(open(a[a.index('--game') + 1])):
            for h in re.findall(r'compute ([0-9a-f]{16})', what):
                game[h] = game.get(h, 0) + ms
    rows = [json.loads(l) for l in open(os.path.join(outdir, 'results.jsonl'), encoding='utf-8')]
    sass = {}
    for f in glob.glob(os.path.join(outdir, 'sass-*.json')):
        h = re.search(r'sass-([0-9a-f]{16})\.json', f).group(1)
        d = json.load(open(f))
        by = {p['variant']: p for p in d['programs']}
        for v, same in d.get('same_as', {}).items():
            by[v] = by.get(same)
        sass[h] = by
    base_hash = {h: (v.get('base') or {}).get('module_hash') for h, v in sass.items()}
    stalls = {}
    if '--trace' in a:
        stalls = game_stalls(a[a.index('--trace') + 1], set(x for x in base_hash.values() if x))
    progs = {}
    for r in rows:
        progs.setdefault(r['name'], {})[r['variant']] = r
    out = []
    md = ['| program | game ms/frame | group | game stalls: issue / memory / sync % | variant | DXIL instr | SASS instr | SASS vs base | bench ms | bench vs base |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for h, vs in progs.items():
        b = vs.get('base')
        if not b:
            continue
        bc = b.get('census', {})
        bs = (sass.get(h, {}).get('base') or {}).get('sass_instructions')
        gs = stalls.get(base_hash.get(h), {}).get('stalls', {})
        grp = 'x'.join(str(t) for t in b['threads'])
        tri = '/'.join(str(round(sum(v for k, v in gs.items() if k in group))) for group in (ISSUE, MEMORY, SYNC)) if gs else '-'
        for name, r in vs.items():
            c = r.get('census', {})
            s = (sass.get(h, {}).get(name.split(' ')[0]) or {}).get('sass_instructions')
            row = {'program': h, 'variant': name, 'game_ms': game.get(h), 'threads': b['threads'],
                   'dxil': c.get('total'), 'sass': s, 'bench_ms': r['ms_median'], 'bench_min': r['ms_min'],
                   'console': bc.get('c_total'), 'game_stalls': gs if name == 'base' else None,
                   'game_sass': stalls.get(base_hash.get(h), {}).get('sass_instructions') if name == 'base' else None}
            out.append(row)
            pct = lambda x, y: f'{100 * (x - y) / y:+.1f}%' if x is not None and y else '-'
            md.append(f"| {h[:8]} | {game.get(h, 0):.2f} | {grp} | {tri if name == 'base' else ''} | {name} | {c.get('total', '-')} | "
                      f"{s if s is not None else '-'} | {pct(s, bs)} | {r['ms_median']:.3f} | {pct(r['ms_median'], b['ms_median'])} |")
    open(os.path.join(outdir, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    json.dump({'rows': out, 'game_stalls': stalls}, open(os.path.join(outdir, 'summary.json'), 'w'), indent=1)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
