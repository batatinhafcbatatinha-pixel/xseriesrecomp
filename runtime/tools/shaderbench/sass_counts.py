"""The driver's machine code per shader in a shaderbench GPU Trace: static SASS instruction count
and mix (Nsight `instruction_mix`), PC samples and stall reasons, scoreboard producers.

    python sass_counts.py TRACE.ngfx-gputrace > out.json

The trace is one `shaderbench --stagger` run (run.py --trace): program i of the n in
TRACE.order.json ran 2^(n-1-i) times the card time of the first, so ranking the shaders by PC
samples names them.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngfx import Mcp  # noqa: E402


def main():
    trace = os.path.abspath(sys.argv[1])
    m = Mcp()
    t = m.call('gpu_trace.open_trace', {'path': trace})
    tid = t['trace_id']
    names = {}
    for l in m.call('gpu_trace.get_shader_catalog', {'trace_id': tid, 'device_index': 0, 'query': 'stall_reason_types', 'limit': 100}).get('records', []):
        names[l.get('type_index')] = l.get('name') or l.get('display_name')
    shaders = m.call('gpu_trace.get_shader_catalog', {'trace_id': tid, 'device_index': 0, 'query': 'shaders', 'limit': 1000}).get('records', [])
    # Peak warps per SM each shader reached (Nsight's "Per Shader Warp Occupancy" series):
    # with a dispatch large enough to fill the card, the shader's occupancy limit.
    peak = {}
    cat = m.call('gpu_trace.get_metric_catalog', {'trace_id': tid, 'query': 'metrics', 'limit': 5000})
    for rec in (cat.get('records', []) if isinstance(cat, dict) else []):
        b = str(rec.get('base_id', ''))
        if 'warps_active_shader_node' in b and '-shader-' in b:
            for sm in rec.get('sub_metrics', []):
                if sm.get('name') == 'Occupancy %':
                    peak[int(b.rsplit('-', 1)[1])] = round(sm.get('max_value') or 0, 2)
    order_file = trace.replace('.ngfx-gputrace', '.order.json')
    order = json.load(open(order_file)) if os.path.exists(order_file) else {'order': [], 'same_as': {}}
    out = []
    for s in shaders:
        i = s['shader_index']
        mix = m.call('gpu_trace.get_shader_analysis', {'trace_id': tid, 'device_index': 0, 'kind': 'shader', 'shader_index': i,
                                                       'query': 'instruction_mix', 'limit': 200})
        perf = m.call('gpu_trace.get_shader_profile', {'trace_id': tid, 'device_index': 0, 'kind': 'shader', 'shader_index': i,
                                                        'query': 'performance'})
        sb = m.call('gpu_trace.get_shader_profile', {'trace_id': tid, 'device_index': 0, 'kind': 'shader', 'shader_index': i,
                                                      'query': 'scoreboard_producer_summary', 'limit': 20})
        h = s.get('shader_module_hash', '').removeprefix('0x')
        p = perf.get('performance', {}) if isinstance(perf, dict) else {}
        out.append({
            'shader_index': i, 'module_hash': h, 'peak_occupancy_pct': peak.get(i),
            'sass_instructions': (mix.get('instruction_mix') or {}).get('total_instruction_count'),
            'mix': [f"f{r['family']}/op{r['operation']}/pipe{r['pipe']}:{r['count']}" for r in mix.get('records', [])],
            'samples': p.get('sample_count'),
            'sass_counters': p.get('sass_counters'),
            'stalls': {names.get(r['type_index'], r['type_index']): round(r['percent_of_scope'], 1) for r in p.get('stall_reasons', [])},
            'scoreboard_producers': [f"f{r['family']}/op{r['operation']}/pipe{r['pipe']}:{r['count']}" for r in sb.get('records', [])] if isinstance(sb, dict) else sb,
        })
    m.close()
    # Most samples first: program 0 of the order, and so on.
    out.sort(key=lambda r: -(r['samples'] or 0))
    names = order['order']
    # (A shader without samples: the profiler missed it, which happens to whole traces now and
    # then; the ranking then names nothing.)
    named = len(names) == len(out) and all(r['samples'] for r in out)
    for k, r in enumerate(out):
        r['variant'] = names[k] if named else None
    if not named:
        sys.stderr.write(f'{len(out)} shaders in the trace, {len(names)} programs in the order, '
                         f'{sum(1 for r in out if not r["samples"])} without samples: not named\n')
    print(json.dumps({'programs': out, 'same_as': order['same_as']}, indent=1))


if __name__ == '__main__':
    main()
