"""Minimal client of Nsight Graphics' MCP server (ngfx-mcp, stdio JSON-RPC), for GPU Trace calls.

    from ngfx import Mcp
    m = Mcp(); r = m.call('gpu_trace.open_trace', {'path': ...}); m.close()

python ngfx.py TOOL '{json args}'   one call, prints the result.
"""
import json
import os
import subprocess
import sys

EXE = os.environ.get('NGFX_MCP', r'C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.0\host\windows-desktop-nomad-x64\ngfx-mcp.exe')
VER = '2026-07-28'
META = {'io.modelcontextprotocol/protocolVersion': VER, 'io.modelcontextprotocol/clientCapabilities': {},
        'io.modelcontextprotocol/clientInfo': {'name': 'shaderbench', 'version': '1'}}


class Mcp:
    def __init__(self):
        self.p = subprocess.Popen([EXE, '--transport', 'stdio', '--profile', 'native', '--tool-discovery', 'flat-detailed',
                                   '--log-level', 'error'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, encoding='utf-8', bufsize=1)
        self.n = 0
        self.rpc('initialize', {'protocolVersion': VER, 'capabilities': {}, 'clientInfo': {'name': 'shaderbench', 'version': '1'}})
        self.rpc('notifications/initialized', notify=True)

    def rpc(self, method, params=None, notify=False):
        msg = {'jsonrpc': '2.0', 'method': method}
        if params is not None:
            msg['params'] = params
        if not notify:
            self.n += 1
            msg['id'] = self.n
        self.p.stdin.write(json.dumps(msg) + '\n')
        self.p.stdin.flush()
        if notify:
            return None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('ngfx-mcp closed')
            r = json.loads(line)
            if r.get('id') == self.n:
                return r

    def call(self, tool, args):
        r = self.rpc('tools/call', {'name': tool, 'arguments': args, '_meta': META})
        if 'error' in r:
            return {'error': r['error']}
        res = r['result']
        if res.get('structuredContent') is not None:
            return res['structuredContent']
        out = []
        for c in res.get('content', []):
            if c.get('type') == 'text':
                try:
                    out.append(json.loads(c['text']))
                except ValueError:
                    out.append(c['text'])
        return out[0] if len(out) == 1 else out

    def close(self):
        self.p.terminate()


if __name__ == '__main__':
    m = Mcp()
    print(json.dumps(m.call(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}), indent=1)[:20000])
    m.close()
