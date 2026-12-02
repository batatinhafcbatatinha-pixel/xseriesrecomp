"""Health scan of a run log: counts of known bad signs, with the first example."""
import re

from logstats import strip

# (id, severity, regex, meaning). severity: FAIL counts against the run, WARN is listed.
PATTERNS = [
    ("device_removed", "FAIL", r"device removed|DEVICE_REMOVED|DXGI_ERROR_DEVICE_(REMOVED|HUNG|RESET)|device hung|device lost", "device removed / hung / reset"),
    ("out_of_memory", "FAIL", r"0x8007000e|E_OUTOFMEMORY|out of memory|OUT_OF_MEMORY|not enough memory", "out of memory"),
    ("gpu_page_fault", "FAIL", r"GPU page fault|page fault at", "GPU page fault"),
    ("panic", "FAIL", r"panicked at|thread '.*' panicked|STATUS_ACCESS_VIOLATION|access violation", "panic / access violation"),
    ("frame_stall", "FAIL", r"no frame begun for a while", "frame stall (watchdog)"),
    ("validation", "FAIL", r"D3D12 (ERROR|CORRUPTION)|validation (layer )?error|\[ ?STATE_SETTING ERROR|GPU-BASED VALIDATION", "validation layer error"),
    ("stale_copy", "FAIL", r"host copy of title memory is stale|VICTORY_REFRESH_CHECK=1\)", "stale CPU copy (refresh check)"),
    ("coherence", "FAIL", r"coherence check: [1-9]\d* mismatch", "coherence check mismatch"),
    ("shader_no_translate", "FAIL", r"shader does not translate", "shader translation failed (draws dropped)"),
    ("shader_fallback", "WARN", r"shader.*(fallback|fell back|falls back|interpreted)|translat\w* .*fail", "shader translation fallback"),
    ("dispatch_dropped", "WARN", r"dispatch without a host pipeline dropped|draw without a host pipeline dropped", "draw/dispatch dropped"),
    ("not_implemented", "WARN", r"method not implemented|pipeline creation method that is not implemented", "title method not implemented"),
    ("guard_error", "WARN", r"guard.*(error|failed|refused|could not)|(error|failed).*guard", "guard error"),
    ("texture_changed", "WARN", r"changed after its upload with nothing to tell", "texture changed behind the guards"),
    ("memory_pressure", "WARN", r"host memory pressure|no room for more|card has no room", "memory pressure"),
    ("tile_failed", "WARN", r"could not be tiled", "texture copy-back could not be tiled"),
    ("skipped_draw", "WARN", r"draws? (were )?(skipped|refused)|skipped draws?", "skipped draws"),
]
IGNORE = re.compile(r"streamline|\bNGX\b|amd_fidelityfx|Failed to obtain DLSS-G", re.I)
COMPILED = [(i, s, re.compile(p, re.I), m) for i, s, p, m in PATTERNS]

# Counters that should stay zero; the value is read from the last line.
DROPPED = re.compile(r"dropped (?P<d>[\d.]+) without a host pipeline")
WRITES = re.compile(r"writes behind the guards, since the start: (?P<w>\d+) DirectStorage writes .*?\((?P<mb>\d+) MB\); (?P<g>\d+) guarded")
FAILED = re.compile(r"\bfailed=(\d+)")
COHERENCE = re.compile(r"coherence check: (?P<n>\d+) mismatch\w* in (?P<c>\d+) blocks? checked(?P<rest>.*)")
RAM = re.compile(r"physical_free_mib=(\d+)")


def scan(lines):
    counts = {i: 0 for i, *_ in COMPILED}
    first = {}
    dropped_max = 0.0
    writes = None
    failed_nonzero = 0
    coherence = {"checks": 0, "mismatches": 0, "blocks": 0}
    for raw in lines:
        line = strip(raw).rstrip()
        m = DROPPED.search(line)
        if m:
            dropped_max = max(dropped_max, float(m.group("d")))
        m = WRITES.search(line)
        if m:
            writes = {k: int(m.group(k)) for k in ("w", "mb", "g")}
        for f in FAILED.findall(line):
            if int(f):
                failed_nonzero += 1
        m = COHERENCE.search(line)
        if m:
            coherence["checks"] += 1
            coherence["mismatches"] += int(m.group("n"))
            coherence["blocks"] += int(m.group("c"))
        if IGNORE.search(line):
            continue
        for ident, _sev, rx, _meaning in COMPILED:
            if rx.search(line):
                counts[ident] += 1
                first.setdefault(ident, line[:240])
    return {"counts": counts, "first": first, "dropped_per_frame_max": dropped_max,
            "guard_writes": writes, "failed_nonzero": failed_nonzero, "coherence": coherence}


def verdicts(result):
    """[(name, 'PASS'|'WARN'|'FAIL', detail)] for the report."""
    out = []
    for ident, sev, _rx, meaning in COMPILED:
        n = result["counts"][ident]
        status = "PASS" if n == 0 else sev
        detail = f"{n}x" + (f": {result['first'][ident][:100]}" if n else "")
        out.append((meaning, status, detail))
    if result["failed_nonzero"]:
        out.append(("counters 'failed=N' nonzero", "WARN", f"{result['failed_nonzero']} lines"))
    return out
