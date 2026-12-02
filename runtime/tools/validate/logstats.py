"""Frame statistics from a run log, or from a VICTORY_FRAME_TIMES file."""
import math
import re

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FRAME = re.compile(
    r"(?P<fps>[\d.]+) fps, (?P<ms>[\d.]+) ms/frame \((?P<prep>[\d.]+) preparing: copies (?P<copy>[\d.]+) ms"
    r".*?; (?P<gpu>[\d.]+) on the GPU;.*?\), (?P<draws>[\d.]+) draws/frame")
TIMES = re.compile(
    r"frame times: (?P<n>\d+) frames, median (?P<med>[\d.]+) ms, p95 (?P<p95>[\d.]+), p99 (?P<p99>[\d.]+), "
    r"longest (?P<max>[\d.]+); (?P<o50>\d+) over 50 ms, (?P<o100>\d+) over 100 ms")
BUSY = re.compile(r"the card about (\d+)% busy")
STALL = re.compile(r"no frame begun for a while")


def strip(line):
    return ANSI.sub("", line)


def percentile(sorted_values, q):
    """Nearest-rank on an ascending list; q in 0..1."""
    if not sorted_values:
        return float("nan")
    i = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[i]


def parse_log(lines, min_draws=0.0):
    """Windows of one second from the log: dicts with fps, ms, prep, gpu, draws,
    and the 'frame times' line that follows (n, med, p95, p99, max, o50, o100).
    Windows under min_draws draws/frame (loading, menus) are left out."""
    windows, stalls, pending, busy = [], 0, None, []
    for raw in lines:
        line = strip(raw)
        if STALL.search(line):
            stalls += 1
        m = TIMES.search(line)
        if m:
            pending = {k: float(v) for k, v in m.groupdict().items()}
            continue
        b = BUSY.search(line)
        if b:
            busy.append(int(b.group(1)))
        m = FRAME.search(line)
        if m:
            w = {k: float(v) for k, v in m.groupdict().items()}
            w["times"] = pending
            pending = None
            windows.append(w)
    kept = [w for w in windows if w["draws"] >= min_draws]
    return {"windows": kept, "all_windows": len(windows), "stalls": stalls, "busy": busy}


def weighted(ws, key):
    """Mean of a per-window value weighted by the frames in the window."""
    num = den = 0.0
    for w in ws:
        n = w["times"]["n"] if w.get("times") else w["fps"]  # frames in the window (~1 s)
        num += w[key] * n
        den += n
    return num / den if den else float("nan")


def summarize_log(parsed):
    ws = parsed["windows"]
    out = {"windows": len(ws), "stalls": parsed["stalls"]}
    if not ws:
        return out
    frames = sum(w["times"]["n"] if w.get("times") else w["fps"] for w in ws)
    out.update(frames=frames, mean_ms=weighted(ws, "ms"), prep_ms=weighted(ws, "prep"),
               card_ms=weighted(ws, "gpu"), draws=weighted(ws, "draws"))
    out["base_fps"] = 1000.0 / out["mean_ms"]
    # Percentiles from the per-window ones (an upper bound of the run's own):
    # the frame-weighted median of window p95/p99 and the worst of the max.
    t = [w["times"] for w in ws if w["times"]]
    if t:
        out["p50_ms"] = percentile(sorted(x["med"] for x in t), 0.5)
        out["p95_ms"] = percentile(sorted(x["p95"] for x in t), 0.5)
        out["p99_ms"] = percentile(sorted(x["p99"] for x in t), 0.5)
        out["p99_worst_window"] = max(x["p99"] for x in t)
        out["longest_ms"] = max(x["max"] for x in t)
        out["over_50"] = int(sum(x["o50"] for x in t))
        out["over_100"] = int(sum(x["o100"] for x in t))
        out["percentiles"] = "per-window medians (use VICTORY_FRAME_TIMES for exact)"
    if parsed["busy"]:
        out["card_busy_pct"] = sum(parsed["busy"]) / len(parsed["busy"])
    return out


def parse_frames_file(lines, skip_seconds=0.0):
    """VICTORY_FRAME_TIMES file: '# ...' header comment lines, then one line
    per presented frame: 'frame_ms prep_ms card_ms' (whitespace or comma)."""
    rows = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[,\s]+", line)
        try:
            rows.append(tuple(float(p) for p in parts[:3]))
        except ValueError:
            continue
    if skip_seconds:
        t = 0.0
        for i, r in enumerate(rows):
            t += r[0] / 1000.0
            if t >= skip_seconds:
                rows = rows[i + 1:]
                break
        else:
            rows = []
    return rows


def summarize_frames(rows, loading_ms=1000.0):
    """Exact stats over per-frame rows. Frames over loading_ms (loading
    screens, the first frames) are counted apart, not in the percentiles."""
    body = [r for r in rows if r[0] <= loading_ms]
    out = {"frames": len(body), "loading_frames": len(rows) - len(body)}
    if not body:
        return out
    ms = sorted(r[0] for r in body)
    out["mean_ms"] = sum(ms) / len(ms)
    out["base_fps"] = 1000.0 / out["mean_ms"]
    for name, q in (("p50_ms", 0.5), ("p95_ms", 0.95), ("p99_ms", 0.99), ("p999_ms", 0.999)):
        out[name] = percentile(ms, q)
    out["longest_ms"] = ms[-1]
    out["prep_ms"] = sum(r[1] for r in body) / len(body)
    out["card_ms"] = sum(r[2] for r in body) / len(body)
    out["over_50"] = sum(1 for x in ms if x > 50)
    out["over_100"] = sum(1 for x in ms if x > 100)
    out["percentiles"] = "exact"
    return out
