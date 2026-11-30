#!/usr/bin/env python3
"""Frame statistics of a run of the victory runtime, from its log.

The runtime's frame log (crate victory-gpu, framelog.rs) writes two lines every five seconds:

    frame times: N frames in 5.0 s: ...; each: 33 34 33 ...
    usual frame (the mean of N not long): 219 ms | render thread: ... | submit thread: ... | 4416 draws | ...

This tool reads them and prints what a comparison of two builds or two settings needs: frames per second, mean and
median frame time, the slow tail (95th and 99th percentile, the "1 % low"), long frames (stutter) and the mean of
every part of the frame the log accounts for. Nothing here starts a title: it only reads logs.

    python tools/perf/framestats.py run.log                       one run
    python tools/perf/framestats.py base.log new.log              base against new, with the change of each number
    python tools/perf/framestats.py run.log --json                machine-readable
    python tools/perf/framestats.py run.log --min-draws 1000      only five-second windows with that many draws a frame

--min-draws selects the scene: menus and loading screens draw a handful of things a frame, the world thousands, and
a mean over both says nothing. --skip N leaves out the first N selected windows (caches still filling), --last N
keeps only the last N.

The numbers are only comparable between runs of the same scene with the same input (a controller recording, see
tools/padtape.py), the same caches (both warm) and the same settings apart from the one under test.
"""
import argparse
import json
import math
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMES = re.compile(r"frame times: (\d+) frames in ([0-9.]+) s:.*?each:((?: \d+)+)")
USUAL = re.compile(r"usual frame \(the mean of (\d+) not long\): ([0-9.]+) ms \|(.*)")

# name -> pattern over the "usual frame" line; every value is a mean per frame of that window.
PARTS = {
    "render_in_present_ms": r"in the present call ([0-9.]+)",
    "submit_at_work_ms": r"submit thread: at work ([0-9.]+) ms",
    "submit_user_ms": r"submit thread: at work [0-9.]+ ms \(user ([0-9.]+)",
    "submit_kernel_ms": r"submit thread: at work [0-9.]+ ms \(user [0-9.]+, kernel ([0-9.]+)",
    "submissions": r"; (\d+) submissions",
    "preparing_ms": r"preparing ([0-9.]+)",
    "waiting_for_card_ms": r"waiting for the card ([0-9.]+)",
    "copies_ms": r"copies ([0-9.]+) ms",
    "copies_mb": r"copies [0-9.]+ ms ([0-9.]+) MB",
    "copy_back_ms": r"copy-back ([0-9.]+) ms",
    "copy_back_mb": r"copy-back [0-9.]+ ms ([0-9.]+) MB",
    "card_idle_ms": r"card: idle ([0-9.]+) ms",
    "recording_all_threads_ms": r"recording, all threads: ([0-9.]+) ms",
    "list_calls": r"recording, all threads: [0-9.]+ ms in (\d+) calls",
    "texture_refresh_ms": r"textures: refresh ([0-9.]+) ms",
    "pipelines_made": r"pipelines: (\d+) made",
    "page_faults": r"faults: (\d+) page",
    "guard_faults": r"faults: \d+ page, (\d+) guard",
    "process_user_ms": r"process: (\d+) user",
    "process_kernel_ms": r"process: \d+ user (\d+) kernel",
    "draws": r"\| (\d+) draws",
    "pc_free_mb": r"\| (\d+) MB free",
}
PARTS = {k: re.compile(v) for k, v in PARTS.items()}

# Lines written less often; the last value in the selected stretch is reported.
LAST = {
    "private_mb": re.compile(r"memory: (\d+) MB private"),
    "resident_mb": re.compile(r"memory: \d+ MB private \((\d+) MB of it in memory"),
    "card_in_use_mb": re.compile(r"the card: (\d+) MB in use of a budget"),
    "card_budget_mb": re.compile(r"the card: \d+ MB in use of a budget of (\d+) MB"),
}


def windows(path):
    """The log's five-second windows: {'each': [ms...], 'usual': ms, parts...}, in order."""
    out, pending = [], None
    last = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if "frame times:" in line:
                m = TIMES.search(ANSI.sub("", line))
                if m:
                    pending = {"each": [int(x) for x in m.group(3).split()], "seconds": float(m.group(2))}
            elif "usual frame" in line and pending is not None:
                m = USUAL.search(ANSI.sub("", line))
                if m:
                    pending["usual"] = float(m.group(2))
                    for name, pattern in PARTS.items():
                        p = pattern.search(m.group(3))
                        if p:
                            pending[name] = float(p.group(1))
                    pending["last"] = dict(last)
                    out.append(pending)
                pending = None
            elif "memory: " in line or "the card: " in line:
                clean = ANSI.sub("", line)
                for name, pattern in LAST.items():
                    p = pattern.search(clean)
                    if p:
                        last[name] = float(p.group(1))
    return out


def percentile(sorted_values, q):
    """The q-th percentile (0..100), linear between the two nearest values."""
    if not sorted_values:
        return math.nan
    at = (len(sorted_values) - 1) * q / 100.0
    lo, hi = math.floor(at), math.ceil(at)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (at - lo)


def summary(path, min_draws=0, skip=0, last=0):
    chosen = [w for w in windows(path) if w.get("draws", 0) >= min_draws]
    chosen = chosen[skip:]
    if last:
        chosen = chosen[-last:]
    frames = sorted(ms for w in chosen for ms in w["each"])
    s = {"log": path, "windows": len(chosen), "frames": len(frames)}
    if not frames:
        return s
    total = sum(frames)
    mean = total / len(frames)
    median = percentile(frames, 50)
    slowest = frames[-max(1, len(frames) // 100):]
    s.update(
        fps=1000.0 * len(frames) / total,
        frame_ms_mean=mean,
        frame_ms_median=median,
        frame_ms_p95=percentile(frames, 95),
        frame_ms_p99=percentile(frames, 99),
        frame_ms_longest=frames[-1],
        # The mean rate of the slowest hundredth of the frames.
        fps_1pct_low=1000.0 * len(slowest) / sum(slowest),
        # Stutter: frames that took over one and a half times the median, and their share of the time.
        long_frames=sum(1 for ms in frames if ms > 1.5 * median),
        long_frames_time_pct=100.0 * sum(ms for ms in frames if ms > 1.5 * median) / total,
        # How unsteady the pace is: the standard deviation of the frame time over its mean.
        frame_ms_cv_pct=100.0 * math.sqrt(sum((ms - mean) ** 2 for ms in frames) / len(frames)) / mean,
    )
    for name in PARTS:
        # Weighted by the frames each window stands for.
        pairs = [(w[name], len(w["each"])) for w in chosen if name in w]
        if pairs:
            s[name] = sum(v * n for v, n in pairs) / sum(n for _, n in pairs)
    if "process_user_ms" in s and "process_kernel_ms" in s:
        # Processor time of the whole process per frame, as processors kept busy.
        s["cpu_cores_busy"] = (s["process_user_ms"] + s["process_kernel_ms"]) / mean
    if "card_idle_ms" in s:
        s["card_busy_pct"] = 100.0 * (1.0 - min(1.0, s["card_idle_ms"] / mean))
    s.update(chosen[-1].get("last", {}))
    return s


ORDER = [
    "windows", "frames", "fps", "fps_1pct_low", "frame_ms_mean", "frame_ms_median", "frame_ms_p95", "frame_ms_p99",
    "frame_ms_longest", "long_frames", "long_frames_time_pct", "frame_ms_cv_pct", "draws", "submissions",
    "render_in_present_ms", "submit_at_work_ms", "submit_user_ms", "submit_kernel_ms", "preparing_ms", "copies_ms",
    "copies_mb", "copy_back_ms", "copy_back_mb", "waiting_for_card_ms", "card_idle_ms", "card_busy_pct",
    "recording_all_threads_ms", "list_calls", "texture_refresh_ms", "pipelines_made", "page_faults", "guard_faults",
    "process_user_ms", "process_kernel_ms", "cpu_cores_busy", "private_mb", "resident_mb", "pc_free_mb",
    "card_in_use_mb", "card_budget_mb",
]


def show(value):
    if isinstance(value, float):
        return f"{value:.1f}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="one log, or a base log and a new one")
    ap.add_argument("--min-draws", type=int, default=0, help="only windows with at least this many draws a frame")
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N selected windows")
    ap.add_argument("--last", type=int, default=0, help="keep only the last N selected windows")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if len(a.logs) > 2:
        ap.error("one or two logs")
    sums = [summary(p, a.min_draws, a.skip, a.last) for p in a.logs]
    if a.json:
        print(json.dumps(sums if len(sums) > 1 else sums[0], indent=1))
        return 0
    for s in sums:
        if not s["frames"]:
            print(f"{s['log']}: no frame-log windows selected (is the frame log on, and --min-draws not too high?)",
                  file=sys.stderr)
            return 1
    if len(sums) == 1:
        for name in ORDER:
            if name in sums[0]:
                print(f"{name:28} {show(sums[0][name]):>10}")
        return 0
    base, new = sums
    print(f"{'':28} {'base':>10} {'new':>10} {'change':>9}")
    for name in ORDER:
        if name in base and name in new:
            b, n = base[name], new[name]
            change = f"{100.0 * (n - b) / b:+.1f} %" if b else ""
            print(f"{name:28} {show(b):>10} {show(n):>10} {change:>9}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
