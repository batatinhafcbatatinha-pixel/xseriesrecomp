#!/usr/bin/env python3
"""Validation tools: run-report, routes, frames, health, shots. See README.md."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import health  # noqa: E402
import logstats  # noqa: E402
import routes  # noqa: E402
import shots  # noqa: E402


def read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


def table(rows):
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)


def fmt(v, nd=1):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def stats_rows(s):
    keys = [("frames", "frames", 0), ("mean_ms", "mean frame ms", 1), ("p50_ms", "p50 ms", 1),
            ("p95_ms", "p95 ms", 1), ("p99_ms", "p99 ms", 1), ("p999_ms", "p99.9 ms", 1),
            ("longest_ms", "longest ms", 1), ("base_fps", "base fps", 2), ("prep_ms", "CPU prep ms", 1),
            ("card_ms", "card wait ms", 1), ("draws", "draws/frame", 0), ("card_busy_pct", "card busy %", 0),
            ("over_50", "frames >50 ms", 0), ("over_100", "frames >100 ms", 0), ("stalls", "stalls", 0),
            ("loading_frames", "loading frames", 0)]
    return [(label, fmt(s.get(k), nd)) for k, label, nd in keys if k in s]


def frame_summary(log_lines, frames_path, min_draws, skip):
    if frames_path:
        s = logstats.summarize_frames(logstats.parse_frames_file(read_lines(frames_path), skip))
        if log_lines is not None:
            p = logstats.parse_log(log_lines, min_draws)
            s["stalls"] = p["stalls"]
            if p["busy"]:
                s["card_busy_pct"] = sum(p["busy"]) / len(p["busy"])
        return s
    p = logstats.parse_log(log_lines, min_draws)
    s = logstats.summarize_log(p)
    return s


def checks_for(summary, args):
    out = []
    if not summary.get("frames"):
        out.append(("frames present", "FAIL", f"none (min draws/frame {args.min_draws})"))
        return out
    out.append(("frames present", "PASS", f"{summary['frames']:.0f}"))
    out.append(("stalls", "PASS" if not summary.get("stalls") else "FAIL", str(summary.get("stalls", 0))))
    for key, limit, label in (("mean_ms", args.max_mean, "mean ms"), ("p95_ms", args.max_p95, "p95 ms"),
                              ("p99_ms", args.max_p99, "p99 ms")):
        if limit is not None and key in summary:
            ok = summary[key] <= limit
            out.append((f"{label} <= {limit}", "PASS" if ok else "FAIL", f"{summary[key]:.1f}"))
    return out


def cmd_run_report(args):
    lines = read_lines(args.log)
    results = []
    summary = frame_summary(lines, args.frames, args.min_draws, args.skip)
    print(f"== frames ({summary.get('percentiles', 'log windows')}) ==")
    print(table([("metric", "value")] + stats_rows(summary)))
    if args.base:
        b = frame_summary(read_lines(args.base), None, args.min_draws, 0)
        if "mean_ms" in b and "mean_ms" in summary:
            print(f"vs base log: mean {b['mean_ms']:.1f} -> {summary['mean_ms']:.1f} ms "
                  f"({100 * (summary['mean_ms'] / b['mean_ms'] - 1):+.1f}%)")
    results += checks_for(summary, args)
    res = health.scan(lines)
    results += health.verdicts(res)
    if res["guard_writes"]:
        print(f"writes behind the guards: {res['guard_writes']['w']} writes, {res['guard_writes']['mb']} MB, "
              f"{res['guard_writes']['g']} guarded blocks (informational)")
    c = res["coherence"]
    if c["checks"]:
        results.append(("coherence checks", "PASS" if not c["mismatches"] else "FAIL",
                        f"{c['checks']} lines, {c['blocks']} blocks, {c['mismatches']} mismatches"))
    else:
        results.append(("coherence checks", "INFO", "none in the log (VICTORY_COHERENCE_CHECK=N not set)"))
    if args.shots:
        pairs = shots.compare_sets(args.shots[0], args.shots[1], cols=args.cols, rows=args.rows,
                                   tile_threshold=args.tile_threshold, max_bad_share=args.max_bad_share)
        results += shot_checks(pairs)
    print("\n== checks ==")
    print(table([("check", "result", "detail")] + [(n, s, d) for n, s, d in results]))
    failed = [r for r in results if r[1] == "FAIL"]
    print("\nOVERALL:", "FAIL (%d)" % len(failed) if failed else "PASS")
    return 1 if failed else 0


def shot_checks(pairs):
    out = []
    for p in pairs:
        name = os.path.basename(p["a"]) + " vs " + os.path.basename(p["b"])
        if "reason" in p:
            out.append((f"picture {name}", "FAIL", p["reason"]))
            continue
        worst = ", ".join(f"({x},{y}):{v}" for x, y, v in p["worst"][:3])
        out.append((f"picture {name}", p["status"],
                    f"mean tile {p['mean']:.1f}, bad {p['bad_tiles']}/{p['tiles']}, local {p['local_tiles']}, "
                    f"PSNR {p['psnr']:.1f} dB, worst {worst}"))
    return out


def cmd_frames(args):
    lines = read_lines(args.log or args.frames)
    s = frame_summary(lines, args.frames, args.min_draws, args.skip) if args.frames else \
        frame_summary(lines, None, args.min_draws, 0)
    print(table([("metric", "value")] + stats_rows(s)))
    res = checks_for(s, args)
    for n, st, d in res:
        print(f"{st}  {n}: {d}")
    return 1 if any(r[1] == "FAIL" for r in res) else 0


def cmd_health(args):
    res = health.scan(read_lines(args.log))
    v = health.verdicts(res)
    print(table([("check", "result", "detail")] + v))
    print("dropped without a host pipeline per frame (max):", res["dropped_per_frame_max"])
    return 1 if any(r[1] == "FAIL" for r in v) else 0


def cmd_shots(args):
    pairs = shots.compare_sets(args.a, args.b, cols=args.cols, rows=args.rows,
                               tile_threshold=args.tile_threshold, max_bad_share=args.max_bad_share)
    r = shot_checks(pairs)
    print(table([("pair", "result", "detail")] + r))
    return 1 if any(x[1] == "FAIL" for x in r) else 0


def cmd_routes(args):
    if args.action == "list":
        for n in routes.list_routes():
            r = routes.load(n)
            ev, d = routes.build(r)
            print(f"{n:16} {d:7.0f} s  {r.get('description', '')}")
        return 0
    route = routes.load(args.route)
    binds = dict(kv.split("=", 1) for kv in args.bind or [])
    events, dur = routes.build(route, binds, args.slot, args.start_delay)
    if args.action == "describe":
        print(routes.describe(events))
        return 0
    text = routes.to_jsonl(events)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"{args.out}: {routes.describe(events)}")
        print(f"run: VICTORY_PAD_REPLAY={args.out}  (diagnostics build; the clock starts at the title's first pad read)")
    else:
        sys.stdout.write(text)
    return 0


def add_thresholds(p):
    p.add_argument("--min-draws", type=float, default=1000.0, help="ignore log windows under N draws/frame (loading)")
    p.add_argument("--skip", type=float, default=0.0, help="seconds of the frames file to skip")
    p.add_argument("--max-mean", type=float)
    p.add_argument("--max-p95", type=float)
    p.add_argument("--max-p99", type=float)


def add_shot_opts(p):
    p.add_argument("--cols", type=int, default=16)
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--tile-threshold", type=float, default=12.0)
    p.add_argument("--max-bad-share", type=float, default=0.02)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run-report", help="frames + health (+ pictures) of one run")
    p.add_argument("log")
    p.add_argument("--frames", help="VICTORY_FRAME_TIMES file of the same run (exact percentiles)")
    p.add_argument("--shots", nargs=2, metavar=("A", "B"), help="two folders (or files) of pictures, base then new")
    p.add_argument("--base", help="log of the base run, for the delta line")
    add_thresholds(p)
    add_shot_opts(p)
    p.set_defaults(fn=cmd_run_report)
    p = sub.add_parser("frames", help="frame statistics of a log or a frames file")
    p.add_argument("log", nargs="?")
    p.add_argument("--frames")
    add_thresholds(p)
    p.set_defaults(fn=cmd_frames)
    p = sub.add_parser("health", help="health scan of a log")
    p.add_argument("log")
    p.set_defaults(fn=cmd_health)
    p = sub.add_parser("shots", help="compare two sets of screenshots")
    p.add_argument("a")
    p.add_argument("b")
    add_shot_opts(p)
    p.set_defaults(fn=cmd_shots)
    p = sub.add_parser("routes", help="list / describe / gen pad routes")
    p.add_argument("action", choices=["list", "describe", "gen"])
    p.add_argument("route", nargs="?")
    p.add_argument("-o", "--out")
    p.add_argument("--bind", nargs="*", help="NAME=BUTTON, e.g. interact=X")
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--start-delay", type=float, default=0.0, help="idle seconds before the route")
    p.set_defaults(fn=cmd_routes)
    args = ap.parse_args(argv)
    if args.cmd == "frames" and not (args.log or args.frames):
        ap.error("a log or --frames")
    if args.cmd == "routes" and args.action != "list" and not args.route:
        ap.error("a route name or file")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
