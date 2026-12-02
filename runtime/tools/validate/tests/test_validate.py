import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import health  # noqa: E402
import logstats  # noqa: E402
import routes  # noqa: E402
import shots  # noqa: E402
import validate  # noqa: E402

FRAME_LINE = ("\x1b[2m2026-12-01T03:00:32Z\x1b[0m INFO victory_gpu::host: {fps} fps, {ms} ms/frame ({prep} preparing: "
              "copies 30.7 ms 51.2 MB, textures 0.5 ms 15.5 MB; {gpu} on the GPU; 33.9 copying back 24.2 MB), "
              "{draws} draws/frame, dropped 270 without a host pipeline (0 being made) and 592 indirect")
TIMES_LINE = ("INFO victory_gpu::frame_times: frame times: {n} frames, median {med} ms, p95 {p95}, p99 {p99}, "
              "longest {mx}; {o50} over 50 ms, {o100} over 100 ms")


def sample_log(extra=()):
    lines = [TIMES_LINE.format(n=2, med=1000, p95=1000, p99=1000, mx=1000, o50=1, o100=1),
             FRAME_LINE.format(fps=1.0, ms=1000.0, prep=1.0, gpu=0.0, draws=3)]
    for ms, draws in ((100.0, 4000), (200.0, 4000)):
        n = int(5000 / ms)
        lines.append(TIMES_LINE.format(n=n, med=ms, p95=ms * 1.2, p99=ms * 1.5, mx=ms * 2, o50=n, o100=n if ms > 100 else 0))
        lines.append(FRAME_LINE.format(fps=1000 / ms, ms=ms, prep=ms / 2, gpu=ms / 4, draws=draws))
    return lines + list(extra)


class Routes(unittest.TestCase):
    def test_all_builtin_routes_build(self):
        for name in routes.list_routes():
            ev, dur = routes.build(routes.load(name))
            self.assertGreater(dur, 10, name)
            self.assertEqual(len([e for e in ev if e["t"] == 0.0 and not e["connected"]]), 3, name)
            ts = [e["t"] for e in ev]
            self.assertEqual(ts, sorted(ts), name)
            self.assertEqual(ev[-1]["buttons"], 0)
            self.assertTrue(all(-32768 <= e[k] <= 32767 for e in ev for k in ("lx", "ly", "rx", "ry")))

    def test_long_session_is_over_thirty_minutes(self):
        _, dur = routes.build(routes.load("long_session"))
        self.assertGreater(dur, 30 * 60)

    def test_no_title_names_in_routes(self):
        for name in routes.list_routes():
            text = open(os.path.join(routes.ROUTE_DIR, name + ".json"), encoding="utf-8").read().lower()
            # Words to keep out, one per line, from a local file never committed
            # (VICTORY_BANNED_WORDS); without it the check has nothing to look for.
            words = os.environ.get("VICTORY_BANNED_WORDS")
            banned = open(words, encoding="utf-8").read().lower().splitlines() if words else []
            for word in filter(None, (w.strip() for w in banned)):
                self.assertNotIn(word, text)

    def test_tape_format_matches_the_recorder(self):
        ev, _ = routes.build({"steps": [{"hold": 1, "ly": 1.0, "buttons": ["A"]}]})
        line = routes.to_jsonl(ev).splitlines()[4]
        d = json.loads(line)
        self.assertEqual(list(d), ["t", "slot", "connected", "buttons", "lt", "rt", "lx", "ly", "rx", "ry"])
        self.assertEqual((d["ly"], d["buttons"]), (32767, 0x1000))

    def test_bind_and_repeat_and_sweep(self):
        route = {"steps": [{"repeat": 2, "steps": [{"tap": "interact", "hold": 0.5, "after": 0.5}]},
                           {"sweep": 1, "axis": "rx", "amp": 1.0, "period": 1.0}]}
        ev, dur = routes.build(route, {"interact": "X"})
        presses = [e["buttons"] for e in ev if e["slot"] == 0 and e["buttons"]]
        self.assertEqual(presses, [0x4000, 0x4000])
        self.assertAlmostEqual(dur, 3.0)
        self.assertGreater(max(e["rx"] for e in ev), 30000)
        self.assertLess(min(e["rx"] for e in ev), -30000)

    def test_unknown_button_fails(self):
        with self.assertRaises(routes.RouteError):
            routes.build({"steps": [{"tap": "nope"}]})

    def test_replays_the_recorded_sample_shape(self):
        ev, _ = routes.build({"steps": [{"hold": 1, "lx": -1}]})
        self.assertEqual(min(e["lx"] for e in ev), -32768)


class Frames(unittest.TestCase):
    def test_log_windows_weighted_and_loading_excluded(self):
        p = logstats.parse_log(sample_log(["WARN no frame begun for a while (VICTORY_FRAME_STALL)"]), min_draws=1000)
        s = logstats.summarize_log(p)
        self.assertEqual(s["windows"], 2)
        self.assertEqual(s["stalls"], 1)
        # 50 frames at 100 ms and 25 at 200 ms: mean = (50*100+25*200)/75
        self.assertAlmostEqual(s["mean_ms"], 133.333, places=2)
        self.assertAlmostEqual(s["base_fps"], 7.5, places=2)
        self.assertAlmostEqual(s["prep_ms"], (50 * 50 + 25 * 100) / 75, places=2)
        self.assertAlmostEqual(s["card_ms"], (50 * 25 + 25 * 50) / 75, places=2)

    def test_ansi_is_stripped(self):
        p = logstats.parse_log(sample_log(), 0)
        self.assertEqual(p["all_windows"], 3)

    def test_percentiles_exact(self):
        rows = [(float(i), 1.0, 2.0) for i in range(1, 101)]
        s = logstats.summarize_frames(rows)
        self.assertEqual(s["p50_ms"], 50.0)
        self.assertEqual(s["p95_ms"], 95.0)
        self.assertEqual(s["p99_ms"], 99.0)
        self.assertEqual(s["frames"], 100)
        self.assertAlmostEqual(s["mean_ms"], 50.5)

    def test_frames_file_parse_comments_and_loading(self):
        rows = logstats.parse_frames_file(["# frame_ms prep_ms card_ms", "100.0 50.0 20.0", "bad", "5000,1,1", "110 60 30"])
        self.assertEqual(len(rows), 3)
        s = logstats.summarize_frames(rows)
        self.assertEqual((s["frames"], s["loading_frames"]), (2, 1))

    def test_skip_seconds(self):
        rows = logstats.parse_frames_file(["500 1 1"] * 10, skip_seconds=2.0)
        self.assertEqual(len(rows), 6)


class Health(unittest.TestCase):
    def scan(self, *lines):
        r = health.scan(list(lines))
        return {n: (s, d) for n, s, d in health.verdicts(r)}, r

    def test_clean_log_passes(self):
        v, _ = self.scan("INFO victory_gpu::tdr: GPU timeout detection (TdrLevel, TdrDelay)", *sample_log())
        self.assertTrue(all(s in ("PASS",) or s == "WARN" for s, _ in v.values()))
        self.assertFalse([n for n, (s, _) in v.items() if s == "FAIL"])

    def test_bad_signs_found(self):
        v, _ = self.scan(
            "ERROR victory_gpu::host: host GPU device removed after 3 submissions",
            "ERROR something failed with 0x8007000E",
            "WARN victory_gpu::pipeline: shader does not translate; its pipelines' draws are dropped",
            "WARN no frame begun for a while (VICTORY_FRAME_STALL)",
            "WARN a host copy of title memory is stale after its refresh, three times in a row (VICTORY_REFRESH_CHECK=1)",
            "INFO coherence check: 3 mismatches in 120 blocks checked; by owner: a=3",
            "ERROR replay GPU page fault va=0x10")
        fails = {n for n, (s, _) in v.items() if s == "FAIL"}
        self.assertEqual(len(fails), 7, fails)

    def test_streamline_noise_ignored(self):
        v, _ = self.scan("ERROR streamline: ngxResult failed out of memory device removed")
        self.assertFalse([n for n, (s, _) in v.items() if s == "FAIL"])

    def test_counters(self):
        _, r = self.scan(
            "writes behind the guards, since the start: 12 DirectStorage writes into physical pages at addresses the title had mapped (34 MB); 5 guarded 64 KiB blocks of host copies lay under them (x)",
            "pipelines failed=3 other failed=0", "coherence check: 0 mismatches in 50 blocks checked")
        self.assertEqual(r["guard_writes"], {"w": 12, "mb": 34, "g": 5})
        self.assertEqual(r["failed_nonzero"], 1)
        self.assertEqual(r["coherence"]["blocks"], 50)


def make_image(path, w, h, f):
    shots.write_png_gray(path, w, h, bytes(f(x, y) for y in range(h) for x in range(w)))


class Pictures(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def p(self, name):
        return os.path.join(self.d, name)

    def test_png_roundtrip_and_identical(self):
        make_image(self.p("a.png"), 64, 36, lambda x, y: (x * 4 + y) & 255)
        w, h, luma = shots.read_png(self.p("a.png"))
        self.assertEqual((w, h, luma[5]), (64, 36, 20))
        r = shots.compare_images(self.p("a.png"), self.p("a.png"), cols=8, rows=4)
        self.assertEqual((r["status"], r["bad_tiles"]), ("PASS", 0))
        self.assertEqual(r["psnr"], float("inf"))

    def test_global_shift_passes_local_hole_fails(self):
        base = lambda x, y: (x * 3 + y * 2) % 200  # noqa: E731
        make_image(self.p("a.png"), 128, 72, base)
        make_image(self.p("shift.png"), 128, 72, lambda x, y: base(x, y) + 8)
        make_image(self.p("hole.png"), 128, 72, lambda x, y: 255 if (40 <= x < 64 and 20 <= y < 40) else base(x, y))
        shift = shots.compare_images(self.p("a.png"), self.p("shift.png"), cols=8, rows=4)
        self.assertEqual(shift["status"], "PASS", shift)
        hole = shots.compare_images(self.p("a.png"), self.p("hole.png"), cols=8, rows=4)
        self.assertEqual(hole["status"], "FAIL", hole)
        self.assertGreaterEqual(hole["local_tiles"], 1)
        x, y, v = hole["worst"][0]
        self.assertIn((x, y), [(2, 1), (3, 1), (2, 2), (3, 2), (4, 1), (4, 2)])

    def test_size_and_count_mismatch_fail(self):
        make_image(self.p("a.png"), 32, 18, lambda x, y: 0)
        make_image(self.p("b.png"), 16, 9, lambda x, y: 0)
        self.assertEqual(shots.compare_images(self.p("a.png"), self.p("b.png"))["status"], "FAIL")
        os.makedirs(self.p("A")), os.makedirs(self.p("B"))
        make_image(self.p("A/1.png"), 16, 9, lambda x, y: 0)
        res = shots.compare_sets(self.p("A"), self.p("B"))
        self.assertEqual(res[0]["status"], "FAIL")

    def test_not_a_png(self):
        open(self.p("x.png"), "wb").write(b"hello")
        with self.assertRaises(shots.PngError):
            shots.read_png(self.p("x.png"))


class Driver(unittest.TestCase):
    def test_run_report_exit_codes(self):
        d = tempfile.mkdtemp()
        good = os.path.join(d, "good.log")
        bad = os.path.join(d, "bad.log")
        open(good, "w").write("\n".join(sample_log()))
        open(bad, "w").write("\n".join(sample_log(["ERROR host GPU device removed"])))
        self.assertEqual(validate.main(["run-report", good]), 0)
        self.assertEqual(validate.main(["run-report", bad]), 1)
        self.assertEqual(validate.main(["run-report", good, "--max-mean", "100"]), 1)
        frames = os.path.join(d, "f.txt")
        open(frames, "w").write("\n".join(f"{100 + i % 10} 50 20" for i in range(200)))
        self.assertEqual(validate.main(["run-report", good, "--frames", frames, "--max-p99", "120"]), 0)
        out = os.path.join(d, "r.jsonl")
        self.assertEqual(validate.main(["routes", "gen", "walk", "-o", out]), 0)
        self.assertTrue(os.path.getsize(out) > 100)


if __name__ == "__main__":
    unittest.main()
