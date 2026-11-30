#!/usr/bin/env python3
"""tools/perf/framestats.py on a made-up log: no game and no runtime needed.

    python tests/perf_framestats.py
"""
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools", "perf"))
import framestats  # noqa: E402

STAMP = "2026-01-01T00:00:00.000000Z  INFO victory_gpu::"


def window(each, draws, copies_ms):
    usual = sum(each) / len(each)
    return (
        f"{STAMP}framelog: frame times: {len(each)} frames in 5.0 s: shortest {min(each)} ms, median {each[0]}, "
        f"longest {max(each)}; 0 long (over 73 ms, the usual frame of the last 64 being 33); each: "
        + " ".join(str(ms) for ms in each)
        + "\n"
        f"{STAMP}framelog: usual frame (the mean of {len(each)} not long): {usual:.0f} ms | render thread: ran 3 ms "
        f"(user 3, kernel 0); in the present call 90.0 (lines and settling 89.0, copy and show 1.0), in submit calls "
        f"2.0, in list calls 0.0, paced 0.0 | submit thread: at work 95.0 ms (user 60.0, kernel 20.0); 29 submissions, "
        f"preparing 70.0, waiting for the card 1.0; copies {copies_ms:.1f} ms 120.0 MB; copy-back 30.0 ms 10.00 MB | "
        f"card: idle 25.0 ms (24.0 behind us) | recording, all threads: 200.0 ms in 30000 calls; all submit calls 2.0 "
        f"ms | textures: refresh 5.0 ms (0.0 waiting for memory to hold still), 9 uploads | pipelines: 0 made, 0 "
        f"loaded, 0.0 ms waited | faults: 100 page, 40 guard | process: 300 user 100 kernel ms | pacing, all threads "
        f"0.0 ms | {draws} draws | 2000 MB free\n"
    )


def main():
    log = (
        "\x1b[2m" + window([33] * 150, 1, 0.0)  # a menu, with a colour code as a terminal log has
        + f"{STAMP}copystat: memory: 9000 MB private (4000 MB of it in memory; the PC has 2000 MB free)\n"
        + window([100] * 49 + [400], 4000, 40.0)
        + window([100] * 50, 4200, 60.0)
        + f"{STAMP}copystat: memory of textures: the card: 4600 MB in use of a budget of 7274 MB\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "run.log")
        with open(path, "w", encoding="utf-8") as f:
            f.write(log)

        everything = framestats.summary(path)
        assert everything["windows"] == 3 and everything["frames"] == 250, everything

        world = framestats.summary(path, min_draws=1000)
        assert world["windows"] == 2 and world["frames"] == 100, world
        assert abs(world["frame_ms_mean"] - 103.0) < 1e-9, world
        assert world["frame_ms_median"] == 100, world
        assert world["frame_ms_longest"] == 400 and world["long_frames"] == 1, world
        # The slowest hundredth of 100 frames is the one of 400 ms.
        assert abs(world["fps_1pct_low"] - 2.5) < 1e-9, world
        assert abs(world["fps"] - 1000.0 / 103.0) < 1e-9, world
        assert abs(world["copies_ms"] - 50.0) < 1e-9, world
        assert abs(world["cpu_cores_busy"] - 400.0 / 103.0) < 1e-9, world
        assert abs(world["card_busy_pct"] - 100.0 * (1 - 25.0 / 103.0)) < 1e-9, world
        assert world["private_mb"] == 9000 and "card_in_use_mb" not in world, world  # the card line comes after

        assert framestats.summary(path, min_draws=1000, skip=1)["frames"] == 50
        assert framestats.summary(path, min_draws=1000, last=1)["draws"] == 4200
        assert framestats.summary(path, min_draws=99999)["frames"] == 0

        tool = os.path.join(REPO, "tools", "perf", "framestats.py")
        out = subprocess.run([sys.executable, tool, path, path, "--min-draws", "1000"], capture_output=True, text=True)
        assert out.returncode == 0 and "+0.0 %" in out.stdout, out
        none = subprocess.run([sys.executable, tool, path, "--min-draws", "99999"], capture_output=True, text=True)
        assert none.returncode == 1, none
    print("perf_framestats: ok")


if __name__ == "__main__":
    main()
