# tools/validate

Python 3, standard library only. Run from anywhere: `python tools/validate/validate.py <command>`
(Windows paths as `D:/...`). Tests: `python -m unittest discover -s tools/validate/tests`.

| command | what |
|---|---|
| `run-report LOG [--frames F] [--shots A B] [--base LOG0] [--max-mean/--max-p95/--max-p99 MS]` | table of frame stats + PASS/FAIL per health check (+ pictures); exit 1 on any FAIL |
| `frames [LOG] [--frames F]` | frame statistics only |
| `health LOG` | health scan only |
| `shots A B` | compare two folders of screenshots, pair by sorted name |
| `routes list` / `routes gen NAME -o out.jsonl [--bind interact=X] [--start-delay S]` / `routes describe NAME` | pad routes |

## Frame statistics
The log has one line per second (`N fps, X ms/frame (P preparing ...; G on the GPU ...)` plus
`frame times: ... p95 ... p99`); windows with fewer than `--min-draws` (1000) draws/frame (loading, menus)
are left out. Percentiles from the log are medians of the per-second ones. For exact p95/p99 run the
game with `VICTORY_FRAME_TIMES=<file>`: one line per presented frame
`frame_ms prep_ms card_ms` (card_ms = time the submitting thread waited for the card; buffered,
flushed once a second) and pass `--frames <file>`. Frames over 1 s count as loading, apart.
"stalls" = `no frame begun` watchdog lines (`VICTORY_FRAME_STALL`).

## Coherence check
`VICTORY_COHERENCE_CHECK=N` (any build): every N presented frames up to 64 copies that the refresh logic has
just answered "nothing new" are compared (first 256 bytes of one 64 KiB block) with title memory. A block that
differs in two checked frames is a persistent mismatch; the 1 s log line is
`coherence check: <persistent> mismatches in <blocks> blocks checked (<transient> transient); by owner: copy <id> <start>+<len> (card|window|plain) xN`.
It checks the CPU side the card is fed from, not the card's own bytes. Cost: a few KB read per checked frame.

## Health
Counts, with the first example line, of: device removed/hung, 0x8007000E / out of memory, GPU page
fault, panics, stalls, validation errors, stale CPU copies (`VICTORY_REFRESH_CHECK=1`), coherence
mismatches (`VICTORY_COHERENCE_CHECK=N`), shader translation failure/fallback, dropped draws, guard
errors, memory pressure. FAIL signs fail the run, WARN ones are listed. Streamline/NGX noise is ignored.

## Pad routes
`routes/*.json` are title-agnostic: steps of `hold` (sticks -1..1, triggers 0..1, buttons), `sweep`
(sine/square on a stick), `tap`, `wait`, `repeat`, `include`. Logical names (`interact`, `confirm`,
`enter_vehicle`, `sprint`, `handbrake`, `menu`...) map to XInput buttons through `bind`; rebind
per title with `--bind` or edit a copy. Built in: `walk`, `camera_sweeps`, `vehicle`, `travel`,
`transition`, `long_session` (34 min). Output is the recorder's JSONL; play it with
`VICTORY_PAD_REPLAY=<file>` (diagnostics build; its clock starts at the title's first pad read, so add
`--start-delay` if the title needs time to reach the game). Record title-specific routes with
`VICTORY_PAD_RECORD=<file>` and use the same file for A/B runs.

## Pictures
`shotwatch.ps1` takes screenshots at fixed times. `shots A B` cuts each pair in a 16x9 grid, takes the
mean luma difference per tile and flags tiles over `--tile-threshold` (12) or far above the median
tile (a local hole: missing geometry, wrong texture) — a global shift (time of day) is not flagged.
A pair fails if more than `--max-bad-share` (2%) of tiles are flagged or one tile is over 60. Frames
are not deterministic: take both sets at the same route time, and look at the worst tiles it prints
`(col,row):diff` before believing a FAIL. PNG 8-bit non-interlaced only.
