# Measuring

How the VIctory runtime is built for measuring, how a measured run is made, what the log lines mean, and how two
logs are compared. This file describes methods and fields, not results; results belong in the notes of the change
that was measured. Switch names and defaults are in `RUNTIME-SWITCHES.md`; where the code that prints a line lives is
in `STRUCTURE.md`.

## Building

```
python build.py victory                       release build  -> build/victory/victory.exe
set XSR_VICTORY_DIAG=1 && python build.py victory    diagnostics build -> the same file
```

`build.py victory` runs `cargo build -p victory` in `runtime` with the toolchain pinned by that folder's
`rust-toolchain.toml` (rustup fetches it), into `<XSR_TARGET parent>/target-victory`, and copies the executable to
`build/victory/victory.exe`. The release and the diagnostics build write the **same output file**: build the one you
mean to run last, and say which one a log came from. The data file the build embeds is not in the repository; see
`SOURCES.md` (`XSR_VICTORY_TABLES`).

The diagnostics build is cargo's `diag` profile (release code generation, `[profile.diag]` in
`runtime/Cargo.toml`) with the `diagnostics` feature, which every crate of the runtime forwards. It adds:

- the **frame log** and **card meter** on by default (`framelog.rs`, `cardmeter.rs`; off in a plain build unless
  `VICTORY_FRAME_LOG` / `VICTORY_CARD_METER` is set), and the whole `copystat.rs` set of per-frame lines;
- the **card profile** (`VICTORY_GPU_PROFILE=1`, `gpuprof.rs`; off by default, nothing recorded when off): timestamps
  where a list begins and ends, where a draw or dispatch binds another pipeline and where our own pass (indirect
  clamp, copy, clear/resolve) begins. Every 5 s, next to the frame log, `gpu profile #n` lines give the top 25
  pipelines by card ms a frame (share of the frame by the wall clock; draws / indexed / indirect (of which mesh) /
  mesh / dispatches a frame; compute group counts min..max; whether a console wave64 program runs as two 32-lane
  host waves; render-target size; the pipeline's stages and hashes), then one `gpu profile totals` line: mesh
  programs, other draws, compute, our passes in the title's lists, the profile's sum against the meter's title-list
  total (the difference is unattributed: time the card spent between lists or on lists it could not cut), and the
  meter's send-and-hash and compare lists. A segment is wall time between two timestamps, so it includes waits
  for earlier work and the barriers recorded before the draw; the numbers are of the frames of 1.5 s ago.
- debug and trace log levels (a plain build logs info and above whatever `VICTORY_LOG` asks);
- frame capture, pass log, the sampling profiler, GPU progress markers and serial commands, the host debug layer,
  device-removed data and the software adapter, scripted keys, pad record and replay, crash breakpoints, memory
  poke/watch helpers, audio capture (see the "diag" rows of `RUNTIME-SWITCHES.md`).

The counters cost time (two atomics per landing and wait, hashes, a memory-map walk every sixth memory line, write-
watch bookkeeping). **Compare diagnostics builds with diagnostics builds**; a release number is a different
measurement. The profiler and capture change the frame and are not on during a speed measurement.

## A measured run

In general terms:

1. **Same binary and same switches.** Only the setting under test differs between two runs. Switches are read once
   at start; put them in the environment of the process, not in a file that may differ.
2. **A cache folder, warm.** The runtime keeps translated shaders (`<cache>/shaders`, keyed by container content and
   the translator's fingerprint) and its host pipeline library (`<cache>/pipelines`, saved at the end of a run;
   refused by the host if the adapter or driver differs) between runs. `xsr run --runtime victory` puts the
   cache at `<run-dir>/victory/cache` unless `VICTORY_CACHE_DIR` is set; use the same `--run-dir` for the runs being
   compared. A first run on an empty cache translates and compiles for minutes and is not a measurement; a run after
   it that ended normally is. A change to the translator or to a translation switch (see `RUNTIME-SWITCHES.md`)
   makes the shader cache cold again.
3. **A recorded controller tape.** `tools/padtape.py record <title folder>` starts the title through
   `xsr run --runtime victory` and writes every change of the four pad slots with the seconds since the title first
   read its input to `<XSR_INPUT_DIR>/rec-<date>-<time>.jsonl`; `replay <title folder> [tape]` gives the title the
   same input at the same seconds; `show` summarises a tape. Needs the diagnostics build. Replay follows the clock,
   not the screen: a run that loads slower than the recording drifts, so check where the run is (draws per frame in
   the log, a capture) before reading it.
4. **The log.** The runtime writes its log to standard error; keep it in a file (redirect the process's error
   stream). Everything below is read from that file. ANSI colour codes in it are harmless to the tools.
5. **Read the stretch, not the run.** Loading, menus and the world draw very different amounts. Pick the windows
   after the scene is entered and the caches have filled (`framestats.py --min-draws`, `--skip`, `--last`).

### What makes two runs comparable

- the same scene and the same input (the same tape, same point reached at the same moment);
- warm caches in both (shader cache, pipeline library; same cache folder or a copy of it);
- the same build (diagnostics or release), the same switches, and the same adapter and driver;
- nothing else compiling or otherwise busy on the PC: the runtime keeps threads on the fast cores of a hybrid CPU
  and its own work competes with anything else (`process: … user … kernel ms` in the usual-frame line says how many
  processors it kept busy); the PC's free memory (`MB free`, `the PC has … MB free`) similar;
- the NVIDIA driver's own shader cache for the runtime (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`) well under its 4 GB
  cap: a full one makes device creation take 20-25 s whenever the file is not in the PC's file cache, and the
  title's start-up watchdog then may end the run (an access violation writing address 0 at image +0x2215c35). The
  local run script deletes a file of that folder over 2 GB before each run; the driver makes it again;
- `VICTORY_EFFICIENCY_MODE` unset (the runtime then asks the system not to run the process at reduced speed, as it
  would for a window that is not in front);
- enough frames in the stretch compared (a window is five seconds; take many) and the same `--min-draws`.

A difference smaller than the spread between two runs of the *same* build is not a result; run the base twice.

**Card clocks on the measuring PC (2026-12-03).** The laptop card used for the tables is locked with
`nvidia-smi -lgc 300,1900` and `nvidia-smi -lmc 405,5501` for every run (`-rgc`/`-rmc` undo them). The card hung
(`0x887A0006`) within minutes whenever its memory ran at 6001 MHz under this load (1350-1900 MHz core), never in
eleven runs at 5501; and the load is latency-bound, so the core above ~1700 MHz changes little. A table number taken
at other clocks is not comparable. Run-to-run spread of the frame at these clocks: about ±3 ms; RAM ±0.4 GB.

## The log

Lines come from three places. The **frame log** (`framelog.rs`) prints every five seconds, from counters that are
never reset: each frame's length is read by difference at its present. The **frame-rate line and its companions**
(`host.rs`, `Meter::frame`) print every five seconds from counters swapped about every second, so they describe the
last second or so. The **`copystat.rs` lines** (diagnostics build) follow the frame-rate line and divide by the
frames presented since the previous such line (about five seconds). "Per frame" always means that.

### `frame times:` and `usual frame` (frame log)

```
frame times: N frames in S s: shortest A ms, median B, longest C; K long (over L ms, the usual frame of the last 64 being U); each: t1 t2 …
usual frame (the mean of M not long): T ms | render thread: … | submit thread: … | card: … | recording … | textures: … | …
long frame <number> at <seconds> s: <the same make-up for that frame>
```

- `each:` lists every frame's length in milliseconds in order. A frame is **long** if it is over
  `max(1.5 × usual, usual + 40 ms)`, the usual one being the mean of the last 64 frames that were not long. At
  most eight long frames get a line of their own per reading.
- The **usual frame** line is the mean make-up of the frames that were not long; a long frame is read against it
  column by column. Sections, separated by `|`:
  - `render thread`: processor time it ran (user, kernel); time in the title's present call, of it "lines and
    settling" (running queued lines, settling submissions) and "copy and show" (our copy to the window and the
    host's present); in submit calls; in list calls; paced (sleeping in the title's frame waits).
  - `submit thread`: time at work (user, kernel) of the submit thread that `VICTORY_ASYNC_SUBMIT` starts; then,
    summed over whichever threads submit: number of submissions, **preparing** (CPU work before sending),
    **waiting for the card**, title-memory copies (ms, MB), **copy-back** of what shaders wrote (ms, MB).
  - `card`: **idle** ms (nothing of ours queued on the card), of it "behind us" (while the submitting thread was
    working: the card waiting for the CPU); the card's time by its own clock for our send-and-hash lists, our
    compare lists and all other lists (ms in how many lists; read about a second and a half after recording).
  - `recording, all threads`: time and number of list calls on every thread; all submit calls.
  - `textures`: refresh time (of it waiting for memory to hold still), uploads recorded, staging buffers made and
    reused. `remapping`: calls, time, time waiting for readers (the runtime changing what title memory shows).
  - `pipelines`: made, loaded from the cache, milliseconds waited. `disk`: reads, MB, worker ms.
  - `faults`: page faults, guard faults. `process`: user and kernel ms of the whole process. `pacing`. `draws`.
    `MB free`: the PC's free memory. `found on a slow core`: how often each thread was found on a slow core.

### The frame-rate line and the lines after it

```
F fps, M ms/frame (C preparing: copies X ms Y MB, textures X ms Y MB; G on the GPU; B copying back Z MB), D draws/frame, dropped N without a host pipeline (P being made) and I indirect; …
```

`preparing` is the submitting side's CPU time per frame; `on the GPU` is its waiting for the card; `copying back` is
the landing of shader writes (time, MB). `dropped … without a host pipeline` counts draws and dispatches skipped
because their pipeline was not ready (a picture is then missing something). Further lines of the same reading:

- **`the card's clock per frame:`** time with nothing of ours queued (the card about N % busy by this count), how
  much of it while the submitting thread was working (the card idle behind us), and how long the submitting thread
  stood waiting for the card.
- **`copy-back landing work per frame:`** time landing shader writes, split into card fetch and merge and PC scan and
  merge, and the async submit thread's waits for landings by reason (sync, card done, value, stale, read, run,
  capacity, writes, fence).
- **`of the waiting for the card in settles, per frame, by what settled:`** the same waits by cause.
- **`the relay per frame (VICTORY_RELAY=n):`** flights landed, landings made by the thread that copies back, its
  waits (for the card with nothing to land; for fetches of card copies), and its landing time (the frame line's
  "copying back"); pieces fetched on the copy queue beside later submissions and refetched at landing.
- **`the copy queues per frame (VICTORY_QUEUE2=bits):`** (with `VICTORY_QUEUE2` on) fetches of shader writes (jobs,
  MB, ms on their queue, ms our threads stood waiting), title bytes sent up (jobs, MB, ms), how many times the
  direct queue was told to wait for a copy queue and how often and how long it stood, the landing buffers' size and
  how many sends found no room and went through the direct queue.
- **`copy-back write payload per frame`** and the lines of `shadow.rs` (`shader-write declarations per frame before
  joining`: root UAV, table UAV, raw memory and other ranges and MiB; `shader writes looked for on the CPU per
  frame`: MB compared in ranges outside buffers and in title buffers' copies, snapshotted MB).
- **`our passes over copies in the card's memory per frame:`** hash passes and compare passes of ours.
- **`texture refreshes per frame, all threads:`** time, of it waiting for another thread, for the write watch, for
  title memory to hold still.
- **`in-place refusals since start (attempts/requested bytes): reason=n/bytes …`** (every ten seconds while
  `VICTORY_INPLACE` ≥ 1) and **`title memory in place:`** windows and buffers in place (MB), and those turned down
  (view or uncommitted memory, refused by the host, over `VICTORY_INPLACE_MB`, let go because their memory changed).
  A refusal reason that counts everything says why placing did not happen; reasons include level, card policy,
  reserved or committed section, scattered views, view holes, not private, protection, budget, no host, heap
  open and buffer create.
- **`copies of title memory made in place per frame (VICTORY_COPY_PLAIN=1):`** copies by the in-place path, MB,
  how many met a page that was gone, how many were small.

### `copies per frame:` (diagnostics build)

One long line; counts are per frame.

| Field | Meaning |
|---|---|
| `N submissions` | host submissions |
| `title copies … MB` | title buffer copies and fills of upload memory run at submission (CPU copies of title bytes) |
| `refreshes … MB`, `skipped … MB` | requests to bring a copy of a buffer range up to date; those already satisfied in this submission |
| `runs … ms` | steps that may write title memory, and their time |
| `queries … ms`, `moves … ms`, `… MB unmapped` | time in kernel asks, time moving bytes, MB found unmapped |
| `page faults` | process page faults |
| `watches … ms, … MB checked, … MB unchanged` | write-watch askings and their time; MB of watched ranges checked and found unchanged |
| `fallbacks`, `guard faults` | copies that met an unmapped page; writes taken by the read-only guards on view memory |
| `textures … MB watched and changed, … MB hashed, … MB of them changed` | texture bytes detiled after a watched write; hashed; detiled after the hash changed |
| `refresh causes MB:` | why bytes were copied in refreshes: `watched dirty` (kernel write watch said so), `guarded dirty` (guard journal), `first page use`, `watch failed` (asked, no answer: whole range copied), `known unwatchable` (memory nothing can watch), `stale partial` (a page copied only in part before); `copy-back page overlap` is a secondary, **non-exclusive** cause (a page also touched by copy-back since: the echo of our own write) and overlaps the other buckets |
| `refresh compares … MB read, … MB changed, … MB plain, … ms` | with `VICTORY_REFRESH_COMPARE=1`: bytes read for comparison, bytes that differed, bytes copied plain, time |

Following lines: `recording per frame` (list calls and their time, waits for pipelines, dynamic descriptor slots
asked and refused, shader-written ranges and their snapshot and compare time, MB copied whole because memory is not
watched), `guards over several views of a page`, `frame account per frame` (time from a present to the first list
call and first submission, the tail to the present call, lists reset, processor time, what shaders wrote: time
finding pieces that differ and putting them back, texture uploads, held submissions), `copied whole …` and the
largest ranges, `waiting for the card per frame` (submissions by length of wait: under 2 ms, 2–8, 8–32, longer;
those that hand nothing back), `the card's time by what ran`, per-thread submission lines, `list calls by thread`.

### Memory lines

- **`memory:`** — `N MB private` is the process's committed private bytes (page-file usage); `(M MB of it in
  memory)` its working set; `the PC has F MB free and L MB left to commit` are physical memory available and
  commit left on the PC. Then the layer's own accounting: host copies of title memory (alive, MB, of them windows
  outside buffers), snapshot buffers kept, staging of textures, host textures (alive, MB, placed in title
  memory), and buffers made so far (upload, shared, card). **The one to watch for a run that dies of memory:** private and
  "left to commit" together.
- **`memory of textures:`** title textures with no host copy yet, host copies the host renders to or the title
  fills, let go and made again, passes that made none for lack of room, and **`the card: N MB in use of a budget of
  B MB, S MB of the PC's memory shared with it in use`**: the system's accounting for this process
  (`QueryVideoMemoryInfo`, local and non-local groups). The first two numbers are the ones `framestats.py` keeps.
- `video memory as the system counts it, …` gives both groups with budget, use, available to reserve and reserved;
  `memory kept beside the lines below` shows shader containers, translations and the pipeline library's file;
  `host copies the sweep never lets go` and `memory let go since the start` account for copies freed.
- `host copies in the card's memory: N copies M MB, …` (with `VICTORY_CARD_BUFFERS`).
- Diagnostics builds, why the refreshes copy: `refreshes took per frame: X MB never taken before, Y MB written since
  taken; written pages known only whole N, by their 4 KiB parts M` (`shadow.rs` `take_why_stats`) and `pages noted
  written whole per frame: … by a guard asking …` (`watch.rs` `whole_from_stats`). Many whole pages "by a guard
  asking" with most compared bytes equal (`carded copies compared page by page`) means view blocks left open
  (`VICTORY_GUARD_LAZY`/`HOT`/`REST`) are answered as written at every asking.
- PCIe: `nvidia-smi dmon -s t -d 1` while the title runs (rxpci: into the card, txpci: out of it, MB/s). A txpci of
  GB/s with the card's local memory near its budget means resources were placed in system memory (the overlay's
  `SHARED`); shrink `VICTORY_CARD_BUFFERS_MB`/`VICTORY_CARD_WINDOWS_MB` before blaming the copies.

### Diagnostic lines that appear only on trouble

`errors the graphics driver reported to the system since the start: N` (warn; the display driver wrote entries to
the system's event log; the paths under suspicion are then off) and `the graphics driver's entry: …` (each entry's
provider and event number); the device-removed report (`last_notes` of every list in the air; with
`VICTORY_GPU_PROGRESS` the command each list had reached); `host copies in the card's memory could not be brought up
to date …`; `no host copies in the card's memory …`.

### Lines added by the refactor

The lines below come from the changes documented in `STRUCTURE.md` and the switches in `RUNTIME-SWITCHES.md`.
"Per frame" keeps its usual meaning above. Lines for a switch appear only when that switch asks for its path.

- **`VRAM budget (VICTORY_TEXTURES=2):`** once a second before a submission: card megabytes in use and budget with the percentage, `yielding` or `within the line`; textures MB (idle/yieldable MB and uses since the last pass), buffer copies MB (sends), windows MB (binds), and MB each class was asked to give up. It is the one budget's own view, not the system's `the card:` accounting.
- **`texture refreshes of watched memory (VICTORY_TEXTURES=2):`** once a second: refreshes that detiled only the written subresources against those that detiled a whole texture, MB of title memory actually read, and MB a whole read would have read.
- **`texture use (VICTORY_TEXTURE_USE=n): shaders note the view heap slots they reach, read back once a frame; residency … it`** appears at the first read-back. It states the switch level and whether level 2's residency rule uses the sightings. A sighting is a handle a shader made, not proof that the texture was sampled: a handle in an untaken branch is still counted.
- **`texture use (VICTORY_TEXTURE_USE=n): view heap slots seen by the GPU per frame …`** once a second: mean slots a frame, the most in one frame, and the frames counted. The counters are cleared at each report.
- **`the card idle per frame by what the submitting thread was doing (VICTORY_SUBMIT=n):`** stages from `host/fed.rs` with at least 0.05 ms a frame, lock waits with times and counts, and our lists waited on by their own fence with count and ms. It says where the card stood while the submitting thread worked, not where all card time went.
- **`lazy landing per frame (VICTORY_LAND_LAZY=n):`** flagged pieces and MB compared for fetching, pieces and MB the rule left in card copies, and later fetches by cause (fence or bottom-of-pipe write, age, size), title-visible points behind landings, and landings with flights. Outside the fault modes the line says that title reads and title-write faults count 0 because the runtime cannot see them.
- **`lazy landing asker waits (maximum since previous frame report)`** (fault modes): `longest_asker_wait_ms` is the greatest wait of a thread asking for a held piece since the previous report; `askers_waiting_now` is the number waiting at the report.
- **`lazy landing by fault per frame (VICTORY_LAND_LAZY=2, VICTORY_LAND_HANDOFF=n):`** held pieces and MB, fetches by title read, title write, runtime step, age, size and copy going away, fault counts and time handling/fetching and merging, hand-off waits and time, and batched fetches (`VICTORY_LAND_BATCH`) with their piece count. Level 3 prints this line too; its label keeps the level-2 form because it is the fault part of level 3.
- **`lazy landing dry count per frame:`** (`dry` only) flagged pages on which a title write was seen and flagged pages a runtime step read. The first is a count of the title's writes inferred by the runtime, not a trace of the title's own reads.
- **`lazy landing card to card per frame (VICTORY_LAND_LAZY=3):`** card-to-card copies asked and MB, copies given up for a fetch, MB a refresh left out because a card side already held them, holder CPU sides copied from title memory, reads by copies that cannot take a card copy, runtime reads of a held block but no held byte, and the directory's current blocks and holders.
- **`zero copy (VICTORY_ZERO_COPY=n):`** every ten seconds: windows and title buffers in place with MB, sections opened as heaps with MB, asks and hits, regions by number of page runs, copies made instead, refusal reasons, ranges kept as copies because shaders write them or the title wrote while a submission read them, and runs in the air. The refusal list names the reason: not shown by a view, section reserved, too many runs, ask crosses runs, root view past its run, shaders or in-flight rewrite, or host refusal.
- **One-off `zero copy:` lines** report a section opened as a host heap, a heap the host refused to open, a range where no buffer could be placed and a copy was made instead, and (for the first 16 and then powers of two per cause) a range kept as a copy from then on. The last says whether shaders write it or the title wrote it while a submission read it in place.
- **`memory, windows:`** now carries `unified windows (VICTORY_WINDOW_UNIFY)` counts: names that took a holding window, unions made, windows and MB let go into them, those still held for a slot or list, and those the sweep let go for a holder. Its `windows by heat (VICTORY_WINDOW_HEAT)` counts give hot MB moved from PC memory to the card, cold MB moved back, and the current hot and cold windows on each side.
- **`memory, copies with no CPU side (VICTORY_WINDOW_NO_CPU=1, VICTORY_BUFFER_NO_CPU=1):`** MB in refreshes noted for sending since startup, how many refreshes, and how many copies were given a CPU side after a shader write with their MB. `VICTORY_ZERO_COPY=2` puts copies on this path without setting either switch.
- **`constants per frame: … (VICTORY_PORT_CONSTANTS_RAW=n)`** gives root constant views read in place on the card's copy, from a scratch copy made for the draw, and with no copy of that memory.
- **`  barrier calls per frame by site:`** (diagnostics build) counts title groups taken natively and as legacy barriers, pipeline syncs, title legacy barriers, `ensure_state`, clamps (including waits left out by `VICTORY_BARRIERS=merge`), card steps, sends, hash sends, compares, preludes, budget, placed copies, upcheck, memory and copy-through calls. Use it with the existing `waits for every earlier shader write, per frame:` line to see whether a wait was removed because the work was covered.
- **`memory released per frame:`** appears only when something was freed: KiB a frame decommitted from the CPU, freed by the snapshot cap and trimmed from staging, with the cumulative MiB of each.
- **`renderer port 2: the title's record store patched to tell the layer its slot (VICTORY_PORT_DESCRIPTORS)`** appears once per patched store at load. Warnings with `renderer port 2 (VICTORY_PORT_DESCRIPTORS):` mean the patch was refused: bytes not the ones expected, no room for code nearby, a store of an unexpected form or out of reach, or Windows refusing to make the image writable. Any refusal leaves all stores unpatched and the port off.
- **`renderer port 2: the title's view heap's slots are told by its record stores and our calls (VICTORY_PORT_DESCRIPTORS)`** records the adopted heap's start, slot count and number of patched stores. **`renderer port 2: another placed view heap, looked at by its pages as before`** means a later heap was not adopted; **`renderer port 2: the marked view heap went`** means the adopted heap was let go.
- **`renderer port 2 (VICTORY_PORT_DESCRIPTORS=1): not working, no store of the title's was patched`** is a frame report when the port was asked for but no patch took effect. **`renderer port 2 (VICTORY_PORT_DESCRIPTORS=1) per frame:`** gives slots told per frame (by the title's stores and our calls), takings and time, `memcpy`/`memmove` calls into the heap and records marked, fallback pages and records, and since-start totals with the six most frequent writers of records the fallback found.
- **`renderer port 2: a view record in the title's heap that no store told of (found by the fallback; made now)`** is a warning with the handle and the writer the fallback inferred; repeated sightings mean a writer the patches do not cover.
- **`preset probe: a package read (VICTORY_PRESET_PROBE)`** and **`preset probe: a package read with no output (VICTORY_PRESET_PROBE)`** appear once per distinct small package read while `VICTORY_PRESET_PROBE=1`, capped at 2000: file, offset, source and destination sizes, options, raw byte head, output byte head, and whether the two four-byte values occur. The second form means the read produced no output.
- **`no frame begun for a while (VICTORY_FRAME_STALL; -1: the submission's value is locked):`** is a warning at most twice when no new frame starts for the configured milliseconds. Its fields give the frame, stood ms, host fence signalled and reached values, held queue-order lock and `take_holds_order`, then removal context. The companion **`every thread's stack goes to …`** names the `victory-frame-stall-<n>.txt` file cdb wrote; `-1` means the submitting thread held the fence value, so that field is only a lock indicator.
- **`title pipelines known from earlier runs`** and **`title pipelines written down`** (with `VICTORY_PIPELINE_BOOK=1`) give the pipeline and shader counts found in the book at start and the pipelines appended by its next flush. **`early pipelines made before the title asked`** (with `VICTORY_SHADER_LEAN` 4 or more) gives the early list's size, how many host pipelines were made, the worker count and elapsed seconds; it is a background prewarm, not a first-run cache measurement.
- The existing **`pages noted written whole per frame:`** line now splits whole-page notes by a flush's guard batch, a written hook, notes shown elsewhere by the hook, a guard asking, and notes shown elsewhere beside the guard. Many "by a guard asking" notes still point to view blocks left open (`VICTORY_GUARD_*`); the other fields say which of our own write paths noted them.

### Write-watch lines

"kernel write-watch askings per frame" comes by size, by outcome, by caller and by duration. The total time of
the askings is usually a few askings that wait for the process's address-space lock (more than 1 ms each, little
CPU), not the number of calls or of pages: read the duration line first. Many `VirtualQuery` or
`VirtualProtect` calls on other threads at the same time make those waits (see `VICTORY_LAZY_KNOWN`). With
`VICTORY_DIRTY_CENSUS=1` a line sorts the pages found written by where they came from.

## Comparing two logs: `tools/perf/framestats.py`

```
python tools/perf/framestats.py run.log
python tools/perf/framestats.py base.log new.log [--min-draws N] [--skip N] [--last N] [--json]
```

Reads only the `frame times:` and `usual frame` pairs (five-second windows) and, from the last `memory:` and
`the card:` lines, memory figures. For the windows chosen — `--min-draws` keeps windows whose usual frame drew at
least that many draws (selects the scene), `--skip` drops the first N chosen (caches filling), `--last` keeps the
last N — it prints, for one log, or for two with the change in percent:

- from every frame in the windows: `fps`, `fps_1pct_low` (rate of the slowest hundredth), mean, median, 95th and
  99th percentile and longest frame time, `long_frames` (over 1.5 × the median) and their share of the time,
  `frame_ms_cv_pct` (the spread of frame time over its mean, how unsteady the pace is);
- from the usual-frame line, each part weighted by the frames its window stands for: `draws`, `submissions`,
  `render_in_present_ms`, `submit_at_work_ms` (user, kernel), `preparing_ms`, `copies_ms`/`_mb`,
  `copy_back_ms`/`_mb`, `waiting_for_card_ms`, `card_idle_ms`, `recording_all_threads_ms`, `list_calls`,
  `texture_refresh_ms`, `pipelines_made`, page and guard faults, process user and kernel ms;
- derived: `cpu_cores_busy` (process user + kernel per frame over the mean frame time), `card_busy_pct`
  (1 − card idle / frame);
- from the last memory lines of the stretch: `private_mb`, `resident_mb`, `pc_free_mb`, `card_in_use_mb`,
  `card_budget_mb`.

It starts nothing and needs no game. `tests/perf_framestats.py` runs it on a made-up log. Its numbers mean something
only under the conditions listed above; with one run each, say so.

## Where the card's time may go (suspects, read with the card profile)

Read the `gpu profile` lines first; each suspect says what the line would show.

1. **Wave64 programs as two 32-lane host waves** (`victory-shader/src/emit/lower.rs`, a group barrier before every
   shared-memory access; `VICTORY_WAVE_WIDE`). Shows as compute rows marked "wave64 run as two 32-lane host waves"
   with large ms and large group counts. `VICTORY_GROUP_SYNC=0` (wrong values for them) tells if the barriers are
   the cost.
2. **Loops up to `VICTORY_SHADER_LOOP_LIMIT`** (`emit/mod.rs` `loop_limit`). One pixel or compute row with a high
   ms and a small draw count; lower the limit for one run: if the row collapses, a loop that does not end by
   itself is the cost.
3. **The indirect-argument clamp** (`indirect.rs`, one compute pass per indirect draw, a UAV barrier and a state
   change before and after). Shows as the `indirect clamp pass` row: ms a frame near (indirect executions a frame)
   times the drain of the card; the rows after it show start-up waits. Windows of records (`windows`) cut it.
4. **Raw byte-addressed views** (`ByteAddressBuffer` in the translation) instead of typed ones: no direct mark in
   the profile; look at the compute and pixel rows whose time stays high with few draws and small targets.
5. **`VICTORY_LDS_BOUNDS`** (on by default; `emit/mod.rs` `lds_bounds`): a compare and select on each shared-memory
   address of wave64/compute programs; run once with `VICTORY_LDS_BOUNDS=0` and compare the compute rows.
6. **Texture and buffer reads over the bus**: host copies, windows and the in-place region of
   `VICTORY_PORT_CONSTANTS` (`port.rs`, `xmem.rs`) are shared (CPU-visible) memory the card reads across PCIe.
   Shows as pixel/vertex/mesh rows that are slow with small targets, and the copy rows; compare with the share of
   draws that read in place (`IN_PLACE_INDIRECT` in the frame log).
7. **Mesh programs with group barriers removed and 2048-group budgets** (`XSR_MESH_GROUPS`, `indirect.rs` line
   `get("XSR_MESH_GROUPS", ...)`): `mesh programs` total and rows with `indirect (mesh n)`; a budget too high makes
   empty groups that still launch.
8. **Overdraw** from passes whose depth pre-pass is dropped: pixel-heavy draw rows at the full 720p target size
   with a high ms and few draws; the same target size appearing in several rows.

<!-- xseriesrecomp: measure final dispatch arguments, not stale CPU copies. -->
### Indirect compute counts

Use a diagnostics build with `VICTORY_GPU_PROFILE=1`. The `indirect groups`
range is the minimum/maximum group product among completed dispatch records in
the interval, not a CPU prediction. `total/frame` divides completed groups by the
report's frame count; `xyz` gives component-wise extrema, not necessarily one
observed tuple. Read-backs land after the submission fence, whereas timestamp
rows retain their existing delayed collection, so short intervals can disagree.
Zero-sized active records are included; slots beyond a count buffer are excluded.
A list repeated before its read-back lands overwrites its recorded destination;
those samples are explicitly warned about and omitted until that list resets.

Compare with a second run setting `VICTORY_DISPATCH_CAP=<groups>` to a threshold
chosen from those counts. `indirect compute dispatch cap hit` identifies the
program and number of skipped source records per completed call. This is a
safety experiment that can remove legitimate work and affect subsequent passes;
a surviving run with hits is evidence of enforcement, not proof of stale arguments
or correct output. A hung submission cannot deliver its read-back. Unset the cap
to restore the existing dimension, per-dispatch and per-list limits. Profiling and
cap diagnostics allocate read-back resources and add GPU copies/transitions; they
are not free performance measurements. No runtime measurements accompany this change.
