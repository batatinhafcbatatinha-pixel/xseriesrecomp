# Structure

A map of the tree: where things are and where to change what. Code is named by path and by function or type
(names survive edits; line numbers do not). `ARCHITECTURE.md` says how a title flows through the front end and the
runtime; `SOURCES.md` says where each part comes from. This file is
for finding code.

## Top level

| Path | What it is |
|---|---|
| `runtime/` | The runtime (`victory`): its own Rust workspace and pinned toolchain. Described below. Its own docs are in `runtime/docs/`. |
| `xsr/` | The front end (Rust). See below. |
| `third_party/tombox-pe/` | The PE parser xsr uses (copied unchanged, licence texts beside it; `SOURCES.md`). |
| `host/xsr_host.c` | Source of `xsr_host.dll`: Vulkan presentation (FSR 1.0, DLSS) and every controller (SDL3), plus a keyboard-and-mouse pad. Built by `build.py host` from this file and the `port-installer` sources. The runtime loads it at run time (`victory-hle/src/port_host.rs`): `xsr_input_start`/`_poll`/`_rumble`/`_pause` for `XSR_INPUT`, `xsr_audio_output`/`_endpoint` for the chosen output, `xsr_asio_*` for an ASIO interface (`port_input_asio_*`). Change here to give the runtime another function of `port_input`; bind it in `port_host.rs`. |
| `build.py` | Builds the pieces. Steps: `victory` (the runtime, `build/victory/victory.exe`), `host` (`build/host/xsr_host.dll`), `xsr` (`build/xsr.exe`); no step or `all` runs all three; `--help` prints the usage. Reads `XSR_TARGET`, `XSR_DEPS`, `XSR_VICTORY_DIAG`, `XSR_VICTORY_TABLES`, `XSR_PORT_INSTALLER`. `build_victory` copies the one missing data file into `runtime/` (see `SOURCES.md`), then runs cargo there. Change here to add a build step. |
| `Cargo.toml`, `Cargo.lock` | Our own workspace: only `xsr`. `runtime/` and `third_party/` are excluded. |
| `launcher.json` | What the launcher (the `port-installer` submodule) needs to know about this repository: setup script, settings page (the console model; the upscaler with DLSS mode and model; frame generation; DLSS 5 with ReShade; the quick settings: frame cap, overlay, fullscreen, mouse capture; the upscaler, frame generation and DLSS 5 need the player's files, declared with `requires_files` and shown by the launcher only when found), dependencies per OS. Change here to add a setting, together with `settings_env` in `tools/xsport/xsport.py`. |
| `tools/xsport/xsport.py` | What the launcher runs for a game (`build`, `play`, `env`): builds the runtime and xsr once, writes the plan with `xsr run --plan-only`, starts `xsr run` with the settings (`XSR_VICTORY_ARGS` and the `VICTORY_*` of the upscaler and frame generation, `settings_env`; table in `RUNTIME-SWITCHES.md`) and the port's `env.txt` (the runtime's `VICTORY_*` switches). `stage_dlss5` places and removes the DLSS 5 files beside `victory.exe`. `input_env` gives `XSR_INPUT` and `PORT_INPUT_GAME_DIR`; `stage_host` copies `xsr_host.dll`, SDL3 and the controller database from `build/host` beside `victory.exe` (`ensure_built` builds the host step when missing, and goes on without it when that fails). Change here when a setting maps to other switches. |
| `tools/padtape.py` | Records a player's controller and replays it, through `xsr run --runtime victory` (needs the diagnostics build). The input of a measured run; see `MEASURING.md`. |
| `tools/perf/framestats.py` | Reads the runtime's frame log and prints frame statistics; compares two logs. See `MEASURING.md`. |
| `tools/port-installer/` | Submodule: the launcher, and the `port_gfx`/`port_input` sources `xsr_host.dll` is built from. |
| `tests/` | Python tests that need no game: `synthetic_title.py` (front end end to end with the stand-in executable from `xsr/examples/`: inspect, plan, the launcher's build step), `pc_options.py` (the host DLL's pad and the launcher settings), `test_xsport_settings.py` (the settings that need the player's files and the DLSS 5 staging; pytest), `test_xsport_quick.py` (the quick settings: frame cap, overlay, fullscreen, mouse capture; pytest), `test_xsport_input.py` (the Input setting and the host DLL staged beside the runtime; pytest), `perf_framestats.py` (the frame-statistics tool on a made-up log). |
| `docs/` | This file, `ARCHITECTURE.md`, `SOURCES.md`, `RUNTIME-SWITCHES.md`, `MEASURING.md`. |
| `README.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md` | Overview, GPL-3.0 text, licences and authors of what the tree contains. |

Local, never committed (`.gitignore`): `build/`, `target*/`, `.local/` (launcher ports and tools), `titles/`
(optional title profiles), `victory.toml`, logs and captures.

### `xsr/src` (the front end)

| File | Owns |
|---|---|
| `main.rs` | Argument parsing and the commands `doctor`, `profiles`, `inspect`, `verify`, `run` (`--run-dir`, `--plan-only`, `--profile`; `--runtime` accepts only `victory`). `cmd_run` writes the plan and starts the runtime's `run` with `VICTORY_GAME_DIR`, `VICTORY_CACHE_DIR`, `VICTORY_DATA_DIR` and the words of `XSR_VICTORY_ARGS`. Change here to add a command or to change how the runtime is started. |
| `paths.rs` | Finds the repository (a folder with `runtime/Cargo.toml` and `xsr/Cargo.toml`) and the build outputs (`Paths`, `victory()`, `host_dir()`); reads `XSR_ROOT`, `XSR_HOST`, `XSR_VICTORY`, `XSR_WINE`. |
| `title.rs` | `inspect`, `read_imports`, `classify`: finds the manifest and main executable of a dump, reads its imports, decides the console. |
| `config.rs` | Parses `MicrosoftGame.config` and `AppxManifest.xml`. |
| `resolve.rs` | For every imported DLL and function: who answers it (title's own DLL, the host's, an API set) and what is left to the runtime's built-in modules (`missing_lines`). |
| `profile.rs` | Loads and matches optional local `titles/*.json`; `verify`. |
| `doctor.rs` | `xsr doctor`: what is installed and built. |
| `examples/` | The stand-in executable `tests/synthetic_title.py` builds. |

## `runtime/`

| Path | What it is |
|---|---|
| `apps/victory/src` | The `victory` executable. `main.rs`: commands `inspect`, `census`, `lib-exports`, `shader-info`, `translate`, `warm` (pipelines), `warm-archives` (the former archive warm), `play`, `run`, `config`. `run.rs`: starts a title (`--execute`, `--console`, `--unimplemented`, `--strict`), and the diagnostics helpers `watch`/`poke`/`diagnostics` (`VICTORY_WATCH`, `VICTORY_POKE`, `VICTORY_CRASH_SAVE`). `play.rs`: the `victory play` front end, F1 settings, F3 panel and vendor-SDK setup; `replay.rs`: frame replay commands. `native_1440p.rs`: the title's native-resolution image path. `translate.rs`: the offline batch over every shader container found (`VICTORY_ONLY`, `XSR_HASHES`, `VICTORY_FAIL_DUMP`, `VICTORY_DUMP_MATCH`, `VICTORY_EMIT_DUMP`). `census.rs`: which imports titles need and which we cover. `shader.rs`, `inspect.rs`: shader and PE surveys. |
| `apps/victory/tests` | `census.rs`, `census_unreadable.rs`. |
| `xtask/` | `cargo xtask`: repository maintenance (`policy.rs` checks that no game-derived data is committed). |
| `tools/shaderbench/` | Offline timing of one translated compute program on the card (`run.py` variants, `summarize.py`, `sass_counts.py`). |
| `docs/` | The project's own: `architecture.md`, `asset-policy.md`, `fork-ray-tracing.md`, `dlss.md` (vendor-SDK setup), `bug-journal.md`, `findings.md`, `replay.md`, `COHERENCE-REDESIGN.md` (where the newest bytes of a region live and why the earlier card-resident attempts failed), and the two fork READMEs. |
| `Cargo.toml` | Workspace; profiles `release` and `diag` (release code generation, built with the `diagnostics` feature). |
| `crates/victory-core` | `config.rs` (where user files live: `VICTORY_CONFIG`, `VICTORY_GAME_DIR`, `VICTORY_CACHE_DIR`, `VICTORY_DATA_DIR`, `VICTORY_TEST_TITLES`, `VICTORY_FIDELITYFX_DIR`; `Config`, `resolve`), `logging.rs` (`init`, `VICTORY_LOG`; debug/trace exist only with `diagnostics`), `policy.rs` (refuses writes inside the repository). |
| `crates/victory-pe` | Read-only PE32+ parser (`image.rs`), COFF import libraries (`implib.rs`: which DLL provides which API), header offsets (`layout.rs`). |
| `crates/victory-loader` | Runs the title's code natively. `prepare.rs` makes a mappable copy of the image; `windows.rs` maps it as a module and binds imports; `resolve.rs`, `thunks.rs` (32-byte stubs for unimplemented imports), `tls.rs`, `threads.rs` (thread start/exit notices), `stacks.rs` (`VICTORY_STACKS`), `publish.rs` (atomic writes into the shared cache), `console_insn.rs` + `console_insn_decode.rs` (emulation of Zen 2 instructions some PCs lack; `VICTORY_CLZERO_ASK`), `crash.rs` (vectored exception handler: names the faulting code, `XSR_PARK_FAULT`, `VICTORY_CRASH_BREAKPOINTS`), `frame_rate.rs` (frame-rate switches), `profile.rs` (host-profile helpers), `write_sites.rs` (named write sites used in diagnostics) and `descriptor_sites.rs` (the loader's half of the descriptor port, described below). Change here for loading, crashes, CPU-instruction gaps. |
| `crates/victory-formats` | Pure byte formats: `texture.rs` (console tiled texture layouts and copies), `bcpack.rs` (BC1-BC7 block unpacking; its constant tables come from the file `build.py` supplies), `xma.rs` + `xma/tables.rs` (the XMA2 audio decoder). |
| `crates/victory-game` | Title-specific container formats: `sgd5.rs` (shader database), `shaderpack.rs` (pipeline cache), `pipelines.rs` (compact pipeline states → D3D12 descriptions), `cityhash.rs`. What may be stored here is limited by the project's `docs/asset-policy.md`. |
| `crates/victory-pipeline` | `cache.rs`: content-addressed, atomically written cache of derived files (used by the shader cache). |
| `crates/victory-hle` | The console's system API, one module per area. Below. |
| `crates/victory-gpu` | Direct3D 12.x on host Direct3D 12. Below. |
| `crates/victory-shader` | RDNA2 machine code → DXIL. Below. |

### `crates/victory-loader/src`

| File | Owns | Change here when |
|---|---|---|
| `descriptor_sites.rs` | The loader's half of `VICTORY_PORT_DESCRIPTORS`: `Site`, `SITES` (six checked record stores), `apply`, `MARKS_LEN`. At load it checks each store's window by length and hash, then patches all six to mark which view-heap slots the title wrote; one bad window leaves the image untouched and the resource off. The runtime's half is `victory-gpu/src/port_descriptors.rs`. | a record store moves or has another encoding, or a patch is refused |

State after the merge of 2026-11-27: the tree above is a three-way merge of the NVIDIA-line fork on top of
the 2026-11-26 sync, with 30 commits from two more forks ported by hand. The runtime gains the vendor-SDK
upscaling and frame-generation path (`streamline.rs`, `streamline/`), the F1 menu and F3 panel in
`host/menu.rs` and `host/panel.rs`, a second queue line in `host/two_queues.rs`, indirect batch merging in
`indirect/merge.rs`, and the modules listed below. The default path is still ours; the new features have their
own switches. `cargo check --workspace --all-targets` passes, `victory-shader` has 309 passing tests, and
`victory-gpu` tests were built but not run. The first target has not been run with this tree; see
`SOURCES.md` for what was left out and `RUNTIME-SWITCHES.md` for the switches.

State after the later refactor: the runtime gains one card-memory budget (`budget.rs`, replacing the former
`vram.rs`), dirty-region texture uploads (`dirty.rs`), GPU slot feedback (`feedback.rs`), translated barrier
groups (`barriers.rs`), zero-copy windows (`zerocopy.rs`), a coherence directory for lazy landing
(`host/lazy_land/dir.rs`), a submission line (`host/fed.rs`) and the descriptor-port pair
(`port_descriptors.rs` in the GPU crate, `descriptor_sites.rs` in the loader). Each is behind its own switch
and off by default; see `RUNTIME-SWITCHES.md`.

State after the sync of 2026-12-02: new modules, each behind its own switch unless stated. In `victory-gpu`:
`title_clock.rs` (the title's `QueryPerformanceCounter`, slowed while the frame recorder holds the title; always
on, served by `victory-hle` `modules/clock.rs`), `coherence.rs` (`VICTORY_COHERENCE_CHECK`), `frametimes.rs`
(`VICTORY_FRAME_TIMES`), `work.rs` (`VICTORY_GPU_WORK`), `ram/give.rs`, `ram/owners.rs`, `ram/parked.rs`,
`ram/lazy.rs` (`VICTORY_RAM_LAZY` commit on first touch; `Done` remembers chunks committed, `VICTORY_LAZY_KNOWN`), `ram/sys.rs` (the memory census by owner and the `VICTORY_RAM=2` / `VICTORY_RAM_GIVE` cuts), `test_serial.rs`
(tests that need the process alone). `replay/play.rs` makes the runtime's castable textures castable again
(`castable`) and checks the card after each setup step. In `victory-hle`: `kernel_writers.rs`, `modules/clock.rs`,
and in `modules/files.rs` the read statistics and buffered reads (`VICTORY_READ_STATS`, `VICTORY_FILE_BUFFERED`,
`VICTORY_READ_AHEAD`). In `victory-shader/src/emit`: `wave_form.rs`, `elect.rs`, `memplan.rs`, `proven.rs`,
`bitcode/memopt.rs`, `bitcode/pipe.rs` (translation switches). New crate `crates/victory-xlat`: an offline
prototype that lifts the console's shader machine code, checks rewrites for equality and names proven forms
(`VICTORY_SHADER_PROVEN`); not used by the runtime at run time. New `tools/validate`: Python tools that read a
run's log and screenshots (`validate.py run-report`), make pad routes (`routes.py`) and health summaries.

## `crates/victory-hle`

Resolution order for every import: an implementation in `modules`, then the host if `HostPolicy` allows that DLL,
then a stub. Add an API: write an `extern "system"` function named exactly like the import and list it with
`hle_export!` in the module's `module()`; `victory census` shows what is still missing.

| File | Owns | Change here when |
|---|---|---|
| `lib.rs`, `registry.rs` | `HleResolver`, `HleModule`/`HleExport`, `registry()` | adding a module kind |
| `host.rs` | `HostPolicy`: which Windows DLLs pass through; `resolve` lets `audio_out::import` take the imports that open sound outputs | a host DLL must (not) be reachable |
| `audio_out.rs` | The game's sound on the PC: `import` binds `CoCreateInstance`, `XAudio2Create`(`WithVersionInfo`) to ours when a device, a volume or ASIO is asked for; `hooks` patches one slot of the returned objects' tables in place and acts only on `TRACKED` objects (enumerator `GetDefaultAudioEndpoint` / `GetDevice`, device `Activate`, client `Initialize` / `GetService`, render client `GetBuffer` / `ReleaseBuffer`, `CreateMasteringVoice`, the mastering voice's `SetVolume` / `GetVolume`); `VICTORY_VOLUME` (`volume_from`, `scale`); ASIO (`asio` opens the interface through the host DLL, `claim` gives it to one stream, a WASAPI stream over XAudio2's mix; `to_s16` / `to_asio` hand the mix over; WASAPI buffers are then released marked silent, and on XAudio2 `hooks::tap` is an in-place XAPO added after the title's effects on the mastering voice by `add_tap`) | the device, the volume or the ASIO route of the title's sound |
| `port_host.rs` | `xsr_host.dll` loaded at run time (`XSR_HOST_DLL`, else beside `victory.exe`), never linked; `Host` holds each function as an `Option` (input, `xsr_audio_output` / `xsr_audio_endpoint`, `xsr_asio_start` / `_has` / `_write_s16` / `_stop`), `XsrPad` its pad; `XSR_HOST_DLL_TEST` names a built DLL for the test that binds every function | binding a function of the host DLL |
| `runtime.rs` | Process-wide state (`Title`: id, storage, saves); `use_console_timers` (timer resolution, efficiency mode: `VICTORY_EFFICIENCY_MODE`) | timers, per-title state |
| `modules/mod.rs` | `all()`: the list of modules (`ffx` unless `VICTORY_FFX_TITLE=1`); declares the host upscaler interposer but leaves it unregistered | registering a module |
| `modules/bink.rs` | Intro-video playback for the container format the title asks for | a video container or playback call is missing |
| `modules/fidelityfx.rs` | The host upscaler interposer kept from the NVIDIA-line fork; the registered answer is still `ffx.rs`, and the scaling path is the vendor-SDK one in `victory-gpu/src/streamline.rs` | upscaler interposer calls |
| `modules/image_watch.rs` | Watches images the title maps so GPU copies notice changed content | a changed image shows old content |
| `modules/gameinput/dualsense.rs` | A pad of another vendor behind `VICTORY_DUALSENSE`; merged with the XInput and keyboard stand-in in `gameinput.rs` | that pad's reports |
| `modules/kernel.rs` | Console meaning of shared Windows APIs (paths, memory, pseudo handles) | a kernel32-family call behaves differently |
| `modules/xmem.rs` | `xmem.dll`: title memory (reserve, commit, physical-page pool of sections; write watching; `VICTORY_POOL_PIECE_MB`); tells `victory-gpu` about every map/unmap | address-space or section behaviour |
| `modules/d3d12x.rs` | `d3d12_xs.dll`: virtual memory, device creation, root signature serialisation; the device itself is `victory-gpu` | device creation entry |
| `modules/xg.rs` | `xg_xs.dll`: texture layout queries and tiled copies (`victory_formats::texture`) | a layout question |
| `modules/dstorage.rs` | DirectStorage factory/queues, reads into title memory (`VICTORY_DSTORAGE_RETRIES`, `VICTORY_DISK_CORES`) | loading speed, read failures |
| `modules/files.rs`, `storage.rs`, `xgamesave.rs` | Virtual drives over host folders; persistent local storage; game saves | paths, saves |
| `modules/gameinput.rs` | Input: XInput pads, keyboard stand-in pad, mouse; `port` (the host DLL's pad when `XSR_INPUT` asks: `Port` over the native `host::Host`, `DllPads` reads the DLL on its own thread, `Source::keyboard_pad` turns the stand-in pad off while the DLL makes the keyboard pad); `VICTORY_KEYS`, `VICTORY_ONE_PAD`, pad record/replay (`VICTORY_PAD_RECORD`, `VICTORY_PAD_REPLAY`, ours) | input |
| `modules/audio.rs`, `audio/capture.rs`, `apu.rs`, `dsp.rs`, `speech.rs` | Console audio hardware (command queues, Opus decoder, DSP convolution, silent speech); `VICTORY_AUDIO_CAPTURE` | audio |
| `modules/lifecycle.rs` | Window, suspend/constrain/quit sequence, relaunch (`VICTORY_WINDOW_MAX`), fullscreen (`VICTORY_FULLSCREEN`), input language (`VICTORY_IME_ENGLISH`) and mouse capture (`VICTORY_MOUSE_CAPTURE`) | window, fullscreen or life-cycle behaviour |
| `modules/display.rs`, `media.rs` | Shell display calls; Media Foundation source resolver (local files only) | |
| `modules/net.rs`, `xnetworking.rs`, `rpcrt4.rs` | Offline network: loopback only; RPC GUID calls | network calls |
| `modules/xgame.rs`, `xgameruntime.rs`, `xasync.rs`, `xuser.rs`, `xpackage.rs`, `xstore.rs`, `xsystem.rs`, `xgameui.rs` | The game runtime: ids, task queues/async blocks, one offline user, the installed package, an offline store, console identity, system dialogs | a game-runtime API |
| `modules/ffx.rs` | Our answer for the title's upscaler loader DLL (five functions); the scaling pass is `victory-gpu/src/upscale.rs` | upscaler |
| `tests/no_dll_planting.rs` | Pass-through loads only from System32 | |

## `crates/victory-gpu`

`lib.rs` lists the modules; most are `windows` only; `capture`, `passlog`, `copystat`, `profile`, `progress` exist only
in builds with the `diagnostics` feature. Decision numbers in comments (0003, 0007) name design decisions that are not kept in this tree (not found).

### The console's objects (small modules)

| File | Owns |
|---|---|
| `object.rs` | What every console graphics object starts with (function table, refcount); `Iid`, `guid`. |
| `device.rs` | `Device`: the object device creation returns, laid out as the title's inlined code expects; `VirtualMemory`. Unwritten methods log their table offset and fail: a run shows what to write next. |
| `dxgi.rs` | One adapter, one output; `VICTORY_DISPLAY_MODE`. |
| `console.rs` | `Console` (Series X unless told), `set`, `current`. |
| `fence.rs`, `query.rs`, `signature.rs`, `sampler.rs`, `root.rs` | Fences; query heaps (no results); command signatures; samplers from the console's sampler words; root signatures serialised on the host (console flags dropped). |
| `frame.rs` | Frame pacing: a clock ticking once per interval; the title's waits for origin/vblank/flip (`VICTORY_LATE_WAITS`). |
| `primitive.rs` | Rectangle lists → two triangles on the CPU. |
| `upscale.rs` | Our bilinear scaling pass for the upscaler interface (ours). |
| `streamline.rs`, `streamline/abi.rs`, `streamline/plan.rs` | Vendor-SDK upscaling and frame generation: the loaded SDK ABI, the per-frame plan (`VICTORY_DLSS*`, `VICTORY_FRAMEGEN*`), and the fetched files the player installs. `docs/dlss.md` in that tree describes the setup. Change here when upscaling, jitter or a generated frame is wrong. |
| `switch.rs`, `ab.rs` | Reads and named switches used by the A/B and menu paths (`VICTORY_AB`). Change here when a switch set is added. |
| `compose.rs` | Composes the upscaled or generated picture onto the presented image. Change here when the final image is wrong. |

### Data path of title memory

The title's GPU addresses are its CPU addresses. The card cannot read that memory, so the layer keeps host copies and
moves bytes at submission time.

```
title memory ──► host copies ──► submission ──► card ──► copy-back ──► title memory
  (xmem.rs         shadow.rs        queue.rs      host.rs   shadow.rs, host.rs relay
   in victory-hle) watch.rs         queue2.rs     (Host)
                   memory.rs        host.rs
                   inplace.rs
                   plaincopy.rs
```

| Stage | File | Owns (main names) | Change here when |
|---|---|---|---|
| Copies | `shadow.rs` | `Shadow`: the host copy of a title buffer (or a 4 MiB window of memory outside buffers). Brings ranges up to date before a submission (`refresh`, `copy`), records ranges shaders write (`gpu_writes`, `WriteSource`), puts them back (`copy_back`, `copy_back_with`, `relay_merge`, `merge_piece`). `Card`/`CardSpan`: copies that live in the card's own memory (`VICTORY_CARD_BUFFERS*`), hashed and compared on the card; `card_merge`, `card_merge_relay`. `Flights` (with `Flights::declare`): ranges that submissions in the air may write (`merge_under_writes`). `find`/`lookup`: which copy holds an address. Snapshots, window grid (`VICTORY_WINDOW_KB`). Windows are named by their ask until `VICTORY_WINDOW_UNIFY` makes an ask take a holding window (1) or union overlapping ones (2, 3); `VICTORY_WINDOW_HEAT` (also on with `VICTORY_TEXTURES=2`) keeps the windows draws ask for most in card memory. | what bytes are copied, how much, how copy-back merges; how windows are named, unified and kept on the card |
| Dirty tracking | `watch.rs` | Which title memory was written since a copy took it: kernel write watch plus a journal numbered by asking; read-only guards (64 KiB blocks, `Guards`) on physical-page views, whose first write a vectored handler takes; `writes`, `page_writes` (`VICTORY_PAGE_WRITES`), `title_memory_remapped/remapping/reading/written` (called by the runtime), `fine_refresh` (4 KiB precision, ours). The journal's page stamps are split over `VICTORY_WATCH_SHARDS` locks by runs of 16 pages; a range takes every shard it touches in ascending order and the control lock before any shard. Guarded blocks also hold pieces for lazy landing (`PAGE_NOACCESS`). | a copy misses a title write, asks the kernel too often, or shards contend |
| Address directory | `memory.rs` | Title memory by raw address for translated shaders (the 40-bit address slot): a per-64 KiB-page directory of which copy holds the page. Ours: `VICTORY_INPLACE_ADDRESS_FIX`. | shaders that dereference raw addresses |
| In place | `inplace.rs` | Title memory used as the card's memory with no copy: host heap opened on the title's pages (`Placed`, `Views`, `Refusal`, `level`, `title_memory_section/view/freeing`), the probe and census (`VICTORY_INPLACE*`), the 10-second refusal line. | trying or widening in-place memory |
| Plain copies | `plaincopy.rs` | Copies by `rep movsb` in a function of ours with a fault handler, instead of `ReadProcessMemory` (`VICTORY_COPY_PLAIN`). `host.rs::copy_mapped` is the copy entry. | the cost of copying bytes |
| Lazy memory | `lazy.rs` | Reserved host memory committed page by page on first touch (ours; `XSR_MEM_G=1`). | commit size |
| No-copy windows | `zerocopy.rs` | With `VICTORY_ZERO_COPY`: title-memory sections are committed (`xmem`) so a window or title buffer that would be a PC-memory copy is instead one buffer placed over the title's own pages, cut into runs where pages are not consecutive. Refused for shader-written memory and for memory the title wrote while a submission read it in place; level 2 also leaves card copies without a CPU side (`window_no_cpu`, `buffer_no_cpu`). | a window or buffer still gets a PC-memory copy, or a refresh runs for nothing |
| Keeping the card fed | `host/fed.rs` | `VICTORY_SUBMIT=2`: a synchronous submission (bake uploads, upscaler probe) is sent as a flight behind what is in the air and waited on by its own fence outside the submission lock; bake slot publishing waits only for the card to reach its descriptors; `CARD_WORK` is held only while taking lists and result slots (`Slots`), not while recording sends, hash and compare. `STAGES`, `LOCKS`, `line`: card idle time by submitting stage and lock waits per frame. | a synchronous submission drains the card, or the card sits idle while one stage waits for a lock |
| Submission | `queue.rs` | The title's queues: `execute_now`, `hold`/`release_held` (waits honoured list by list: `waits`, `split`, `cuts`), `present_now`, `presented`. Optional submit thread (`behind`, `VICTORY_ASYNC_SUBMIT`). | fences, ordering, present |
| | `host.rs` | `Host`: the one device and direct queue; `submit` prepares and sends a batch (`Batch`, `Step`: `Copy`, `Fill`, `Refresh`, `Run`, `GpuWrite`, `Texture`); `HostList` (a host list with its deferred CPU work); `Flight`/`CardPlan`/`RelayFetch`: submissions in the air and their landing (`relay_card_back`, `card_back`, `late`, `settle`, `blocked_by`, `stale_under_flights`); `sweep` (let-go of idle copies); `video_memory`; `shared_buffer`, `upload_buffer`; `Presenter` (copy to the window and present); `Meter::frame` (the frame-rate line every 5 s and the window caption); `card_clock_line`. The biggest file. | order of CPU work vs card work, landing, per-frame logging |
| Copy queues | `queue2.rs` | `Second`: copy queues beside the direct one, lanes `down` (fetch of shader writes) and `up` (title bytes to the card), landing buffers (`VICTORY_QUEUE2`). | moving copies off the direct queue |
| Second queue line | `host/two_queues.rs`, `queue/behind.rs` | A second line of submission beside the direct queue (`VICTORY_ASYNC_QUEUE`), with its own wake and drain path; `queue.rs` wraps the title's calls. | overlapping submission with preparation |
| Card steps and spans | `host/card_steps.rs`, `host/spans.rs`, `host/upcheck.rs` | Stages of card preparation (`VICTORY_CARD_STEPS`), card spans (`VICTORY_CARD_SPANS`) and a check that a submission reads its own copy (`VICTORY_UPCOPY_CHECK`). | a card copy is stale or a step is slow |
| Host staging | `host/aside.rs`, `host/awake.rs`, `host/place.rs`, `host/send.rs`, `host/stamps.rs`, `host/torn.rs`, `host/traffic.rs` | Small host-side steps around a submission: heap aside, card awake, copies in place, send buffers and spare space (`send.rs`: `take` lays a submission's changed ranges out in its send memory; `Own::record` writes them to the copies' card sides by copy commands, by the changed-words pass `SCATTER` and, with `VICTORY_SEND_RUNS`, by the runs pass `RUNS`), partial stamps, torn-write checks, traffic notes. | a per-submission step is missing or slow |
| F1 menu and F3 panel | `host/menu.rs`, `host/font.rs`, `host/panel.rs` | Settings chosen with F1 (upscaling, generated frames, console model, frame cap, fullscreen, mouse and input language), their saved file and restart command; the F3 statistics panel (`VICTORY_MENU_*`, `VICTORY_PANEL`). | a setting or a displayed statistic is wrong |
| Card | `cardmeter.rs` | The card is the direct queue plus the copy queues. `cardmeter.rs` times lists by kind with a timestamp at each list's start and end; `host.rs` `CardClock` counts the time the card had nothing of ours queued. | what the card's time goes to |
| Copy-back | `shadow.rs`, `host.rs` | Shader-written ranges are fetched (from the card's copies by `relay_card_back`), compared with the snapshot, merged, written into title memory (`direct_writes`, `wide_back`, `wide_merge`). `VICTORY_RELAY`, `VICTORY_LATE_WAIT*`. | what shaders wrote does not reach the title, or lands late |

### Draws, descriptors, textures

| File | Owns | Change here when |
|---|---|---|
| `barriers.rs` | The title's enhanced barrier groups: `Masks`, `Item`, `parse`, `level` (`VICTORY_BARRIERS`: unset, `native`, `merge`). Keeps sync and access bits as the title wrote them, puts buffer barriers on the host buffer holding the title's range, turns texture barriers into global ones (never their layouts) and lets the layer's indirect clamp see indirect arguments. `merge` also drops layer waits already covered. Hosts without enhanced barriers and groups that cannot be read keep the old path. | a barrier is lost, orders too little, or adds a wait the title did not ask for |
| `feedback.rs` | `VICTORY_TEXTURE_USE`: shaders mark every view-heap slot whose handle they make; three rotating host read-back buffers, `address`, `decode`, `line`. Level 1 only reports sightings; level 2 feeds `HostHeap::note_gpu_seen` to `budget`, with a 120-frame / 1500 ms grace, and re-makes a nulled slot that is seen again. A sighting is not proof of use: a handle made in an untaken branch still counts. | a texture is made idle while shaders still pick its slot by index, or a nulled slot is not made resident again |
| `budget.rs` | Replaces the former `vram.rs`: one card-memory budget for textures, buffer copies and windows (`VICTORY_TEXTURES=2`). `Class`, `State`, `plan`, `note_use`, `pass`, `admits`, `shed`, `apply_priorities`; over 92% of the card's budget, the class with the least use per byte yields down to 85%: textures go to the lowest residency (nothing is evicted), windows are shed and new windows and buffer copies are admitted only while their class is not yielding. Without the switch the old per-class limits apply. | card memory is over budget, the system pages it out, or one class takes more than its share |
| `dirty.rs` | `VICTORY_TEXTURES=2`: which subresources of a title texture a write changed. `Runs`, `Shape`, `Runs::of`, `ALL`, `MAX_PARTS`; byte runs of each level and slice in the console's layout (smallest levels first, level 0 last), so only written parts are detiled and uploaded. Plain arithmetic, tested without a device. | a streamed texture uploads its whole staging buffer, or a written level is missed |
| `port_descriptors.rs` | Renderer port #2 (`VICTORY_PORT_DESCRIPTORS=1`): `MARKS`, `on`/`wanted`, `adopt`, `mark`, `take`, `plan_parts`, `ask_due`, `check_every`, `check_budget`, `line`. Slots written by the title's patched record stores (`descriptor_sites.rs`) and by our mirroring replace the walk over every changed heap page; a write-watch fallback (default every 8 frames, 16 pages) looks for writers the patches missed. `VICTORY_PORT_DESCRIPTORS_EVERY`, `VICTORY_PORT_DESCRIPTORS_CHECK`. | a slot shows an old view after the title wrote it, or the heap-sync pass still walks every changed page |
| `list.rs` | `List`, `Allocator`: the console's command list methods; each call records on a host list; list pool (`VICTORY_LIST_POOL`); `read_back`; `ValueWait` (memory-value waits). | a list method is missing or wrong |
| `draw.rs` | `State`: draw state a list keeps; per draw: host pipeline, root arguments, copies of buffers and descriptors the draw reads, texture states. `root_view`/`root_uav` (limits), `heap_textures`/`heap_buffers` (the pass over heap slots picked by index: budgets `VICTORY_TEXTURE_STAGE_*`), declarations of shader-written ranges (`WriteSource`), mesh/scissor/barrier tests, indirect windows (`windows`). | a draw reads stale data, a draw is dropped, texture upload budgets |
| `descriptor.rs` | `Heap`: title-visible descriptor heaps (zeroed memory; handles are addresses; views 32 bytes, samplers 16); `Views`, `sync_heaps`. | descriptor layout |
| `descriptor/host.rs` | `HostHeap`: host heaps in the title heaps' order; slot *i* is made from what the title wrote at slot *i* (`mirror`, `mirror_copied`); `TextureQueue`, stale rules (`VICTORY_STALE_TEXTURES`), view copies (`VICTORY_VIEW_*`). | a slot shows the wrong or an old resource |
| `resource.rs` | Heaps and resources: `Heap`, `Resource`, `HostTexture`, placed textures (`texture_at`), depth twins (`twin_texture`), card room accounting (`room`, `targets_room_kept`, `let_go_idle`), allocator hooks (`use_allocator`, `use_page_mapper`). | texture creation, card memory budget |
| `texture.rs` | Textures the title writes itself: detile into a staging buffer (`Staging`) when memory changed (`refresh_timed`, guard/hash), `streamed_pages_written`, staging pool. | a streamed texture shows old content |
| `tiles.rs` | Levels on demand: textures that take card memory level by level (tiled resources); `VICTORY_LEVELS_*`. | card memory taken by unmapped levels |
| `ambient.rs` | The stand-in lighting estimate and its live settings (`VICTORY_AMBIENT*`, including a file read twice a second). | the lighting estimate looks wrong |
| `book.rs`, `faultbook.rs` | Books of what the layer has seen: root/slot book, faults and their logs (`VICTORY_BOOK`, `VICTORY_FAULT_BOOK*`). | a book entry or fault report is missing |
| `pool.rs`, `upload.rs`, `uploadarena.rs` | Pools of card and host objects (`VICTORY_POOL_SMALL`, `VICTORY_TEXTURE_POOL`, `VICTORY_RIPE_BLOCKS`), upload buffers and the packed upload arena (`VICTORY_UPLOAD_*`). | allocation or upload memory grows |
| `picked.rs`, `safecopy.rs`, `texback.rs`, `titlewrite.rs` | Picked buffer bytes, safe copies, texture read-backs and writes into title memory (`VICTORY_PICKED*`, `VICTORY_SAFE_COPY`, `VICTORY_TEXTURE_BACK`, `VICTORY_WRITE_SITES`). | a pick, read-back or write-back is wrong |
| `land.rs`, `list/thin.rs` | Landing of card results and thinning of host lists (`VICTORY_LAND*`, `VICTORY_THIN*`). | a landing or list shape is wrong |
| `host/lazy_land.rs` | `VICTORY_LAND_LAZY`: `dry` counts what the rule would leave, `1` leaves flagged shader writes in the card's copies until a later landing or a safety valve, `2` guards the title's pages and fetches a piece on the first title access or a runtime read (`fetch_one`/`ensure`, `Host::fetch_lazy` in `host.rs`, optional `VICTORY_LAND_HANDOFF`), `3` adds `alias_split` and card-to-card copies. `VICTORY_LAND_BATCH` fetches all held pieces of one runtime step together. Lock rules: TABLE is never held across a fetch; `NoFetch` + `held_over` for readers under a copy's `merging`/`before` locks; `fetch_lazy` waits for `QUEUE_ORDER` with `try_lock` and re-reads `TakeHoldsOrder`; the landing thread uses `land::each_or_here`. | a hang at the title's watchdog with threads in `fetch_lazy`/`fetch_one` (dump stacks with cdb `~*k`), or a title read seeing older bytes |
| | `host/lazy_land/dir.rs` | The coherence directory of level 3: `Directory`, `CardNewest`, `Holder`, `Newer`; per 64 KiB block, which copy's card side holds the newest bytes, their byte range and fence, and which other copies hold them too. Pure bookkeeping under TABLE, tested without a card. | a refresh of an overlapping copy fetches through title memory instead of copying card to card, or a holder's CPU side stays stale |
| `timeline.rs`, `timeline/hooks.rs`, `timeline/record.rs`, `timeline/report.rs` | A timeline of the title's frames and our work (`VICTORY_TIMELINE*`). | frame order or a timeline report is missing |
| `tdr.rs` | Notes on device-removed reports and driver timeouts. | a device loss needs explanation |

### Pipelines and shaders

| File | Owns | Change here when |
|---|---|---|
| `pipeline.rs` | `Pipeline`, `Shader`, `Translated`, `Builder`: the title's pipeline objects; host pipelines are made at first draw; shader containers are shared by content hash and translated once; the ray-tracing builder switches (`builder_runs`, `walk_held`, `builder_quarantined`). | what a pipeline keeps, which stages are supported |
| `pipeline/host.rs` | `HostPipeline`, `GraphicsState`: host pipeline description plus our root signature (root constants for user data, root views, static samplers, indexed heaps); `bounded_root_srvs`. | graphics state, root signature layout |
| `pipeline/make.rs` | Workers that translate and compile (`Pending`, `Queue`); wait budgets per frame (`VICTORY_PIPELINE_WAIT_MS`, `VICTORY_PIPELINE_GATE_S`); a draw whose pipeline is not ready is dropped. | pipeline stalls, dropped draws |
| `pipeline/known.rs` | `VICTORY_PIPELINE_BOOK=1`: `known-shaders.bin` and `known-pipelines.bin` beside the library, append-only in the cache folder (`book`, `flush`, `walk_shaders`, `walk_pipelines`); `prewarm` (with `VICTORY_SHADER_LEAN` 4 or more) makes up to 4000 early host pipelines in the background at a quarter of the cores before the title asks, so a draw finds them made. | the library forgets pipelines between runs, or a draw waits for a pipeline the last run already made |
| `pipeline/library.rs` | Compiled host pipelines kept on disk in the host's pipeline library (`Library`, `Blob`, `use_pipeline_cache`, `save_pipeline_cache`), and the list of title pipelines worth starting early. | pipeline cache |
| `shader_cache.rs` | Translations kept on disk, keyed by container content and translator fingerprint (`use_shader_cache`, `warm`, `build`). A field added to `HostShader` (including `wave_pairs`) must be added to `encode`/`decode`. | cache format or key |
| `indirect.rs` | Indirect execution: records copied and clamped on the card by a compute shader of ours before execution (`Clamp`, `WindowCheck`, `bounds`: `XSR_INDIRECT_BUDGET_LOG2`, `XSR_MESH_GROUPS`); `indirect/bench.rs` is an ignored measurement. | a wild indirect record hangs the card |
| `indirect/merge.rs`, `indirect/batch.rs` | Merging and batching indirect records into clamp passes (`VICTORY_INDIRECT_MERGE`, `VICTORY_INDIRECT_BATCH`, `VICTORY_INDIRECT_REST`). | an indirect record is clamped at the wrong point |

### Diagnostics

| File | Owns |
|---|---|
| `framelog.rs` | Every frame's length from counters that are never reset (`T`, `H`, `add`, `here`, `frame`): `frame times:`, `usual frame`, `long frame` lines every 5 s; thread placement on fast/slow cores (`keep_on_fast_cores`). Always compiled; on by default only with `diagnostics`. |
| `copystat.rs` | Counters (`C`) and the per-frame lines `copies per frame`, `recording per frame`, `frame account per frame`, memory lines, waits, largest ranges; memory map; `VICTORY_COPY_MODE`, `VICTORY_BARRIER_TEST`. `diagnostics` only. |
| `cardmeter.rs` | The card's time by kind of list, two timestamps per list. |
| `passlog.rs` | `XSR_PASS_LOG`: runs of draws/dispatches of listed frames. `diagnostics` only. |
| `capture.rs` | Presented frames as PNG (`VICTORY_CAPTURE*`, `XSR_CAPTURE_SLOW`), render-target dumps, a ring of recent command lines. `diagnostics` only. |
| `progress.rs` | How far each host list got on the card, readable after device loss (`VICTORY_GPU_PROGRESS`). `diagnostics` only. |
| `drvwatch.rs` | Subscribes to the display driver's entries in the system event log; logs each; the first trips `tripped()`, which turns the indirect windows off. |
| `profile.rs`, `profile/tests.rs` | Sampling profiler of the layer's threads (`VICTORY_PROFILE*`). `diagnostics` only. |
| `replay/` (`record.rs`, `play.rs`, `play/*`, `edit.rs`, `gpu.rs`, `hook.rs`, `pso.rs`, `snap.rs`, `states.rs`, `wire.rs`) | Frame replay recording and playback, divergence checks and card validation (`VICTORY_RECORD*`, `VICTORY_REPLAY_*`). | a replay diverges or cannot be inspected |

## `crates/victory-shader`

Console shader container → PC DXIL container (SM 6.6). Steps: container and native program → IR → structure → I/O
and resources → lowering → bitcode → container. Translator switches join the shader cache key (`build.rs` lists
every `VICTORY_*` the crate reads and hashes the crate's source into `VICTORY_SHADER_SOURCE_HASH`).

| File | Owns | Change here when |
|---|---|---|
| `lib.rs` | Entry points, `HwStage` | |
| `dxbc.rs`, `dxil.rs` | The DXBC container and the DXIL part (with the console's `XDAT` additions) | container parsing |
| `native.rs` | The native GFX10 programs stored in the DXIL part (`NativeProgram`, `StageIo`) | |
| `gfx10/` (`mod.rs`, `fields.rs`, `opcodes.rs`, `sp3.rs`) | Instruction boundaries, operand fields, opcode tables, text form | an unknown opcode or encoding |
| `ir.rs` | One-to-one SSA form of a program (`Inst`, `Value`, `Program`) | |
| `structure.rs` | Control-flow structurisation: EXEC masks → per-lane booleans (`Bools`, `structure_wide` for 64-lane programs on 32-lane hosts) | divergent control flow fails |
| `io.rs` | Input registers, interpolation, exports | stage inputs/outputs |
| `resource.rs` | Descriptor tracking in terms of the root signature (`RootParam`, tables, waterfall loops) | a resource is bound wrongly |
| `spill.rs` | The spilled user-data table of compute programs | |
| `bvh.rs` | CPU reference of the ray-tracing node test | |
| `emit/mod.rs` | `emit`, the translation switches (`group_sync`, `lds_bounds`, `loop_limit`, `shader_opt`, `pairs_on`, `pairs_first`), `translation_fingerprint`, `widen`, the `paired` retry | adding a switch (it must reach the fingerprint) |
| `emit/lower.rs` | IR → DXIL, one machine instruction at a time (the largest file); wave and mask lowering; its `paired.rs` child lowers a console wave as one host wave with two lanes a thread | an instruction gives wrong values |
| `emit/wave.rs`, `own_bits.rs`, `group.rs`, `threading.rs` | Whole-wave sections; wave ORs over own bits; groups of several waves with 64-lane programs as two host waves; jump threading | wave-size problems |
| `emit/intersect.rs`, `rect.rs`, `sampler.rs` | Ray-tracing node test as DXIL; the geometry shader completing rectangle lists; immediate samplers → static samplers | |
| `emit/shader.rs`, `bitcode.rs`, `bitcode/opt.rs`, `bitcode/census.rs`, `container.rs`, `validator.rs`, `host.rs` | Module under construction; LLVM 3.7 bitcode writer; exact clean-up passes; instruction census (`VICTORY_SHADER_CENSUS`); PC container and hash; `dxil.dll` validator (`VICTORY_DXIL`); host checks | output format, optimisation |
| `bitcode/range.rs`, `bitcode/remat.rs` | Float range facts that make legacy products cheaper where proved (`VICTORY_RANGE`; `Module::reduce_legacy_ranges`, run before `optimise`); inputs made again where read (`VICTORY_REMAT`, pass bit `opt::REMAT`) | exact legacy forms, live ranges of pixel inputs |
| `emit/*_tests.rs` | Tests: differential against PC-compiled HLSL (needs `VICTORY_CONSOLE_DXC`, `VICTORY_PC_DXC`), VALU, wave64 (including paired lanes and their refusals), waterfall, intersect | |

A 64-lane console wave on a 32-lane host has two forms. The older one runs it as two host waves,
each keeping lanes 0..31 or 32..63, and exchanges halves through group barriers where the program
reads across lanes. With `VICTORY_WAVE_PAIRS=1` the paired form instead runs one host wave for the
console wave: host lane n lowers console lanes n and n + 32, cross-lane reads select between the
thread's two values, branches that could split a thread are widened to the wave, and only a fence
between dependent group-shared accesses is added (no barrier inside the program). It is refused
outside compute, in a group that does not fill its console waves, at a branch that cannot be
widened, for a per-lane descriptor a joined lane path cannot choose, and for a 16-bit-float wave
sum whose tree this form does not reproduce. With `VICTORY_WAVE_PAIRS=1` it is taken before any
approximate per-half form and as a last resort where no other form takes the program;
`VICTORY_WAVE_PAIRS_FIRST=1` also tries it ahead of the barrier form.

## Other crates in short

`victory-hle` and `victory-gpu` depend on `victory-loader`, `victory-pe`, `victory-formats`; the `victory`
executable ties all crates together. `victory-loader/tests` (`load_probe.rs`, `crash_log.rs`, `title_dlls.rs`) need
the user's own files or run child processes.
