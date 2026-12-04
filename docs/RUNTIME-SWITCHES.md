# Runtime switches

Environment variables the VIctory runtime (and the front end around it) reads that matter for behaviour, memory or
frame time. Derived from the code, each by reading its reader; run `git grep '"VICTORY_\|"XSR_' runtime`
to check for new ones.

How to read the tables:

- **Default** is the behaviour with the variable unset. "on" or "off" is the behaviour, not the value.
- Unless a row says otherwise, a switch that is **on by default** is turned off with `=0` (any other value, or none,
  leaves it on), and a switch that is **off by default** is turned on only with `=1`. Numbers are parsed in the
  unit named in the variable; an unreadable number gives the default.
- **Read in**: file and function, relative to `runtime/crates/` (`gpu` = `victory-gpu/src`, `hle` =
  `victory-hle/src`, `shader` = `victory-shader/src`, `loader` = `victory-loader/src`, `core` = `victory-core/src`).
  Almost every switch is read once, on first use, and cached for the process: change it before starting a run.
- **ours**: marked `// xseriesrecomp` in the code (added by this repository). Everything else came with the
  upstream project or its public fork.
- **diag**: compiled only in the diagnostics build (`XSR_VICTORY_DIAG=1 python build.py victory`; see `MEASURING.md`).
  In a plain release build such a variable is ignored.
- A variable in the **translation** group changes the translated shaders; those values are part of the shader cache
  key (`shader/emit/mod.rs` `translation_fingerprint`, `victory-shader/build.rs`), so changing one makes the runtime
  translate again instead of reusing the cache.

## Paths, logging, start-up

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_CONFIG` | `./victory.toml` | Config file (empty = unset). | `core/config.rs` `explicit_config_path` |
| `VICTORY_GAME_DIR`, `VICTORY_CACHE_DIR`, `VICTORY_DATA_DIR` | file, then a default folder | Title folder; cache folder (shader and pipeline caches, prepared images); data folder (saves, storage). Environment beats the file. `xsr run` sets them. | `core/config.rs` `resolve` |
| `VICTORY_TEST_TITLES` | none | Path list of titles for the ignored tests. | `core/config.rs` `resolve` |
| `VICTORY_FIDELITYFX_DIR` | none | Read into the config; nothing in this tree uses it (the module that did is not taken). | `core/config.rs` `resolve` |
| `VICTORY_LOG`, then `RUST_LOG` | `info` | Log filter. Debug and trace levels exist only in the diagnostics build; a plain build logs info and above whatever is asked. | `core/logging.rs` `init` |
| `VICTORY_SKIP_CPU_CHECK` | off | `1`: run without AVX2 (for example under CPU emulation). | `apps/victory/src/run.rs` `check_cpu_features` |
| `VICTORY_DISPLAY_MODE` | `3840x2160` | `WxH` the console reports as its display mode (640..7680 by 360..4320). | `gpu/dxgi.rs` `display_size` |
| `VICTORY_WINDOW_MAX` | work area of the screen | `WxH` limit for the title's window (shrunk keeping proportions); render targets stay as the title asks. | `hle/modules/lifecycle.rs` `window_limit` |
| `VICTORY_EFFICIENCY_MODE` | off | `1`: leave the system its efficiency-mode choice for the process; otherwise the runtime asks for full speed even when the window is not in front. | `hle/runtime.rs` `use_console_timers` |
| `VICTORY_FFX_TITLE` | off | `1`: the title's own upscaler loader DLL is loaded; otherwise the runtime answers it (**ours**). | `hle/modules/ffx.rs` `on` |
| `VICTORY_DSTORAGE_RETRIES` | 12 | How often a DirectStorage write into title memory is tried again when the kernel refuses it (0: never). | `hle/modules/dstorage.rs` `into_destination` |
| `VICTORY_DISK_CORES` | off | `slow`: the DirectStorage workers run on the slow cores of a hybrid CPU. | `hle/modules/dstorage.rs` `work` |
| `VICTORY_FAST_CORES` | on | Keeps three threads of ours (`victory-submit`, `victory-relay`, `victory-late-wait`) on the fast cores of a hybrid CPU. | `gpu/framelog.rs` `keep_on_fast_cores` |
| `VICTORY_CLZERO_ASK` | off | `1`: ask the system about the memory a CPU-instruction emulation touches every time instead of remembering. | `loader/console_insn.rs` `remembers` |
| `VICTORY_POOL_PIECE_MB` | 0 | Size in MiB of the committed sections the physical-page pool is made of (0: one reserved section per allocation). **ours** | `hle/modules/xmem.rs` `pool_piece_mb` |
| `XSR_MEM_G` | off | `1`: reserve large host allocations and commit pages on first touch (`lazy.rs`). With it on, one title stopped in its own fatal-error path (measured once); not the default. **ours** | `gpu/lazy.rs` `enabled` |
| `VICTORY_LAZY_TEXTURES` | on | Host texture copies are made at first use, not when the title creates the texture. | `gpu/resource.rs` `lazy` |
| `VICTORY_LAZY_PRELUDE` | on | The host list's prelude objects are made when needed, not with the list. | `gpu/host.rs` `lazy_prelude` |

## Title-memory copies: what is refreshed, and how it is found

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_CARD_BUFFERS` | on | Large title buffers get a copy in the card's own memory (hashed and compared on the card) instead of only a PC-memory copy. | `gpu/shadow.rs` `cards` |
| `VICTORY_CARD_BUFFERS_MIN_MB`, `VICTORY_CARD_BUFFERS_MB` | 1, 1024 | Smallest buffer that gets a card copy, and the total of card copies, in MiB. | `gpu/shadow.rs` `card_limits` |
| `VICTORY_CARD_ROOM_FOR_BUFFERS` | on | Card copies keep room for render targets and give back the room of a copy turned down. | `gpu/shadow.rs` `card_room_kept_on` |
| `VICTORY_CARD_ROOM_FOR_TARGETS_MB` | 3072 (max 8192) | Card memory kept for render targets, MiB. | `gpu/resource.rs` `targets_room_kept` |
| `VICTORY_CARD_WINDOWS_MB` | 0 | Card memory for the copies of memory outside buffers (windows), MiB. | `gpu/shadow.rs` `window_card_most` |
| `VICTORY_CARD_REHASH_RUNS` | off | `1`: hash the pieces of ranges sent up in one pass; `alt`: alternate every 20 s. | `gpu/host.rs` `rehash_runs` |
| `VICTORY_WINDOW_KB` | 4096 | Grid of the windows of memory outside buffers: a power of two from 64 to 4096 KiB. | `gpu/shadow.rs` `window` / `grid` |
| `VICTORY_WINDOW_TAILS` | off | With a grid under 4096: tails of a cell get their own window. | `gpu/shadow.rs` `tails` |
| `VICTORY_ASK_ONCE` | on | Ask the write watch once per submission for all ranges, not once per range. | `gpu/watch.rs` `once` |
| `VICTORY_PAGE_WRITES` | `guards` (bit 1) | What a write the guards do not see does once its bytes are there: `0` nothing (counted), `guards` open guarded blocks, `1` also make texture slots due, `slots` only the latter, `all` also for plain reads. | `gpu/watch.rs` `page_writes` |
| `VICTORY_REFRESH_4K` | off | Refresh at the kernel's 4 KiB granularity instead of 64 KiB blocks (a second journal of stamps). **ours** | `gpu/watch.rs` `fine_refresh` |
| `VICTORY_REFRESH_COMPARE` | off | Read each refresh range, compare with the host copy and write only differing runs (falls back to a plain copy when over about a quarter changed). Disabled with `VICTORY_COPY_MODE=none`. **ours** | `gpu/shadow.rs` `compare_refresh` |
| `VICTORY_REFRESH_SPLIT` | off | Cut big refreshes into 1 MiB pieces run on the kept threads. **ours** | `gpu/host.rs` `refresh_split` |
| `VICTORY_REFRESH_ONCE` | off | What the title's other threads write into a range while its submission is being prepared is taken by the next submission, not by a later step of this one. | `gpu/host.rs` `refresh_once` |
| `VICTORY_REFRESH_CHECK` | off | After a refresh, look for copies found stale and say so (costs about 100 ms a frame). | `gpu/shadow.rs` `refresh_check` |
| `VICTORY_WIDE_REFRESH` | off | Spread refresh copies over the threads kept for snapshots. | `gpu/host.rs` `wide_refresh` |
| `VICTORY_JOIN_COPIES` | off | Join adjacent copies into one. | `gpu/host.rs` `join_copies` |
| `VICTORY_COPY_MODE` | guarded | `plain`: copy without the mapped-page guard; `none`: skip copies (both for timing only). diag, **ours** | `gpu/copystat.rs` `mode` |
| `VICTORY_COPY_PLAIN` | off | Copy title memory in place with a fault handler instead of through the kernel (`ReadProcessMemory`). | `gpu/plaincopy.rs` `on` |
| `VICTORY_COPY_ASK` | off | Ask whether a destination is committed before copying, as before. | `gpu/host.rs` `copy_mapped` |
| `VICTORY_DIRECT_WRITES` | on | Put shader-written pieces back into title memory directly. | `gpu/host.rs` `direct_writes` |
| `VICTORY_VIEW_GUARD` | on | All views of a guarded page are guarded together. | `gpu/watch.rs` `view_guard` |
| `VICTORY_VIEW_KNOWN` | off | Remember a block's view state until the runtime maps or unmaps it (avoids `VirtualQuery`). | `gpu/watch.rs` `view_known` |
| `VICTORY_VIEW_ASK`, `VICTORY_GUARD_ASK` | off | Ask the kernel for a watch on view memory anyway. | `gpu/watch.rs` `known_view` |
| `VICTORY_GUARD_HOLES` | on | A range that begins in an unmapped block is judged by the first mapped pages (`0`: by the first address only). | `gpu/watch.rs` `is_view` |
| `VICTORY_UNWATCHED_FRAMES` | 1 | Every N frames a buffer in unwatched memory is looked at. | `gpu/draw.rs` `heap_buffers` |
| `VICTORY_SWEEP` | on | Let go of idle copies. | `gpu/host.rs` `sweep` |
| `VICTORY_KEEP_SNAPSHOTS` | off | Keep snapshots between submissions. | `gpu/shadow.rs` `keeps` |
| `VICTORY_KEEP_SNAPSHOTS_MB` | 256 | Cap of kept snapshots, MiB. | `gpu/shadow.rs` `kept_most` |
| `VICTORY_SNAPSHOT_SLABS` | on | Snapshot only the pieces a declared range touches. | `gpu/shadow.rs` `snapshot_slabs` |
| `VICTORY_SNAPSHOT_THREADS` | on | Take snapshots on the kept threads. | `gpu/shadow.rs` `snapshot_threads` |
| `VICTORY_SCRATCH_POOL` | on | List scratch chunks are pooled. | `gpu/host.rs` `scratch_pool` |
| `VICTORY_LIST_POOL` | on | Host lists that have run are used again. | `gpu/list.rs` `pools` |
| `VICTORY_STAGING_POOL` | on | Texture staging buffers are reused. | `gpu/texture.rs` `staging_buffer` |
| `VICTORY_FILL_WAIT` | on | `0`: fills of upload memory never wait for earlier flights (bytes from before are used). **ours** | `gpu/host.rs` `never` |
| `VICTORY_COMMITTED_QUERY` | off | Ask the system whether memory is committed by a walk instead of by page. | `gpu/texture.rs` `by_query` |
| `VICTORY_MAPPED_BY_PAGE` | off | Count mapped bytes by page without the walk. | `gpu/texture.rs` `mapped_bytes` |
| `VICTORY_ADAPTIVE` | 1 on `development`, off on `main` | 1: title memory is classed by what it does (hot, cold, read-only after load, card-owned); quiet blocks are guarded once and left out of the write-watch askings, and each copy keeps a change counter per 64 KiB block so a refresh over unchanged blocks walks nothing (one test scene: memory checked per frame 3 GB -> 0.44 GB, CPU prep −15%). 2: also opens runs of view blocks written every frame together (no gain measured). Line "adaptive per frame" every 5 s. | `victory-gpu/src/adapt.rs`, `shadow.rs`, `watch.rs` |
| `VICTORY_ALIAS_VIEW` | 1 on `development`, off on `main` | 1: a placed texture view that shares memory with another in a castable format is read through that one, with no host copy (one test scene: frame −6% in four of five pairs, memory unchanged). | `victory-gpu/src/resource.rs`, `descriptor/host.rs`, `draw.rs` |
| `VICTORY_RAM` | 1 on `development`, off on `main` | 1: title memory commits of 1 MiB or more are only reserved and committed 64 KiB at a time on first touch (one test scene: process private bytes −1.35 GB, frame and picture unchanged). `VICTORY_RAM_LAZY=0` turns the lazy commit off. `VICTORY_RAM_CENSUS=1` (its own switch only, a measuring tool: each pass walks the address space for about a second and frames stall behind it) prints a line every 5 s splitting private bytes by owner. `VICTORY_RAM_WINDOWS`, `_IDLE`, `_TRIM`: measured with no gain, separate switches. | `victory-gpu/src/ram/`, `victory-hle/src/modules/xmem.rs` |

## Copy-back of shader writes, flights, queues

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_RELAY` | on, stage 2 | Landing of shader writes by a separate thread beside the submitting thread. `0` off, `1` stage 1 (waits for everything in the air), `2` stage 2 (waits only for flights that declared the memory). Off while snapshots are kept. | `gpu/shadow.rs` `relay`; `gpu/host.rs` `relay`, `relay_exact` |
| `VICTORY_LATE_WAIT` | stage 3 with the relay, else 0 | Stage of late waiting for the card (`1`, `2`, `3`); `0` waits at each submission. Forced to 0 by `VICTORY_GPU_TIMING`. | `gpu/host.rs` `late_stage` |
| `VICTORY_LATE_WAIT_LISTS` | 256 | Most lists in the air. | `gpu/host.rs` `late_most` |
| `VICTORY_LATE_WAIT_WRITES` | on | A memory-value write is settled when the card has run it, not when sent. | `gpu/host.rs` `late_writes` |
| `VICTORY_LATE_WAITS` | off | `1`: the title's frame waits sleep to the next tick, as before. | `gpu/frame.rs` `wait` |
| `VICTORY_ASYNC_SUBMIT` | off | A thread of ours prepares and sends submissions. Needs late waiting and waits cut by list. | `gpu/queue.rs` `behind` |
| `VICTORY_ASYNC_PRESENT` | off | The present runs behind the present call. Needs `VICTORY_ASYNC_SUBMIT`. | `gpu/queue.rs` `present_behind` |
| `VICTORY_QUEUE_WAIT` | on | Queues wait for fences (`0`: every submission runs when made). | `gpu/queue.rs` `waits` |
| `VICTORY_SPLIT_WAITS`, `VICTORY_CUT_WAITS` | on | Waits honoured list by list (`0`: whole submissions held). | `gpu/queue.rs` `split`, `cuts` |
| `VICTORY_WAIT_FORCE` | on | A present runs what queues still hold. | `gpu/queue.rs` `forces` |
| `VICTORY_WAIT_ASK` | off | Ask whether a wait's address is committed first. | `gpu/list.rs` `holds` |
| `VICTORY_CUT_WRITES` | off | Memory-value writes cut submissions. | `gpu/list.rs` `value_written` |
| `VICTORY_QUEUE2` | 0 | Bits: 1 fetch of shader writes on a copy queue, 2 title bytes sent up on a copy queue. | `gpu/queue2.rs` `bits` |
| `VICTORY_QUEUE2_LANDING_MB` | 96 | Landing buffers for the "up" lane, MiB. | `gpu/queue2.rs` `landing_most` |
| `VICTORY_QUEUE2_REFETCH` | on | Pieces fetched beside later flights are fetched again at their landing. | `gpu/host.rs` `refetch` |
| `VICTORY_CARD_FETCH_INFLIGHT`, `VICTORY_CARD_FETCH_INFLIGHT_MB` | off, 64 | With the relay: card pieces are fetched inside their flight; MiB of slots. | `gpu/host.rs` `inflight_fetch`, `inflight_fetch_bytes` |
| `VICTORY_WIDE_BACK` | on | Copy-back snapshots and compares on several threads. | `gpu/shadow.rs` `wide_back` |
| `VICTORY_WIDE_MERGE` | off | Merge pieces on eight threads. | `gpu/host.rs` `wide_merge` |
| `VICTORY_BACK_CHANGED_ONLY` | off | Write back only the byte runs that differ from title memory. **ours** | `gpu/shadow.rs` `changed_only` |
| `VICTORY_BACK_OWN_VIEW` | off | Write copy-back through our own view and note pages current without opening guards. | `gpu/inplace.rs` `back_own` |
| `VICTORY_MERGE_GAP` | 0 (max 64) | Join changed runs closer than this many bytes. | `gpu/shadow.rs` `merge_gap` |
| `VICTORY_MERGE_RUNS` | 512 | Most changed runs a flight's merge looks at before settling the flights. | `gpu/host.rs` `stale_under_flights` |
| `VICTORY_MERGE_RACE` | off | Log title bytes about to be put back to older values (logging only). | `gpu/shadow.rs` `merge_race_on` |
| `VICTORY_WRITE_SKIP` | on | Do not declare ranges of shaders that cannot store to buffers. | `gpu/draw.rs` `write_skip` |
| `VICTORY_READ_BACK` | on | Texture-to-buffer copies (read backs) are recorded. | `gpu/list.rs` `read_back` |
| `VICTORY_CONSTANTS_FROM_COPY` | on | Constant views in tables are bound to their host copy instead of being filled from title memory. | `gpu/draw.rs` `constants_from_copy` |
| `VICTORY_ROOT_VIEW_MB`, `VICTORY_ROOT_UAV_MB` | no limit | Cap (MiB) of a root view / root UAV declaration. | `gpu/draw.rs` `root_view`, `root_uav` |
| `VICTORY_ROOT_SRV_DIRECT` | off | Set (any value): root SRVs are root descriptors again instead of bounded views. | `gpu/pipeline/host.rs` `bounded_root_srvs` |
| `VICTORY_INDIRECT_CARD_BUDGET` | on | The indirect clamp's budget lives in card memory. | `gpu/host.rs` `card_budget` |
| `VICTORY_INDIRECT_WINDOW`, `VICTORY_INDIRECT_WINDOW_CHECK` | off, off | Indirect draws in windows (clamped together); and a check that compares clamps. Windows turn off after the first driver error `drvwatch` sees. | `gpu/draw.rs` `windows`; `gpu/indirect.rs` `window_check` |
| `XSR_INDIRECT_BUDGET_LOG2`, `XSR_MESH_GROUPS` | 27 (10..31), 65535 (1..65535) | A list's budget of threads (2^N) for indirect execution; groups per indirect mesh dispatch. Lower them where a list outlasts the driver's timeout. **ours** | `gpu/indirect.rs` `bounds` |
| `VICTORY_SERIAL_COMMANDS` | off | A barrier before every noted command so commands never overlap on the card. diag, **ours** | `gpu/host.rs` `note` |
| `VICTORY_INPLACE` | 0 | Title memory as card memory with no copy: `1` windows outside buffers, `2` also title buffers. | `gpu/inplace.rs` `level` |
| `VICTORY_INPLACE_MB` | 4096 | Most title memory in place at once. | `gpu/inplace.rs` `most` |
| `VICTORY_INPLACE_SECTIONS` | off | Windows that are one run of one committed section share a heap opened once per section (needs `VICTORY_INPLACE` 1 or 2 and `VICTORY_POOL_PIECE_MB`). **ours** | `gpu/inplace.rs` `sections_on` |
| `VICTORY_INPLACE_TELL` | off | Shader writes into placed memory are told to the write journal, so other copies of the pages refresh. **ours** | `gpu/inplace.rs` `tell_on` |
| `VICTORY_INPLACE_ADDRESS_FIX` | off | Raw-address directory offsets include a placed buffer's leading bytes. **ours** | `gpu/memory.rs` `resource_offsets` |
| `VICTORY_INPLACE_PROBE`, `VICTORY_INPLACE_PROBE_MB`, `VICTORY_INPLACE_CENSUS_SECS` | 0, 64, 540 | What this PC's driver makes of the two heap openings (`1`, `2`); probe size; seconds until a late census (the late census is **ours**). | `gpu/inplace.rs` `probe_level`, `tick` |

## Textures, descriptors, card memory

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_TEXTURE_STAGE_MB`, `VICTORY_TEXTURE_STAGE_MS` | 192, 250 | Texture memory staged per frame (MiB) and the time a frame may spend on it. | `gpu/draw.rs` `heap_textures` |
| `VICTORY_TEXTURE_CATCHUP` | on | A backlog of 1024 or more due slots gets three times both budgets. | `gpu/draw.rs` `heap_textures` |
| `VICTORY_EARLY_TEXTURES_MS`, `VICTORY_BAKE_TEXTURES_MS` | 12, 1500 | Time budgets of early runs and of baking passes. | `gpu/draw.rs` `early_budgets` |
| `VICTORY_HEAP_TEXTURES` | on | The pass over textures picked by heap index. | `gpu/draw.rs` `heap_textures` |
| `VICTORY_HEAP_RECHECK`, `VICTORY_WATCHED_RECHECK` | on | Look again at textures after upload; recheck watched memory at every look. | `gpu/draw.rs` `heap_recheck`, `watched_recheck` |
| `VICTORY_FULL_CARD_PASS` | on | When the card has no room, the pass still visits every texture (to let go of those whose memory went). | `gpu/draw.rs` `full_card_pass` |
| `VICTORY_REUPLOAD_WHEN_FULL` | on | Textures with a host copy are brought up to date while the card is full. | `gpu/draw.rs` `reupload_when_full` |
| `VICTORY_CARD_ACCOUNTING` | off | Log the card accounting of textures. | `gpu/draw.rs` `card_accounting` |
| `VICTORY_TEXTURE_BUDGET_MB` | none | Limit on host texture copies' bytes (replaces the share-of-budget rule). | `gpu/resource.rs` `room` |
| `VICTORY_TEXTURE_ROOM_PERCENT` | 90 (50..97) | Share of the card's budget host texture copies may fill. | `gpu/resource.rs` `room_percent` |
| `VICTORY_TEXTURE_SWEEP` | on | Idle host copies of textures are let go (after `IDLE_FRAMES`). | `gpu/resource.rs` `let_go_idle` |
| `VICTORY_TEXTURE_NO_WAIT` | on | A texture refresh does not wait for the runtime to finish remapping; it reads through the kernel or leaves it for the next refresh. **ours** | `gpu/texture.rs` `no_wait` |
| `VICTORY_TEXTURE_GUARD` | on | Guards on textures; a texture that changed unseen is hashed for a while. | `gpu/texture.rs` `refresh_timed` |
| `VICTORY_PARTIAL_FRAMES` | 8 | A partly mapped texture is looked at again every N frames. **ours** | `gpu/texture.rs` `refresh_timed` |
| `VICTORY_TEXTURE_COPY` | off | Read texture memory through a copy instead of in place. | `gpu/texture.rs` `through_copy` |
| `VICTORY_STREAMED_TEXTURES` | on | The runtime's notice of streamed pages written makes textures due. | `gpu/texture.rs` `streamed_pages_written` |
| `VICTORY_STALE_TEXTURES` | start rule | `0` never make slots stale; `overlap` where spans overlap; otherwise where the new view starts. | `gpu/descriptor/host.rs` `stale_rule` |
| `VICTORY_TABLED_TEXTURES` | off | `1`: slots read through tables stay in the index queue. | `gpu/descriptor/host.rs` `tabled_out` |
| `VICTORY_KEEP_VIEWS` | on | A slot keeps the old view until the new one is made. | `gpu/descriptor/host.rs` `keep_views` |
| `VICTORY_MADE_FAST` | on | Answer for a made, unchanged slot without the lock. | `gpu/descriptor/host.rs` `made_fast` |
| `VICTORY_VIEW_EXTENT` | on | A buffer view is refreshed in the host copy its slot shows. | `gpu/descriptor/host.rs` `view_extent` |
| `VICTORY_VIEW_OWN_COPY` | on | A buffer view off its buffer's elements gets a copy of its own bytes. | `gpu/descriptor/host.rs` `own_copy_on` |
| `VICTORY_VIEW_INLINE` | on | Constant and placed-memory views are named whole in their records. | `gpu/descriptor.rs` `inline` |
| `VICTORY_HEAP_SYNC`, `VICTORY_HEAP_SYNC_PAGE` | on, on | Mirror descriptor records the title copies directly into shader-visible heaps (raw CPU copies leave only the write watch to show which slots changed); and do it by page. | `gpu/descriptor.rs` `sync_heaps`, `page_at_once` |
| `VICTORY_HEAP_SYNC_TABLES` | off | That pass also mirrors slots draws read through tables. | `gpu/descriptor/host.rs` `sync_tables` |
| `VICTORY_PLACED_FILLER` | off | Filler fields stay in a placed texture's key. | `gpu/resource.rs` `texture_at` |
| `VICTORY_DEPTH_TWINS` | on | Colour twins for depth textures with unordered access: `0` none, `stencil`, `nodepth` (see `resource.rs` `twin_texture`). | `gpu/resource.rs` `twin_texture` |
| `VICTORY_ALIAS_COPY` | on | Textures that alias memory with another view are found and copied between; `1`: only single-level, single-layer. | `gpu/resource.rs` `alias_of` |
| `VICTORY_LEVELS_ON_DEMAND` | off | Textures take card memory level by level (tiled resources, tier 2). | `gpu/tiles.rs` `wanted` |
| `VICTORY_LEVELS_MIN_KB` | 1024 (min 64) | Smallest texture made this way. | `gpu/tiles.rs` `floor` |
| `VICTORY_TILES_TEST_CARD` | off | Tile test uses the real card. Test only. | `gpu/tiles.rs` `Rig::new` |

## Pipelines and shader cache

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_PIPELINE_WAIT_MS` | 500 | Waiting for host pipelines allowed per frame, over all threads; past it a draw whose pipeline is not ready is dropped. | `gpu/pipeline/make.rs` `wait_budget` |
| `VICTORY_PIPELINE_WAIT_SHARED` | on | That budget is shared by all threads. | `gpu/pipeline/make.rs` `shared_budget` |
| `VICTORY_PIPELINE_GATE_S` | 120 | Seconds of loading during which waiting is bounded (0: none). | `gpu/pipeline/make.rs` `loading_left` |
| `VICTORY_LIBRARY_MAP`, `VICTORY_LIBRARY_HANDLE`, `VICTORY_LIBRARY_TRIM` | on | The pipeline library file is mapped; the handle stays open; the mapping is trimmed after loading. | `gpu/pipeline/library.rs` `mapped`, `holds`, `trim` |
| `VICTORY_LIBRARY_LOCK` | off | One library call at a time. | `gpu/pipeline/library.rs` `one_call` |
| `VICTORY_SKIP_PIPELINES` | none | diag: comma list of shader hashes whose pipelines are not made. | `gpu/pipeline.rs` `skipped_shader` |
| `VICTORY_SHADER_SAVE` | none | Folder where each shader is saved as given and as translated. | `gpu/pipeline.rs` `translated` |
| `VICTORY_BVH_BUILDER` | off | The ray-tracing structure builder pipelines run. | `gpu/pipeline.rs` `builder_runs` |
| `VICTORY_BVH_HOLD`, `VICTORY_BVH_QUARANTINE` | off | Hold back dispatches of programs that walk the structures; quarantine the builder's output copy. | `gpu/pipeline.rs` `walk_held`, `builder_quarantined` |
| `VICTORY_RT_RESOLVE`, `VICTORY_ACTIVATE_RAYS` | off, on | Make the ray-tracing resolve pipelines (also on with the builder); `0` leaves one named screen-probe pass out. | `gpu/pipeline/make.rs` `without_structures`, `too_dear` |
| `VICTORY_PROBE_RAYS` | off | **ours**: with the builder off, make and run the programs that test ray nodes; every node test answers as against an empty structure, so the title's own miss result replaces stale probe output. Also keeps `VICTORY_BVH_HOLD` dispatches and defeats `VICTORY_ACTIVATE_RAYS=0`. **diag**: logs binds and translated program count. | `shader/emit/mod.rs` `probe_rays`; `gpu/pipeline/make.rs` `too_dear`; `gpu/pipeline.rs` `walk_held`; `gpu/draw.rs` `host_word` |
| `VICTORY_MESH_OUTPUT_STRICT` | off | Mesh shaders whose outputs pass 32 KiB are refused. | `shader/emit/lower.rs` `mesh_prologue` |

## Translation (part of the shader cache key)

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_GROUP_SYNC` | `2` | `2` every barrier waits; `1` a title barrier waits only where every lane runs; `0` none wait (wrong values for two-wave programs; diagnosis). | `shader/emit/mod.rs` `group_sync` |
| `VICTORY_LDS_BOUNDS` | on | Addresses into group-shared memory are checked and sent to a dword of their own when outside. **ours** | `shader/emit/mod.rs` `lds_bounds` |
| `VICTORY_SHADER_OPT` | all passes | Bit mask of the exact clean-up passes (decimal or `0x`). | `shader/emit/mod.rs` `shader_opt` |
| `VICTORY_SHADER_LOOP_LIMIT` | 1048576 | diag: iterations after which a translated loop stops. | `shader/emit/mod.rs` `loop_limit` |
| `VICTORY_PROBE_RAYS` | off | **ours**: every ray node test reads a host flag and answers as against an empty structure when the builder is off; the shaders that contain node tests are translated differently. | `shader/emit/mod.rs` `probe_rays`, `shader/emit/intersect.rs` `bvh` |
| `VICTORY_LOOP_NEST` | off | A budget for the iterations a thread spends in a whole nest of translated loops. `1`: the stage's own loop limit (4096 compute, 256 vertex and mesh, 128 pixel); `n` (at least 2): `n`. Every loop of a nest `d` loops deep then stops after the `d`-th root of the budget (never below 4), so two nested loops that never meet their exits cost about the budget, not its square. Cuts a genuine outer loop longer than its share short (shortcut). Part of the shader cache key. | `shader/emit/mod.rs` `loop_nest`, `nest_share`; `lower.rs` `count_iteration` |
| `VICTORY_WAVE_WIDE`, `VICTORY_WAVE_LOCAL`, `VICTORY_WAVE_GROUPS`, `VICTORY_WAVE_OWN_BITS`, `VICTORY_WAVE_DEEP_SKIPS` | on | The 64-lane wave techniques: two host waves exchanging, local sections, groups of several waves, wave ORs over own bits, exact forms that cost group barriers. `0` turns each off. | `shader/emit/lower.rs` `wide_on`, `local_on`, `own_bits_on`; `shader/emit/mod.rs` `widen`, `emit` |
| `VICTORY_WAVE_PAIRS` | off | `1`: lower a console wave64 compute program as one host wave of 32 whose lanes take console lanes n and n + 32 together, with no barriers inside the program; take it before an approximate per-half form, and as a last resort for programs no other form takes. Off: the earlier forms are used unchanged. **ours** | `shader/emit/mod.rs` `pairs_on`, `paired`; `shader/emit/lower.rs` `with_paired_lanes` |
| `VICTORY_WAVE_PAIRS_FIRST` | off | `1`: with `VICTORY_WAVE_PAIRS=1`, try that form before the wave-wide branch form too, instead of after the exact two-wave forms. **ours** | `shader/emit/mod.rs` `pairs_first`, `emit` |
| `VICTORY_FIRST_HALF` | on | Second translation of a program the first refused: first-half interpolation pairs. | `shader/emit/lower.rs` `new` |
| `VICTORY_FIRSTLANE_OWN`, `VICTORY_F16_NEAREST`, `VICTORY_STRICT_JOINS` | off | Experiments: the host wave's own first lane; round-to-nearest 16-bit; strict phi joins. | `shader/emit/lower.rs` `valu_op`, `f16_nearest_on`, `fill_phis` |
| `VICTORY_HOST_MAX_WAVE`, `VICTORY_HOST_WAVE`, `VICTORY_VIEW_LIMIT` | device | Offline `victory translate`: pretend the host's waves are at most N lanes / its view heap is capped. | `apps/victory/src/translate.rs` `run`; `main.rs` |

## Diagnostics (log, capture, profile)

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_FRAME_LOG` | on in diag, else off | The frame log (`frame times`, `usual frame`, long frames), every 5 s. | `gpu/framelog.rs` `on` |
| `VICTORY_CARD_METER` | on in diag, else off | Time each list on the card with timestamps. | `gpu/cardmeter.rs` `on` |
| `VICTORY_GPU_PROFILE` | off | diag: cut the title's lists into segments by bound pipeline with timestamps and print, every 5 s, the top 25 pipelines by card ms a frame and totals by kind beside the meter's (needs the card meter on). | `gpu/gpuprof.rs` `on` |
| `VICTORY_MEMORY_MAP` | on (diag) | `0`: leave out the address-space walk of the memory map line. | `gpu/copystat.rs` `memory_map` |
| `VICTORY_TRAIL` | on | Keep the trail of what the layer did to host objects lately (sweeps, pipeline library calls) and say it when the device is removed. | `gpu/host.rs` `trail_on` |
| `VICTORY_DRIVER_WATCH` | on | `0`: do not subscribe to the display driver's event-log entries. | `gpu/drvwatch.rs` `start` |
| `VICTORY_CAPTURE` | off | diag: folder for PNG frames (frames whose number is a power of two, half size). | `gpu/capture.rs` `folder` |
| `VICTORY_CAPTURE_FRAMES`, `VICTORY_CAPTURE_WORLD`, `VICTORY_CAPTURE_WORLD_ALSO`, `VICTORY_CAPTURE_WORLD_EVERY`, `VICTORY_CAPTURE_MENUS` | | diag: extra listed frames; every Nth frame once the world is entered (default 8; a speed run asks for 64+); before it every 16th with `MENUS=1`. | `gpu/capture.rs` `listed`, `world_on`, `world_every`, `wanted` |
| `XSR_CAPTURE_SLOW` | 0 | diag: the frame after a frame of a second or more counts as listed, every Nth. **ours** | `gpu/capture.rs` `presented` |
| `VICTORY_DUMP_TARGETS` | off | diag: with capture, dump render targets. | `gpu/capture.rs` `dump_on` |
| `XSR_PASS_LOG` | off | diag: one line per run of draws/dispatches of the captured frames. **ours** | `gpu/passlog.rs` `on` |
| `VICTORY_GPU_TIMING` | off | diag: time every command by sending lists singly (changes the frame; forces `VICTORY_LATE_WAIT` 0). | `gpu/host.rs` `timing` |
| `VICTORY_GPU_PROGRESS` | 0 | diag: `1` marker-in writes, `2` also marker-out, readable after device loss. **ours** | `gpu/progress.rs` `mode` |
| `VICTORY_NOTE_MARKERS` | off | diag: record marker commands without device-removed data. **ours** | `gpu/host.rs` `note` |
| `VICTORY_D3D12_DEBUG`, `VICTORY_D3D12_GBV`, `VICTORY_D3D12_DRED`, `VICTORY_D3D12_WARP` | off | diag: debug layer (GBV needs it); device-removed data; software adapter. | `gpu/host.rs` `create`, `dred_on` |
| `VICTORY_D3D12_BACKGROUND` | on | `0`: disable the driver's background shader work. | `gpu/host.rs` `create` |
| `VICTORY_HOST_EARLY` | on | `0`: the host device is made in the title's first device call instead of on a thread of ours before the title runs. The driver's own shader cache file (NVIDIA `DXCache\*.nvph`) at its 4 GB cap makes device creation take 20-25 s when it is not in the PC's file cache; inside the title's call that counts against the title's start-up watchdog (30 s without progress, a write to address 0 at image +0x2215c35). Starting early takes off only the ~1 s before the title's call; removing the oversized cache file is what brings creation back to under 5 s. | `gpu/lib.rs` `make_host_early` |
| `VICTORY_PROFILE` | off | diag: `1` sampling profiler of the layer's threads. Others: `_OUT` (file), `_HZ` (1000, 1..4000), `_EVERY` (30 s), `_AFTER`, `_FOR`, `_DEPTH` (48), `_STACK_KB` (128), `_MAX_THREADS` (24), `_BUSY` (6), `_INLINE`, `_REUSE`, `_BUDGET` (3 %), `_JITTER_US` (250), `_THREADS`. | `gpu/profile.rs` `from_env` |
| `VICTORY_LIST_SLOTS`, `VICTORY_NULL_MAGENTA`, `VICTORY_SCISSOR_TEST`, `VICTORY_MESH_TEST`, `VICTORY_BARRIER_TEST` | off | diag experiments: log lists by slot; null textures magenta; scissor test (`full`); mesh test (`skip`, `scissor`); barrier test (`groups`, `indirect`, `both`; for timing only). | `gpu/draw.rs`, `gpu/descriptor/host.rs`, `gpu/copystat.rs` |
| `VICTORY_WALLS_TRACE` | off | `1`/`2`: trace stale copies after refresh and failed read requests. | `gpu/host.rs` `walls_trace` |
| `VICTORY_PAD_RECORD`, `VICTORY_PAD_REPLAY`, `VICTORY_KEYS` | off | diag: record the player's pad to a file; replay it; scripted keys `seconds:key,...`. **ours** (pad tape). | `hle/modules/gameinput.rs` |
| `VICTORY_AUDIO_CAPTURE`, `VICTORY_XMA_DUMP` | off | diag: record the title's audio to a WAV; dump XMA streams. | `hle/modules/audio/capture.rs`; `hle/modules/audio.rs` |
| `VICTORY_STACKS`, `VICTORY_CRASH_BREAKPOINTS`, `VICTORY_CRASH_SAVE`, `VICTORY_WATCH`, `VICTORY_POKE` | off | diag: stack dump times; log first-chance breakpoints; save title ranges on a crash; log changes of title words; poke title words. | `loader/stacks.rs`, `loader/crash.rs`, `apps/victory/src/run.rs` |
| `XSR_PARK_FAULT` | off | Park the process at a named fault address so the picture can be looked at. **ours** | `loader/crash.rs` |

Diagnostics of the translator, offline tools and tests: `VICTORY_ONLY`, `XSR_HASHES`, `XSR_HASHES_OUT` (these three **ours**),
`VICTORY_TRANSLATE_ONLY`, `VICTORY_FAIL_DUMP`, `VICTORY_DUMP_MATCH`, `VICTORY_EMIT_DUMP`, `VICTORY_SHADER_CENSUS`,
`VICTORY_PAIRS`, `VICTORY_DESC_WHY`, `VICTORY_WAVE_WHY` (`apps/victory/src/translate.rs` and the translator);
`VICTORY_DIFF_ONLY`, `VICTORY_CONSOLE_DXC`, `VICTORY_PC_DXC`, `VICTORY_REF_PS`, `VICTORY_REF_VS`, `VICTORY_WARP`,
`VICTORY_DXIL`, `VICTORY_BCPACK_*`, `VICTORY_XMA_REFERENCE`, `VICTORY_XMA_STREAMS`, `VICTORY_PROFILE_TEST_WALKS`,
`VICTORY_*_CHILD`, `VICTORY_SAVE_*`, `VICTORY_TRAP_LOG`, `VICTORY_TEST_CRASH_LOG`, `VICTORY_RELAUNCHED_FROM`
(internal, set by the runtime itself).

## Front end and build (`XSR_*`)

| Name | Default | What it does | Read in |
|---|---|---|---|
| `XSR_ROOT` | found from the executable | Repository root. | `xsr/src/paths.rs` `discover` |
| `XSR_TARGET`, `XSR_DEPS` | `build/target`, `<target parent>/deps` | Cargo target folder (the steps use `target-xsr`, `target-victory` and `host` next to it); dependencies folder. | `build.py` `target_dir`, `deps_dir` |
| `XSR_HOST`, `XSR_VICTORY` | `build/host`, `build/victory/victory.exe` | Where built outputs are looked for. | `xsr/src/paths.rs` |
| `XSR_VICTORY_ARGS` | none | Space-separated extra arguments for the runtime's `run` (`--console series-s`). | `xsr/src/main.rs` `cmd_run` |
| `XSR_VICTORY_DIAG` | off | `1`: `build.py victory` builds the diagnostics profile into `build/victory/victory.exe`. | `build.py` `build_victory` |
| `XSR_VICTORY_TABLES` | `<deps>/victory/` | The data file the runtime build embeds (see `SOURCES.md`). | `build.py` `build_victory` |
| `XSR_INPUT_DIR` | `D:\xseries\input` or `.local/input` | Folder of pad recordings. | `tools/padtape.py` `folder` |
| `XSR_INPUT` | unset (`tools/xsport` sets `all` by default) | `all` or `1`: controllers through SDL3 and the keyboard-and-mouse pad from `xsr_host.dll`; `pads`: the controllers only; `kbm`: the keyboard and mouse only (XInput and HID pads as without it). Unset or other: the runtime's own XInput, HID and keyboard pad. Without the DLL, the same with a log line. | runtime `victory-hle/src/modules/gameinput.rs` `port::mode`; `host/xsr_host.c` `xsr_input_start` |
| `VICTORY_VOLUME` | 100 | The game's volume in percent (0 mutes): the XAudio2 mastering voice's volume is multiplied by it, WASAPI buffers are scaled at `ReleaseBuffer`. | runtime `victory-hle/src/audio_out.rs` `volume_from` |
| `[asio]` of the port's `input.ini` (launcher, Controllers page) | no driver | A driver with its output on: the host DLL opens it at the start and the game's final mix goes there in place of the device (WASAPI buffers copied at `ReleaseBuffer`, XAudio2's mix through an effect at the end of the mastering voice); a driver that does not start or stops taking sound leaves the device playing. Inputs (instruments, microphone) are not read: no capture path. | runtime `victory-hle/src/audio_out.rs` `asio`, `claim`, `hooks::tap` |
| `XSR_HOST_DLL` | `xsr_host.dll` beside `victory.exe` | Where the runtime loads the host DLL from. | runtime `victory-hle/src/port_host.rs` `dll_path` |
| `PORT_INPUT_GAME_DIR` | the DLL's folder | Folder of the game's `input.ini` (the launcher's Controllers page: `[input]`, `[audio]`, `[asio]`); `tools/xsport` sets the port folder. | `host/xsr_host.c`, `port_input.c` |
| `XSR_WINE`, `XSR_PORT_INSTALLER` | | Wine path (non-Windows); port-installer folder. | `xsr/src/paths.rs`, `xsr/src/doctor.rs`; `build.py` |

The launcher's settings become `XSR_VICTORY_ARGS` (`tools/xsport/xsport.py` `settings_env`); a port's `env.txt`
passes any `VICTORY_*` switch of this file.

Settings that need the player's own files (launcher.json `requires_files`; the launcher finds the folder and writes
it to the ini as `dlss_dir`, `framegen_dir`, `dlss5_dir`; `settings_env` checks the files again and leaves a setting
out with a log line when they are missing):

| Setting (ini key) | Variables |
|---|---|
| `upscaler` 1 (FSR) | `VICTORY_FSR_PATH=1` |
| `upscaler` 2 (DLSS), `dlss_mode`, `dlss_preset` | `VICTORY_DLSS=1`, `VICTORY_STREAMLINE_DIR=<dlss_dir>`, `VICTORY_DLSS_MODE` and `VICTORY_DLSS_PRESET` when not quality / default |
| `framegen` 1, `framegen_x` | `VICTORY_FRAMEGEN=1`, `VICTORY_FRAMEGEN_X=2..6`, `VICTORY_THIN=1`, `VICTORY_STREAMLINE_DIR=<framegen_dir>`; `VICTORY_MFG_UNLOCKER_DLL` when `MFGUnlocker.dll` or `version.dll` is in that folder |
| `dlss5` 1 | no variable: ReShade (as `dxgi.dll`), the add-ons and shaders from `dlss5_dir` are copied beside `victory.exe` (`stage_dlss5`, listed in `dlss5-files.txt` there) and removed when off |

Quick settings (launcher.json groups "Display" and "Controls"; each default sets nothing, so the runtime runs as
without the launcher; tables `FRAME_CAP`, `OVERLAY`, `SWITCHES` in `xsport.py`):

| Setting (ini key) | Variables |
|---|---|
| `frame_cap` 1 / 2 / 3 (60 / 120 / no cap; 0 the game's 30) | `VICTORY_FRAME_INTERVAL_MS=16.667` / `8.333` / `1` (the runtime's frame clock and the title's own rate patched to match) |
| `overlay` 0 / 2 (1, the frames-a-second line, is the default) | `VICTORY_FPS_LINE=0` / `VICTORY_PANEL=1` |
| `fullscreen` 1 | `VICTORY_FULLSCREEN=1` |
| `mouse_capture` 1 | `VICTORY_MOUSE_CAPTURE=1` |
| `volume` (100 default, 90 ... 10, 0) | `VICTORY_VOLUME=<percent>` below 100; the output device is not a launcher.json item: the launcher's Controllers page writes `[audio] output=` to the port's `input.ini`, and the runtime asks `xsr_host.dll` for its endpoint |
| `input` 2 (default) / 1 / 3 / 0 | `XSR_INPUT=all` / `pads` / `kbm` / unset (`input_env`, with `PORT_INPUT_GAME_DIR=<port>`); `xsr_host.dll`, `SDL3.dll` and `gamecontrollerdb.txt` are copied from `build/host` beside `victory.exe` at each start (`stage_host`) |

<!-- xseriesrecomp: indirect compute experiments. -->
### Indirect compute counts and guard

| Switch | Default | Effect | Read at |
|---|---|---|---|
| `VICTORY_DISPATCH_CAP` | `0` (off) | Positive u32 maximum product of the original indirect compute dimensions. Above it, the GPU clamp skips the entire record without charging the list budget. Existing limits still apply. Read once; all builds. Diagnostics builds also read back and log cap hits by program, even without GPU profiling. | `victory-gpu/src/indirect.rs` `dispatch_cap` |

With `VICTORY_GPU_PROFILE=1`, diagnostics builds add final indirect compute group
products (minimum/maximum per dispatch), total groups per reporting frame,
records per frame, dimension minima/maxima, and cap hits to program rows. Results
come from the GPU after the clamp, including the existing list budget. Count-buffer
inactive records are excluded. Split dispatches are reported as one logical record
with the sum of their groups. The read-back adds 16 bytes per source record plus
resource allocation and two transitions per indirect compute call; use matching
profile settings in comparisons. Cap hit logs require a completed submission.
## Empty-structure probe rays

`VICTORY_PROBE_RAYS=1` (off by default, read once) keeps ray-traversal work
running when the structure builder is off. Node tests return no children for
boxes and a miss for triangles, without reading node memory. The title computes
its own ray miss result instead of keeping stale probe output. The shader cache
fingerprint includes this switch; translations from the two modes are separate.

This overrides `VICTORY_BVH_HOLD` and, when `VICTORY_BVH_BUILDER` is not `1`,
the expensive-probe compile exclusion (`VICTORY_ACTIVATE_RAYS=0`). Hit-resolution
programs remain excluded under the existing `VICTORY_RT_RESOLVE` policy. If the
builder runs, normal node tests remain active. The periodic `probe rays` line
reports empty-structure flag binds per frame and the number of distinct
translated shader containers containing node tests seen since startup (including
cache hits); binds are recording activity, not completed GPU dispatches. The
program count includes translations that never reach the card; the code's own
description of the node-test programs is 64; the code also names one costly
screen-probe activation program that this switch admits, without establishing
here whether it is among those 64.

This is a picture correction, not a frame-time or RAM optimization. Additional
compilation, allocations and GPU work may increase both memory and frame time.
The local picture and performance effect requires a leader-run comparison.

## Switches added by the merge of 2026-11-27

### Upscaler and frame generation

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_DLSS` | off | `1`: vendor-SDK super-resolution replaces the title's upscaler dispatch. | `gpu/streamline.rs` `from_env` |
| `VICTORY_DLSS_JITTER` | 1,1 | Jitter multipliers passed to the upscaler as `x,y`; `-1,1` flips x. | `gpu/streamline.rs` `from_env` |
| `VICTORY_DLSS_MODE` | quality (also with frame generation alone: the title's own upscaler stops the title at start when asked for `dlaa`) | Scene scale: `dlaa`, `quality`, `balanced`, `performance`, `ultraperformance`. | `gpu/streamline.rs` `from_env` |
| `VICTORY_FRAMEGEN_X` | 2 | `2`..`6`: frames shown for each one rendered with `VICTORY_FRAMEGEN=1`, at most what frame generation reports. | `gpu/streamline.rs` |
| `VICTORY_MFG_UNLOCKER_DLL` | none | Path of a frame generation mod loaded before the vendor SDK by `run`, `play` and `upscaler-check` (e.g. one that runs frame generation on RTX 20/30 cards). | `app/play.rs` `load_mfg` |
| `VICTORY_DLSS_MV` | 1,1 | Motion-vector scale multipliers passed to the upscaler as `x,y`. | `gpu/streamline.rs` `from_env` |
| `VICTORY_DLSS_PRESET` | default | Upscaler model: `default`, `j`, `k`, `l`, `m`. | `gpu/streamline.rs` `from_env` |
| `VICTORY_DLSS_REACTIVE` | on | `0`: the title's reactive mask is not passed to the upscaler. | `gpu/streamline.rs` `from_env` |
| `VICTORY_FRAMEGEN` | off | `1`: generated frames on our present; needs `VICTORY_THIN=1` or `VICTORY_ASYNC_SUBMIT=1`. | `gpu/streamline.rs` `from_env` |
| `VICTORY_FRAMEGEN_CYCLE` | 0 | Every N presents, cycle the generated-frame count through 2, 4, off and 6 as the F1 menu would; `0` leaves it alone. | `gpu/streamline.rs` `present_begins` |
| `VICTORY_FRAMEGEN_HUDLESS` | on | `0`: no colour without the interface is copied or tagged for generated frames. | `gpu/streamline.rs` `from_env` |
| `VICTORY_FRAMEGEN_X` | 2 | Frames shown for each rendered one (`2`..`6`; `0` off), as last given to frame generation. | `gpu/streamline.rs` `framegen_times` |
| `VICTORY_MENU_DLSS` | menu: quality | Starting F1-menu upscaler quality (`quality`, `balanced`, `performance`, `dlaa`, `off`); a change needs a restart. | `gpu/host/menu.rs` `-` |
| `VICTORY_MENU_FRAMEGEN` | menu: off | Starting F1-menu generated-frame count (`0` off, `2`..`6`); live when frame generation is ready. | `gpu/host/menu.rs` `-` |
| `VICTORY_STREAMLINE_DIR` | `C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64` | Folder holding the vendor SDK binaries the upscaler loads. | `apps/victory/src/play.rs` `streamline_dir` |
| `VICTORY_STREAMLINE_LOG` | none | Folder for verbose vendor-SDK logs; empty or `0` disables them. | `gpu/streamline.rs` `from_env` |
| `VICTORY_STREAMLINE_PRESENT` | off | `1`: use the vendor SDK's proxy swap chain for presents so it sees them. | `gpu/streamline.rs` `from_env` |
| `VICTORY_THIN` | off | `1`: keep the upscaler step in the title's list instead of running it at once. | `gpu/list/thin.rs` `wanted` |
| `VICTORY_THIN_THREADS` | 8 (1..32) | Threads of the thin-list line (`1`..`32`). | `gpu/list/thin.rs` `start` |

### Menu, panel and play

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_AMBIENT` | empty | Stand-in indirect-light setting; empty leaves the estimate off. | `gpu/ambient.rs` `set` |
| `VICTORY_AMBIENT_AIR` | empty | Air-scatter cap as a multiple of the surrounding light; empty or `0` leaves the title's value. | `gpu/ambient.rs` `air` |
| `VICTORY_AMBIENT_FILE` | none | File whose first line is read twice a second as `VICTORY_AMBIENT`. | `gpu/ambient.rs` `live` |
| `VICTORY_AMBIENT_ONCE` | off | `1`: estimate one bounce of the title's own lighting, not of the stand-in too. | `gpu/ambient.rs` `once` |
| `VICTORY_AMBIENT_SHADE` | empty | Comma list overriding the stand-in lighting's shade values. | `gpu/ambient.rs` `shade` |
| `VICTORY_AMBIENT_SPECULAR` | empty | Stand-in reflection-light setting; empty leaves the estimate off. | `gpu/ambient.rs` `specular` |
| `VICTORY_AMBIENT_SPECULAR_ALPHA` | off | `1`: include the transparent layer in the reflection estimate. | `gpu/draw.rs` `ambient` |
| `VICTORY_CARD_AWAKE` | none | `1`: keep card clocks up between submissions; `turns`: alternate on and off for comparison. | `gpu/host/awake.rs` `mode` |
| `VICTORY_CARD_SPANS` | off | `1`: time our submissions on the card with timestamp lists. | `gpu/host/spans.rs` `on` |
| `VICTORY_CARD_STEPS` | none | `1`: do constant-buffer fills on the card before a submission; `2`: also its buffer copies. | `gpu/host/card_steps.rs` `stage` |
| `VICTORY_FPS_LINE` | on | `0`: no frame-rate line at the top of the window. | `gpu/host/menu.rs` `fps_line_on` |
| `VICTORY_FULLSCREEN` | off (menu) | F1-menu choice for a borderless fullscreen window; `1` on. | `gpu/host/menu.rs` `-` |
| `VICTORY_FULLSCREEN_RES` | none | `WxH` size used when fullscreen is asked for; unset uses the screen size. | `hle/modules/lifecycle.rs` `fullscreen` |
| `VICTORY_IME_ENGLISH` | off (menu) | F1-menu choice for an English keyboard; `1` on. | `gpu/host/menu.rs` `-` |
| `VICTORY_MENU_ARGS` | none | Arguments passed to `victory run` when the F1 menu restarts the title. | `gpu/host/menu.rs` `restart` |
| `VICTORY_MENU_CONSOLE` | none | Starting F1-menu console profile (`series-x` or `series-s`). | `gpu/host/menu.rs` `-` |
| `VICTORY_MENU_FILE` | none | Settings file the F1 menu saves and resets. | `gpu/host/menu.rs` `save` |
| `VICTORY_MENU_FPS` | none | Starting F1-menu frame-rate cap (`1000` none, `120`, `60`, `30`). | `gpu/host/menu.rs` `-` |
| `VICTORY_MENU_OPEN` | off | `1`: show the F1 menu from the start. | `gpu/host/menu.rs` `new` |
| `VICTORY_MENU_PLAY` | none | Command line for `victory play`, saved by the F1 menu for a restart. | `gpu/host/menu.rs` `restart` |
| `VICTORY_MENU_RES` | none | Starting F1-menu picture size (`1440`, `1080to1440`, `4k`). | `gpu/host/menu.rs` `-` |
| `VICTORY_MOUSE_CAPTURE` | off (menu) | F1-menu choice for capturing the mouse; `0` off. | `gpu/host/menu.rs` `-` |
| `VICTORY_PANEL` | off | `1`: show the F3 stats panel; changes while the title runs. | `gpu/host/menu.rs` `-` |

### Memory budgets and card copies

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_ALLOCATOR_LIFE` | 32 | Resets after which a shared command allocator is dropped, freeing memory a rare large recording made it keep. | `gpu/host.rs` `pool` |
| `VICTORY_ALLOCATOR_POOL` | 0 | Idle shared command allocators kept; `0` leaves each list its own allocator. | `gpu/host.rs` `allocator_pool` |
| `VICTORY_ALLOCATOR_SHARE` | 16 | Lists recorded with one shared allocator between resets. | `gpu/host.rs` `pool` |
| `VICTORY_CARD_ALL` | off | `1`: give every title buffer a copy in the card's own memory. | `gpu/shadow.rs` `card_all` |
| `VICTORY_CARD_BUFFERS_MIN_KB` | see `VICTORY_CARD_BUFFERS_MIN_MB` | Least buffer size in KiB for a card copy; allows a limit under 1 MiB. | `gpu/shadow.rs` `card_limits` |
| `VICTORY_CARD_HASH_LEN` | on | `0`: do not round a card-copy hash length up to 16 bytes. | `gpu/shadow.rs` `card_hash_size` |
| `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS` | 20000 | Milliseconds a change in the card room kept for render targets is left to settle. | `gpu/resource.rs` `targets_room_kept` |
| `VICTORY_DSTORAGE_STAGING_MB` | 256 | MiB of staging memory for DirectStorage reads. | `hle/modules/dstorage.rs` `from_win32` |
| `VICTORY_HELD_LEVELS` | on | `0`: make all levels of a held texture available at once. | `gpu/resource.rs` `held_only` |
| `VICTORY_MAP_LEAN` | on | `0`: keep the full address-space map on every thread. | `hle/modules/xmem.rs` `lean` |
| `VICTORY_MAP_RUNS` | off | `1`: map many aliased ranges in order. | `hle/modules/xmem.rs` `alias_runs` |
| `VICTORY_MAP_THREADS` | 8 (or `auto`) | Threads used to map title memory; `auto` asks the system. | `hle/modules/xmem.rs` `asked_threads` |
| `VICTORY_MEMORY_CARD_MB` | 4096 | Card-memory budget in MiB used when the system does not report one. | `gpu/shadow.rs` `by_address` |
| `VICTORY_MEMORY_DUMP` | none | Folder into which memory maps are dumped. | `gpu/memory.rs` `folder` |
| `VICTORY_POOL_SMALL` | on | `0`: do not pool small card-memory blocks for textures. | `gpu/pool.rs` `small_placement` |
| `VICTORY_PRELUDE_UPLOADS` | off | `1`: record texture uploads in the submission's prelude. | `gpu/texture.rs` `prelude_uploads` |
| `VICTORY_READBACK_POOL` | off | `1`: pool texture read-back buffers instead of freeing them after each read. | `gpu/host.rs` `texture_readback_idle_limit` |
| `VICTORY_READBACK_POOL_MB` | none | Cap in MiB of pooled read-back buffers; used with `VICTORY_READBACK_POOL=1`. | `gpu/host.rs` `texture_readback_idle_limit` |
| `VICTORY_READ_KEEP_MB` | none | Most MiB a thread's texture-read buffer keeps between reads; unset keeps all it grew to. | `gpu/texture.rs` `read_keep` |
| `VICTORY_RIPE_BLOCKS` | 12 | Texture blocks made ahead so one has aged before its first piece is taken (`0`: all ripe). | `gpu/pool.rs` `ahead` |
| `VICTORY_SCRATCH_SPARE_MB` | none | Most MiB of list-scratch chunks kept while no list holds them (`0`: none). | `gpu/host.rs` `spare_most` |
| `VICTORY_SEND_SPARE_MB` | none | Most MiB of send buffers kept after their submission ran (`0`: none). | `gpu/host/send.rs` `kept` |
| `VICTORY_SNAPSHOT_POOL` | 1024 | Most snapshot buffers kept for reuse; the largest ones first. | `gpu/shadow.rs` `snapshots_kept` |
| `VICTORY_STAGING_IDLE_MS` | none | Milliseconds an unused texture-staging buffer is kept; unset uses the free-memory rule. | `gpu/texture.rs` `staging_idle_ms` |
| `VICTORY_TEXTURE_POOL` | on | `0`: do not pool card-memory blocks for textures. | `gpu/pool.rs` `on` |
| `VICTORY_UPLOAD_AHEAD` | off | `1`: start texture uploads ahead of the list that needs them. | `gpu/texture/ahead.rs` `on` |
| `VICTORY_UPLOAD_ARENA` | off | `1`: pack upload buffers into one arena of host heaps. | `gpu/uploadarena.rs` `enabled` |
| `VICTORY_UPLOAD_HEAP_KEEP_MS` | 5000 | Milliseconds an idle upload-arena heap is kept before it is swept. | `gpu/uploadarena.rs` `place` |
| `VICTORY_UPLOAD_HEAP_MB` | 32 (4..1024) | MiB of each upload-arena heap (`4`..`1024`). | `gpu/uploadarena.rs` `heap_units` |
| `VICTORY_UPLOAD_LOW` | on | `0`: do not prefer low write-combined memory for uploads. | `gpu/upload.rs` `low` |
| `VICTORY_WINDOW_BUDGET_MB` | none | Positive MiB cap for loose title-window copies in the watch and high-RAM bands. | `gpu/shadow.rs` `window_budget` |
| `VICTORY_WINDOW_IDLE_MS` | none | Milliseconds an unused window copy is kept; unset uses the free-memory rule. | `gpu/shadow.rs` `window_idle_ms` |

### Queues, lists and submission

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_ASYNC_QUEUE` | none | `plan`: log how submissions would split between the direct and a compute queue; still runs on one queue. | `gpu/host/two_queues.rs` `on` |
| `VICTORY_BURY_LAG` | none | Submissions a retired object or host list waits before it is dropped or reset (`0`: none). Default 16 with limited RAM, else 64. | `gpu/host.rs` `bury_lag` |
| `VICTORY_COPY_OVER_TITLE` | none | Starting bytes of a first copy into a title texture: `0` zeros, `title` title memory, unset a sampled or uploaded host copy. | `gpu/list.rs` `unlike` |
| `VICTORY_DECLARE_ONCE` | on | `0`: declare a shader-written range in each list that writes it, not only once. | `gpu/host.rs` `declare_once` |
| `VICTORY_DYNAMIC_SLOTS` | 1048576 | Most dynamic view slots in a host heap. | `gpu/descriptor/host.rs` `dynamic_slots` |
| `VICTORY_FILL_TITLE` | off | `1`: fills of title memory are treated as title writes. | `gpu/host.rs` `fill_is_titles` |
| `VICTORY_FRAME_INTERVAL_MS` | none | Frame interval override in milliseconds; also read by the loader. | `gpu/frame.rs` `asked` |
| `VICTORY_FRAME_INTERVAL_US` | none | Frame interval override in microseconds; wins over the millisecond form. | `gpu/frame.rs` `interval_override` |
| `VICTORY_FRESH_OPEN` | on | `0`: reuse host lists left open from the last frame. | `gpu/host.rs` `fresh_open` |
| `VICTORY_GPU_LOAD_MS` | 0 | Milliseconds of apparent card time added to the title's timing queries (`0`: none). | `gpu/queue.rs` `gpu_load` |
| `VICTORY_HEAP_SYNC_FIRST` | none | `1`: begin a round of the heaps' records as a submission takes the submission lock, before planning its card steps. | `gpu/host.rs` `heap_sync_first` |
| `VICTORY_IDLE_LISTS` | 512 | Most idle host lists kept; `VICTORY_LIST_IDLE_MOST` is the fallback when this is unset. | `gpu/list.rs` `idle_most` |
| `VICTORY_JOIN_LISTS` | 48 (1 when joining is off) | Most lists the line gives to the host as one when joining is on. | `gpu/host.rs` `joins_asked` |
| `VICTORY_JOIN_PARTS` | 1 | Most parts of submissions joined into one preparation; `1` leaves each part alone. | `gpu/host.rs` `joins_asked` |
| `VICTORY_KEEP_FREED` | on | `0`: free idle copies and host lists sooner instead of keeping them through pressure. | `gpu/host.rs` `keep_freed` |
| `VICTORY_KEEP_SHOWN` | 1 | Most changed slots that showed a texture are kept for a frame before they are counted again. | `gpu/descriptor/host.rs` `keep_shown` |
| `VICTORY_LIST_IDLE_MOST` | 512 (16..4096) | Most idle host lists kept when `VICTORY_IDLE_LISTS` is unset. | `gpu/list.rs` `idle_most` |
| `VICTORY_LIST_IDLE_TRIM_S` | 0 | Seconds an idle host list may stay before a trim lets it go; `0` keeps it. | `gpu/list.rs` `trim_ms` |
| `VICTORY_LIST_VIEWS` | none | `1`: make host views for slots picked by index in the texture pass. | `gpu/descriptor/host.rs` `list_views` |
| `VICTORY_QUEUE_MARKS` | on | `0`: do not keep marks of places where the queue lock was skipped. | `gpu/descriptor/host.rs` `queue_marks` |
| `VICTORY_QUICK_MIRROR` | on | `0`: use the slow path for mirroring the heap records last seen. | `gpu/descriptor/host.rs` `quick_mirror` |
| `VICTORY_RAW_VIEWS` | on | `0`: do not make raw buffer views for raw slots. | `gpu/descriptor/host.rs` `raw_twins` |
| `VICTORY_RAW_VIEW_CLAMP` | on | `0`: do not clamp raw views to the host heap's view limit. | `gpu/descriptor/host.rs` `raw_view_clamp` |
| `VICTORY_REFRESH_AHEAD` | on | `0`: prepare a submission's refreshes with its steps instead of together ahead of them. | `gpu/host.rs` `ahead_of_writes` |
| `VICTORY_REFRESH_FRONT` | none | `1`: with refreshes prepared ahead, bring them to the front of a submission. | `gpu/host.rs` `refresh_front` |
| `VICTORY_RELAY_COPY` | off | `1`: fetch card writes over the copy queue instead of the drawing queue. | `gpu/host.rs` `relay_copy` |
| `VICTORY_SEND_BAR` | off in code; **1** in the defaults profile (development, 2026-12-04) | `1`: put send buffers in card memory written over the bus; filling them costs CPU time, the card no longer copies them. Once a loss (the card waited for the CPU); with the card as the limit it is ~3.5 ms a frame faster. | `gpu/host/send.rs` `on_card` |
| `VICTORY_SEND_CHANGED` | off | `1`: send only byte runs that differ when a submitted range was already current. | `gpu/host.rs` `landings_title_writes_and_light_refreshes_at_once` |
| `VICTORY_SEND_OWN` | on | `0`: do not send host buffers written by our own steps with the submission. | `gpu/host/send.rs` `own` |
| `VICTORY_SHOW_AFTER` | off | `1`: show a texture made by earlier flights only after those flights finish. | `gpu/descriptor/host.rs` `show_after` |
| `VICTORY_SHOW_NEW_LATER` | off | `1`: hold a slot that would show a texture made while older submissions may still run. | `gpu/descriptor/host.rs` `show_new_later` |
| `VICTORY_SLOT_HOLDS` | on | `0`: do not keep a constant in a host slot while it is being written. | `gpu/descriptor/host.rs` `constant_at` |
| `VICTORY_SPANS_QUICK` | off | `1`: use the quick path for the spans of every view heap. | `gpu/descriptor/host.rs` `spans_quick` |
| `VICTORY_SUBMIT_DEPTH` | 64 | Most submissions the line keeps in flight. | `gpu/queue/behind.rs` `runs_most` |
| `VICTORY_SUBMIT_FRAMES` | 1 | Most frames of submissions the line keeps. | `gpu/queue/behind.rs` `frames_most` |
| `VICTORY_TABLED_REREAD` | off | `1`: read table-indexed texture slots again before use. | `gpu/descriptor/host.rs` `tabled_reread` |
| `VICTORY_TIMER_LOG` | off | `1`: log the title's timer calls. | `gpu/frame.rs` `on` |
| `VICTORY_UNDER_WORDS` | on | `0`: do not use words written under guards when sending on our own path. | `gpu/host/send.rs` `words_under` |
| `VICTORY_VIEW_BYTES` | on | `0`: drop a buffer view's own bytes when it lies off its buffer's elements. | `gpu/descriptor/host.rs` `view_bytes` |
| `VICTORY_VIEW_COPY` | on | `0`: drop a buffer view's own copy; unset keeps it. | `gpu/descriptor/host.rs` `drop` |
| `VICTORY_WAIT_RESIDENT` | on | `0`: use memory before it is made resident. | `gpu/host.rs` `wait_resident` |
| `VICTORY_WIDE_FILLS` | on | `0`: do fills on one thread instead of spreading them over the refresh threads. | `gpu/host.rs` `wide_fills` |

### Indirect execution

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_INDIRECT_BATCH` | 1 | Batch indirect clamps between points where arguments may change; `0` clamps each on its own, `2` lets a dispatch run into the batch until the title waits. | `gpu/draw.rs` `batches` |
| `VICTORY_INDIRECT_MERGE` | off | `1`: merge the records of several indirect executions into one clamp pass. | `gpu/indirect/merge.rs` `on` |
| `VICTORY_INDIRECT_REST` | off | `1`: an oversized indirect record takes the rest of the list budget and later records run empty. | `gpu/indirect.rs` `rest` |
| `VICTORY_INDIRECT_WIDE` | on | `0`: cap indirect dispatch groups at 65535 on every card; unset allows more on an AMD card. | `gpu/indirect.rs` `widest` |
| `VICTORY_MESH_UNFILLED_EMPTY` | off | `1`: run records of an unfilled mesh window as empty when the port needs it. | `gpu/indirect.rs` `unfilled_empty` |

### Textures, descriptors and views

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_BVH_BOUNDS` | on | `0`: do not translate the structure builder's bounds checks. | `shader/emit/mod.rs` `builder_bounds` |
| `VICTORY_BVH_FENCES` | on | `0`: do not keep the structure builder's accesses through root views near them. | `shader/emit/mod.rs` `builder_fences` |
| `VICTORY_BVH_SIZES_WAIT` | off | `1`: wait for the builder's size-writing dispatch before its structure is read. | `gpu/memory.rs` `sizes_wait` |
| `VICTORY_BVH_TRACE` | off | `1`: log the structure-memory accesses the builder makes. | `gpu/memory.rs` `on` |
| `VICTORY_COPY_BESIDE` | none | `1`: the title's `memcpy`/`memmove`/`memset` into guarded view blocks write through the runtime's own view and note 4 KiB parts, without opening the block. | `gpu/titlewrite.rs` `copies_on` |
| `VICTORY_EXACT_BACK` | on | `0`: put back whole changed windows instead of exact byte runs. | `gpu/shadow.rs` `exact_back` |
| `VICTORY_EXACT_NO_WAIT` | on | `0`: wait for a texture's lock before refreshing it exactly. | `gpu/texture.rs` `exact_unlocked` |
| `VICTORY_HEAP_SYNC_ASIDE` | on | `0`: do not mirror descriptor records on a thread of their own. | `gpu/descriptor.rs` `sync_aside` |
| `VICTORY_HEAP_SYNC_EARLY` | 4 | Milliseconds the heap-sync thread waits for a submission before making a round of its own. | `gpu/descriptor.rs` `sync_early` |
| `VICTORY_HEAP_SYNC_WIDE` | off | `1`: spread the heap-sync pass over several threads. | `gpu/descriptor.rs` `wide` |
| `VICTORY_LAND` | on | `0`: land card results on the submitting thread; needs the safe-copy and exact-back paths. | `gpu/land.rs` `on` |
| `VICTORY_LAND_ANYTIME` | on | `0`: land fetched pieces only in the flights' order. | `gpu/land.rs` `anytime` |
| `VICTORY_LAND_BESIDE` | on | `0`: do not land pieces beside the guards. | `gpu/land.rs` `beside_on` |
| `VICTORY_LAND_ECHO` | none | `1`: echo landed pieces into the log for inspection. | `gpu/shadow.rs` `land_echo` |
| `VICTORY_LAND_SKIP` | off | `1`: skip pieces an earlier fetch already holds as current. | `gpu/land.rs` `skip_on` |
| `VICTORY_LAND_TAKEN` | on | `0`: do not count pieces the landing found already current. | `gpu/land.rs` `taken` |
| `VICTORY_LAND_THREADS` | none | Threads used to land card results; unset uses a quarter of the available threads, capped at 4. | `gpu/land.rs` `threads` |
| `VICTORY_LAZY_VIEWS` | off | `1`: make host views of title memory only when a draw needs them. | `hle/modules/xmem.rs` `lazy_views` |
| `VICTORY_LENT_HEAP` | on | `0`: do not lend a host heap's records to the title's heap. | `gpu/descriptor.rs` `lent_heap` |
| `VICTORY_MAPPED_BY_VIEWS` | on | `0`: ask the kernel whether texture pages are committed instead of using the views. | `gpu/texture.rs` `by_views` |
| `VICTORY_OPEN_ONE_VIEW` | none | `1`: open one view of a range instead of a view per block. | `gpu/watch.rs` `open_one_view` |
| `VICTORY_PARTIAL_STAMP` | off | `1`: keep byte ranges of a page that were copied at one write-watch asking. | `gpu/shadow.rs` `partial_stamp` |
| `VICTORY_PICKED_MB` | none | MiB of picked buffer bytes kept for inspection. | `gpu/picked.rs` `slice` |
| `VICTORY_PICKED_WRITES` | none | Stage at which picked writes are taken; `1` or `2` selects it. | `gpu/picked.rs` `stage` |
| `VICTORY_QUEUE_HOST_TEXTURES` | on | `0`: leave host-written textures out of the indexed-texture queue. | `gpu/descriptor/host.rs` `queue_host_textures` |
| `VICTORY_QUICK_FIND` | none | `1`: use the quick lookup for a shadow copy of an address. | `gpu/shadow.rs` `quick_find` |
| `VICTORY_SAFE_COPY` | on | `0`: use plain copies instead of the safe-copy path. | `gpu/safecopy.rs` `on` |
| `VICTORY_SAME_RECORDS` | none | `1`: reuse records that are the same as those already placed. | `gpu/titlewrite.rs` `put` |
| `VICTORY_SLOT_CHECK` | off | `1`: check descriptor slots against what the title wrote. | `gpu/book.rs` `checks` |
| `VICTORY_SOFT_VIEWS` | none | Soft-view mode: `1` pool and copies, `pool`, `copies`; empty uses the build default. | `hle/modules/xmem.rs` `soft_views` |
| `VICTORY_STAGED_ASK_ALL` | off | `1`: ask the kernel about all staged texture pages, not only those the run selected. | `gpu/texture.rs` `staged` |
| `VICTORY_STORE_BESIDE` | none | `1`: a title store that faults on a guarded view block is decoded and done beside the guard (4 KiB parts noted); not understood stores open the block. | `gpu/titlewrite.rs` `stores_on` |
| `VICTORY_SYNC_FINE` | off | `1`: run the heap-sync pass in fine-grained jobs. | `gpu/descriptor.rs` `sync_jobs` |
| `VICTORY_SYNC_IN_PLACE` | off | `1`: mirror descriptor records into host heaps in place. | `gpu/descriptor.rs` `sync_in_place` |
| `VICTORY_TEXTURE_AWAY_MS` | none | Milliseconds a texture slot with no view is kept before it is let go. | `gpu/descriptor/host.rs` `texture_slot_gone` |
| `VICTORY_TEXTURE_BACK` | none | Kinds of texture read-back to make; `1` uses the built-in set. | `gpu/texback.rs` `kinds` |
| `VICTORY_TEXTURE_FILL` | on | `0`: do not fill unlocked texture memory during a refresh. | `gpu/texture.rs` `fill_unlocked` |
| `VICTORY_TEXTURE_HOT` | on | `0`: do not keep hot textures staged ahead of use. | `gpu/texture.rs` `hot_textures` |
| `VICTORY_TEXTURE_KEEP` | on | `0`: let idle host texture copies go even when the card has room; unset uses the memory rule. | `gpu/host.rs` `vram_idle_ms` |
| `VICTORY_TEXTURE_ONCE` | on | `0`: hash a texture every time it is looked at instead of once. | `gpu/texture.rs` `once` |
| `VICTORY_TEXTURE_RETRY_MS` | 0 | Milliseconds before a texture whose memory was not ready is tried again. | `gpu/resource.rs` `texture_retry_ms` |
| `VICTORY_TEXTURE_SAME` | on | `0`: do not compare a texture with its host copy before uploading again. | `gpu/texture.rs` `unchanged` |
| `VICTORY_UNDER_THREADS` | 6 (1..16) | Threads for pieces landed under guards. | `gpu/land.rs` `each_under` |
| `VICTORY_UNDER_WIDE` | none | `1`: spread landing under guards over the wide threads. | `gpu/shadow.rs` `under_wide` |
| `VICTORY_VIEW_THREADS` | 4 or 6 (1..16) | Threads for making view records or texture records; unset uses 4 or 6. | `gpu/land.rs` `each_view` |
| `VICTORY_WC_BAR` | off | `1`: count write-combined card-memory bars with the card sides of copies. | `gpu/shadow.rs` `wc_bar` |
| `VICTORY_WC_NO_BACK` | off | `1`: leave shader writes in write-combined copies on the card instead of putting them back. | `gpu/shadow.rs` `wc_no_back` |
| `VICTORY_WC_NO_BACK_MIN_KB` | 0 | Least copy size in KiB for `VICTORY_WC_NO_BACK`; `0` applies to all. | `gpu/shadow.rs` `wc_no_back_min` |
| `VICTORY_WIDE_SPIN` | 0 | Most times a thread spins before taking a wide-snapshot lock; `0` never. | `gpu/shadow.rs` `spin` |
| `VICTORY_WIDE_TEXTURES` | on | `0`: refresh a submission's textures on one thread instead of spreading them. | `gpu/host.rs` `wide_textures` |
| `VICTORY_WINDOWS_BAR_MB` | 0 | Most MiB of title-window copies kept in card memory the CPU maps. | `gpu/shadow.rs` `window_mapped_most` |
| `VICTORY_WINDOWS_OWN` | off | `1`: give windows outside buffers copies in the card's own memory. | `gpu/shadow.rs` `windows_own` |
| `VICTORY_WRITE_SITES` | none | File listing named write sites to apply from the loader. | `gpu/titlewrite.rs` `learn` |

### Pipelines, shaders and cache

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_EARLY_ALL` | off | `1`: start making all pipelines marked worth starting early. | `gpu/pipeline/library.rs` `wanted_early` |
| `VICTORY_EARLY_DEPTH` | off | `1`: translate pixel programs with the console's early-depth test. | `shader/emit/mod.rs` `early_depth` |
| `VICTORY_FILTER_3D` | off | `1`: translate sampled 3D textures with linear filtering in both directions. | `shader/emit/lower.rs` `filter_3d_on` |
| `VICTORY_HELPER_OWN` | on | `0`: do not translate helper lanes with their own depth-before-shader settings. | `shader/emit/mod.rs` `helper_own` |
| `VICTORY_LEAVE_OUT` | none | Comma list of 16-digit shader hashes whose pipelines are not made. | `gpu/pipeline/make.rs` `leave_out` |
| `VICTORY_LIBRARY` | on | `0`: do not use the host's pipeline library. | `gpu/pipeline/library.rs` `library` |
| `VICTORY_LIBRARY_SAVE_S` | none | Seconds between saves of the pipeline library; unset uses the built-in rule. | `gpu/pipeline/library.rs` `save_every` |
| `VICTORY_LIBRARY_STATIC_SAMPLERS` | off | `1`: keep static samplers in pipeline-library blobs. | `gpu/pipeline/library.rs` `static_samplers_kept` |
| `VICTORY_LIBRARY_STORE_LATER` | off | `1`: store pipelines made during a library save at the next save. | `gpu/pipeline/library.rs` `stores_later` |
| `VICTORY_PIPELINE_BOOK` | off | `1`: keep a book of pipeline names and counts. | `gpu/pipeline/known.rs` `on` |
| `VICTORY_PIPELINE_LOWEST` | on | `0`: make pipelines at normal thread priority; unset puts the workers below the title's threads. | `gpu/pipeline/make.rs` `workers` |
| `VICTORY_PIPELINE_SLOW` | on | `0`: remove the cap on time spent making a pipeline. | `gpu/pipeline/make.rs` `slow_limit` |
| `VICTORY_PIPELINE_WORKERS` | none | Number of pipeline-making threads; unset uses the built-in count. | `gpu/pipeline/make.rs` `workers` |
| `VICTORY_PORT_CONSTANTS` | off | `1`: open the title's 32-bit graphics-memory reservations in place. | `gpu/port.rs` `on` |
| `VICTORY_PORT_CONSTANTS_ORDER` | on | `0`: keep in-place constants in the order they were found; unset orders them for the card. | `gpu/draw.rs` `in_place_order` |
| `VICTORY_RDNA_FLOAT` | none | Set of 16-bit float clean-up passes to translate; unset uses all. | `shader/emit/mod.rs` `rdna_float` |
| `VICTORY_SCREEN_WAIT_MS` | 10000 | Milliseconds allowed to pipelines needed for the picture; after that only loading continues. | `gpu/pipeline/make.rs` `screen_budget` |
| `VICTORY_SHADER_SOURCE_HASH` | none | Build-time value hashed into the translator fingerprint; not read from the run environment. | `shader/emit/mod.rs` `translation_fingerprint` |
| `VICTORY_SHADER_SWITCHES` | none | Build-time list of translator switches hashed into the fingerprint; not read from the run environment. | `shader/emit/mod.rs` `translation_fingerprint` |
| `VICTORY_SHADER_TRIM` | off | `1`: trim translated shaders after use. | `gpu/pipeline.rs` `shader_trim` |
| `VICTORY_THREAD_TICKET` | on | `0`: do not give translated threads a ticket for ordering. | `shader/emit/lower.rs` `ticket_on` |
| `VICTORY_TRANSLATOR` | none | Build-time translator version hashed into the shader-cache key; not read from the run environment. | `gpu/shader_cache.rs` `build` |
| `VICTORY_WATER_LIGHT` | off | `1`: leave out one costly screen-probe activation program on 32-lane hosts. | `gpu/pipeline/make.rs` `water_light_left_out` |

### Input and lifecycle

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_DSTORAGE_HALF` | on | `0`: send every DirectStorage request at once instead of half at a time. | `hle/modules/dstorage.rs` `half_submits` |
| `VICTORY_DSTORAGE_IO` | none | DirectStorage I/O mode: `one`, `handles`, `overlapped`, `direct`. | `hle/modules/dstorage.rs` `chosen` |
| `VICTORY_DSTORAGE_LOG` | none | File to which DirectStorage requests are logged. | `hle/modules/dstorage.rs` `log` |
| `VICTORY_DSTORAGE_TRACE` | 0 | Trace level for DirectStorage requests; `0` none. | `hle/modules/dstorage.rs` `trace` |
| `VICTORY_DUALSENSE` | none | Pad mode: `0` off, `1` both XInput and the other vendor's pad; other values select one. | `hle/modules/gameinput/dualsense.rs` `mode` |
| `VICTORY_MOUSE_WARP` | off | `1`: warp the pointer to the captured position when the title asks for mouse motion. | `hle/modules/lifecycle.rs` `captured_mouse_delta` |
| `VICTORY_ONE_PAD` | off | `1`: expose only the first pad to the title. | `hle/modules/gameinput.rs` `one_pad` |
| `VICTORY_SECTION_WINDOW` | on | `0`: do not treat title sections as windows for memory watching. | `hle/modules/xmem.rs` `window` |
| `VICTORY_STREAM_NOTICE` | on | `0`: do not notice the title's streamed-page updates. | `hle/modules/xmem.rs` `stream_notice` |
| `VICTORY_STREAM_PRIORITY` | on | `0`: leave the streaming thread at its own priority. | `hle/modules/xmem.rs` `lift_thread` |
| `VICTORY_TITLE_PRIORITIES` | on | `0`: use the priority the title asks for instead of our console mapping. | `hle/modules/kernel.rs` `title_priority` |

### Diagnostics and measurement

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_CHECK_TEARDOWN` | on | `0`: skip the vendor SDK shutdown check in `victory upscaler-check --present`. | `gpu/streamline.rs` `shut_down` |
| `VICTORY_FAULT_BOOK` | none | File to which fault-book snapshots are written. | `gpu/faultbook.rs` `frame` |
| `VICTORY_FAULT_BOOK_AT` | 150,210,270 | Comma list of frame numbers at which a fault-book snapshot is written. | `gpu/faultbook.rs` `frame` |
| `VICTORY_FAULT_UNLOCKED` | none | `1`: ask about unlocked fault addresses as well. | `gpu/watch.rs` `unlocked` |
| `VICTORY_IMAGE_WATCH` | none | File listing images to watch for changes the write watch cannot see. | `hle/image_watch.rs` `start` |
| `VICTORY_LOG_FILE` | none | File for the runtime log in addition to the console. | `core/logging.rs` `init` |
| `VICTORY_POP_WATCH` | empty | Comma list of pop-watch sets to watch. | `gpu/popwatch.rs` `asked` |
| `VICTORY_RECHECK_SOON` | on | `0`: look again at a texture found changed after four frames, not the next one. | `gpu/draw.rs` `recheck_soon` |
| `VICTORY_RECORD` | none | Folder for a frame replay recording; empty disables it. | `gpu/replay/record.rs` `from_env` |
| `VICTORY_RECORD_ALWAYS` | off | `1`: record every frame rather than only the listed ones. | `gpu/replay/record.rs` `from_env` |
| `VICTORY_RECORD_AT` | empty | Frame numbers at which a replay recording starts. | `gpu/replay/record.rs` `from_env` |
| `VICTORY_RECORD_FRAMES` | none | How many frames a replay recording keeps. | `gpu/replay/record.rs` `from_env` |
| `VICTORY_REPLAY_GBV` | off | `1`: enable the card's GPU-based validation during replay; very slow. | `gpu/replay/play.rs` `make_device` |
| `VICTORY_REPLAY_PEEK` | off | `1`: include all divergence kinds in the replay peek. | `gpu/replay/play/diverge.rs` `diverge_draws` |
| `VICTORY_TIMELINE` | none | File to which a frame timeline is written. | `gpu/timeline/record.rs` `asked` |
| `VICTORY_TIMELINE_AT` | 60 | Frame or time at which the timeline starts. | `gpu/timeline/record.rs` `asked` |
| `VICTORY_TIMELINE_FRAMES` | 3 | How many frames the timeline records. | `gpu/timeline/record.rs` `asked` |
| `VICTORY_WATCH_MEMO` | off | `1`: memoize write-watch answers for frames that ask again. | `gpu/watch.rs` `memo_on` |

### Other runtime switches

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_AB` | none | A/B driver: `seconds,switch,...` changes named switches at each present so one run measures both sides. | `gpu/ab.rs` `asked` |
| `VICTORY_ASK_EARLY` | none | Milliseconds between early write-watch askings by a thread of its own; unset asks none. | `gpu/watch.rs` `early` |
| `VICTORY_BAKE_EXACT` | on | `0`: let a texture found with no notice of a change wait before it is looked at again. | `gpu/draw.rs` `bake_exact` |
| `VICTORY_BAKE_SOURCES` | on | `0`: do not bring source textures into a bake pass. | `gpu/draw.rs` `bring_bake_sources` |
| `VICTORY_BIND_CACHE` | on | `0`: bind render targets again instead of using the cached binding. | `gpu/draw.rs` `set_targets` |
| `VICTORY_BOOK` | on | `0`: do not keep the book of root and slot events. | `gpu/book.rs` `on` |
| `VICTORY_COPIES_IN_PLACE` | on | `0`: do not use in-place copies for memory shaders do not write. | `gpu/host/place.rs` `on` |
| `VICTORY_DISPLAY_REFRESH` | none | Refresh rate the runtime reports to the title; unset uses the system's. | `gpu/dxgi.rs` `refresh_rates` |
| `VICTORY_FETCH_CHECK` | off | `1`: check fetched pieces for writes that landed while they were in flight. | `gpu/host/torn.rs` `on` |
| `VICTORY_FFX_SHARPNESS` | none | Sharpening strength from 0 to 1 applied by the title's upscaler; `0` leaves the picture soft. | `hle/modules/fidelityfx.rs` `upscale` |
| `VICTORY_FSR_PATH` | off | `1`: use the title's FidelityFX path at `VICTORY_DLSS_MODE`'s scale with no vendor SDK: the comparison for upscaling. | `apps/victory/src/run.rs` `run` |
| `VICTORY_GUARD_HOT` | none | Milliseconds a view block written again and again is left open. Open blocks (this, `VICTORY_GUARD_LAZY`, `VICTORY_GUARD_REST`) answer every write-watch asking as written whole: with the copies of a heap on the card that is ~8000 whole 64 KiB pages compared per frame; leave these off there. | `gpu/watch.rs` `hot` |
| `VICTORY_GUARD_REST` | 3000 | Write-watch asking interval in microseconds for resting blocks. | `gpu/watch.rs` `rest` |
| `VICTORY_HEAP_PASS_ASIDE` | on | `0`: do the heap pass on the calling thread instead of a thread of its own. | `gpu/host/aside.rs` `on` |
| `VICTORY_HEAP_SPREAD` | on | `0`: do not spread the pass over heap slots across threads. | `gpu/draw.rs` `heap_spread` |
| `VICTORY_HEAP_SYNC_AT_SUBMIT` | none | `1`: ask for a round of the heaps' records at each submit instead of only when a submission takes the lock. | `gpu/heap_marks.rs` `on` |
| `VICTORY_HELPER_PRIORITY` | device | Priority of the helper threads from -2 to 2; unset uses the device default. | `gpu/cores.rs` `helper_priority` |
| `VICTORY_HOST_RDNA` | off | `1`: translate as for an AMD RDNA card in `victory translate`. | `apps/victory/src/translate.rs` `run` |
| `VICTORY_KNOWN_HOLES` | on | `0`: do not use the known holes of placeholder reservations during a light refresh. | `gpu/watch.rs` `known_holes` |
| `VICTORY_LIGHT_REFRESH` | on | `0`: do the full refresh instead of the light one. | `gpu/watch.rs` `light` |
| `VICTORY_MESH_DIRECT_CAP` | off | `1`: cap indirect mesh records directly in the draw instead of through the list budget. | `gpu/draw.rs` `mesh_direct_cap` |
| `VICTORY_NATIVE_1440P` | none | `1`: patch the title to render natively at the larger output size instead of using its upscaler. | `gpu/draw.rs` `native_frontend_viewport` |
| `VICTORY_PAGE_PARTS` | on | `0`: treat a page found written as whole rather than keeping its written parts. | `gpu/watch.rs` `parts_on` |
| `VICTORY_PATCH_CLZERO` | on | `0`: do not patch the console CLZERO instruction on hosts that lack it. | `loader/console_insn.rs` `patches_clzero` |
| `VICTORY_PATCH_WAITS` | on | `0`: do not patch console wait instructions on hosts that lack them. | `loader/console_insn.rs` `patches_waits` |
| `VICTORY_PLACED_ORDER` | none | `1`: keep placed-memory records in their original order; usable with `VICTORY_AB` for comparison. | `gpu/host/card_steps.rs` `placed_order` |
| `VICTORY_POP_ALL` | off | `1`: watch all pop sets instead of only those named by `VICTORY_POP_WATCH`. | `gpu/popwatch.rs` `watch` |
| `VICTORY_POP_FOLDER` | none | Folder for pop-watch output. | `gpu/popwatch.rs` `folder` |
| `VICTORY_PROCESS_PRIORITY` | off | `normal` or `0`: leave the process at normal priority; unset asks for above normal. | `hle/runtime.rs` `ahead_of_other_programs` |
| `VICTORY_QUEUE_BATCH` | on | `0`: tell the texture queue about each slot instead of in batches. | `gpu/draw.rs` `queue_batch` |
| `VICTORY_READY_ONCE` | none | `1`: report a pipeline ready once instead of each time it is looked at. | `gpu/draw.rs` `ready_once` |
| `VICTORY_RENDER_1080P` | none | `1`: render at the lower native size and keep the image in a separate folder. | `apps/victory/src/run.rs` `run` |
| `VICTORY_SKIP_BINK` | none | Skip intro videos: the parsed mode decides which ones. | `hle/modules/bink.rs` `wrap` |
| `VICTORY_TAKE_PARTS` | none | `0`: take a whole page that was taken before; unset takes only the parts written since. | `gpu/watch.rs` `take` |
| `VICTORY_THREAD_DIMENSIONS` | on | `0`: pass the title's thread dimensions through instead of grouping them for the host. | `gpu/draw.rs` `thread_dimensions` |
| `VICTORY_TITLE_FPS` | none | Frame rate asked of the title in `victory run`. | `apps/victory/src/run.rs` `run` |
| `VICTORY_UNWIND_CHECKS` | on | `0`: use the original stack walk for A/B runs. | `loader/crash.rs` `unwind_checks_enabled` |
| `VICTORY_UPCOPY_CHECK` | off | `1`: dispatch a check that a submission reads its own card copy. | `gpu/host/upcheck.rs` `on` |
| `VICTORY_WARM_SECONDS` | none | Seconds after which the pipeline warm-up stops taking new shaders, leaving the cache for the next run. | `apps/victory/src/translate.rs` `warm_selected` |

## Switches added by the refactor

### Card memory, textures and windows

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_BARRIERS` | off | `native` records the title's enhanced barrier groups as host barriers, keeping its sync and access bits and putting buffer barriers on the host buffer that holds the title's range; texture barriers become global barriers without their layouts. `merge` is `native` and also drops the layer's waits already covered. Hosts without enhanced barriers, and groups that cannot be read or resolved, keep the old path. | `gpu/barriers.rs` `level` |
| `VICTORY_TEXTURE_USE` | 0 (off) | `1`: translated shaders note every view-heap slot whose handle they make, in a bit array the host reads back once a frame; `2`: residency also uses those sightings and re-makes a nulled slot that is seen again. A handle made in an untaken branch still counts as seen. Part of the translation and the shader cache key. | `shader/emit/mod.rs` `texture_use`; `gpu/feedback.rs` |
| `VICTORY_TEXTURES` | 0 | Below `2` the old per-class limits apply. `2`: dirty-region texture uploads (`dirty.rs`) and one card-memory budget for textures, buffer copies and windows (`budget.rs`). The budget starts shedding at 92% of the card's budget and continues down to 85%: textures go to the lowest residency (nothing is evicted), windows are shed, and new windows and buffer copies are admitted only while their class is not yielding. `VICTORY_VRAM_PRIORITY_FRAMES` (60, at least 2) sets how long a texture is unused before it counts as idle. | `gpu/budget.rs` `textures_level`, `on`, `idle_frames`; `gpu/dirty.rs` |
| `VICTORY_WINDOW_UNIFY` | 0 | `0`: a window is named by its ask alone, so different cuts of the same title memory get a copy each. `1`: an ask wholly held by a live window takes that window; a name keeps the window it first took while that one lives. `2`: an ask crossing live windows also makes their union and retires windows nothing holds; `3`: the sweep also retires windows covered by another. Values above 3 clamp to 3. | `gpu/shadow.rs` `window_unify` |
| `VICTORY_WINDOW_HEAT` | off | `1`, also on with `VICTORY_TEXTURES=2`: the card's room for windows goes to those draws ask for most. Heat decays at each sweep; the last quarter of the room is reserved for hot memory, and at most 64 MiB a second swaps a hot window in the PC's memory for the coldest one on the card only when nothing holds it. | `gpu/shadow.rs` `window_heat` |
| `VICTORY_WATCH_SHARDS` | 1 | Number of locks (1..64) splitting the write-watch journal's page stamps by runs of 16 pages, so askings and faults on different ranges need not share one lock. A range takes every shard it touches in ascending order, and the control lock before any shard. | `gpu/watch.rs` `shard_count` |

### Landing, submission and zero copy

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_LAND_LAZY` | off | `dry`: change no bytes, but count what the rule would leave. `1`: leave a flagged shader-write piece in the card's copy until a landing carrying a fence signal or bottom-of-pipe write, after 2 landings, or past 16 MiB held. `2`: guard the title's pages and fetch a piece on its first title access or a runtime read; the landing thread fetches what is still held after 8 frames, past 256 MiB, or when the copy goes away. `3`: `2` plus a per-64 KiB-block coherence directory that copies newer bytes card to card between overlapping copies instead of fetching through title memory. | `gpu/host/lazy_land.rs` `mode`; `gpu/host/lazy_land/dir.rs` |
| `VICTORY_LAND_LAZY_FRAMES` | 8 (at least 1) | With `VICTORY_LAND_LAZY` 2 or 3, frames a piece may be held before the landing thread fetches it. | `gpu/host/lazy_land.rs` `frames` |
| `VICTORY_LAND_HANDOFF` | off | With `VICTORY_LAND_LAZY` 2 or 3, `1`: a fault's fetch is queued to the landing thread and the faulting thread waits, instead of recording a list and calling the card from the faulting thread while it holds submission locks. | `gpu/host/lazy_land.rs` `handoff` |
| `VICTORY_LAND_BATCH` | off | `1`: a runtime step that knows all the title memory it will read fetches every held piece over it in one list, fence and wait. Forced on by `VICTORY_LAND_LAZY=3`. | `gpu/host/lazy_land.rs` `batch_on` |
| `VICTORY_SUBMIT` | 1 | `2`: a synchronous submission (upload baking, upscaler probe) is sent as a flight behind what is in the air and waited on by its own fence outside the submission lock; the card-work lock is held only while taking lists and result slots, not while recording sends, hashes and compares. | `gpu/host/fed.rs` `level`, `on` |
| `VICTORY_ZERO_COPY` | 0 | `1`: window and title-buffer asks are placed over the title's own pages instead of making a PC-memory copy. `2`: also leave card copies without a CPU side. Refused where shaders write or where the title wrote while a submission read the memory in place; the runtime commits the sections' physical pages. | `gpu/zerocopy.rs` `level`; `hle/modules/xmem.rs` |

### Translation, descriptors and diagnosis

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_PORT_CONSTANTS_RAW` | off | `1` only: root constant buffers behind root views are read in place as raw buffers through root SRVs, instead of through root CBVs the host fills for every draw. Part of the translation and the shader cache key. | `shader/emit/mod.rs` `constants_raw`; `gpu/draw.rs` |
| `VICTORY_SHADER_LEAN` | 0 | Cumulative translation levels: `1` flattens a 1D compute group's wave base, caches one page-directory lookup per address and block, and runs the `rawBufferLoad` pass; `2` drops the select of a guarded write whose masked lanes nobody reads; `3` joins consecutive aligned dword raw loads into 2- or 4-wide loads and folds sums of constants; `4` starts `pipeline/known.rs` `prewarm`, making up to 4000 early host pipelines in the background at a quarter of the cores. Part of the shader cache key. | `shader/emit/mod.rs` `lean_level`; `gpu/pipeline/known.rs` `prewarm` |
| `VICTORY_BARRIER_UAV` | off | Exactly `group`: a title `s_barrier` in a program that writes UAVs fences them for the thread group rather than for the device. Part of the translation and the shader cache key. | `shader/emit/mod.rs` `barrier_uav_group` |
| `VICTORY_PORT_DESCRIPTORS` | off | `1`: use slots marked by patched record stores in the title's image (see `descriptor_sites.rs`) and by our mirroring instead of walking every changed view-heap page. If no store can be patched the port stays off. With `VICTORY_AB` naming it, the active path can change during a run though the stores stay patched. | `gpu/port_descriptors.rs` `on`, `wanted`; `loader/descriptor_sites.rs` `apply` |
| `VICTORY_PORT_DESCRIPTORS_EVERY` | 8 (at least 1) | Frames between write-watch askings for the fallback that looks for view records the patches missed; read only when the port is on. | `gpu/port_descriptors.rs` `check_every` |
| `VICTORY_PORT_DESCRIPTORS_CHECK` | 16 | Pages the fallback looks at per frame; `0` does not ask the write watch at all. Read only when the port is on. | `gpu/port_descriptors.rs` `check_budget` |
| `VICTORY_PRESET_PROBE` | off | `1`: log one line per distinct small package-file read (up to 2000), with the raw and output byte heads and whether two four-byte values occur in the output. Read once. | `hle/modules/dstorage.rs` `preset_probe` |
| `VICTORY_FRAME_STALL` | off | Positive milliseconds without a new frame: warn at most twice with the frame number, time stood, the host queue's signalled and reached fence values, held locks and removal context, then have cdb write every thread's stack to `VICTORY_STALL_STACKS_DIR` (`victory-frame-stall-<n>.txt`). `VICTORY_STALL_CDB` chooses the debugger; both default to the temporary folder and the Windows SDK's `cdb.exe`. | `gpu/host.rs` `frame_stall_watch` |

## Switches added from 2026-12-01 to 2026-12-02

All off by default; the paths of before are kept bit for bit while they are off.

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_READ_STATS` | off | `1`: a line every 10 s with the title's `ReadFile` calls (how many, how many overlapped, bytes, time inside the calls, sizes), and the flags of the files it opens. | `hle/modules/files.rs` |
| `VICTORY_FILE_BUFFERED` | off | `1`: read-only opens drop `FILE_FLAG_NO_BUFFERING`, so the title's many small reads come from the system's file cache (loading: ~1.05 -> ~0.05 ms a read; measured ~120 s less to the first scene). | `hle/modules/files.rs` |
| `VICTORY_READ_AHEAD` | 0 (at most 64) | MiB read ahead into the system's file cache after each title read. | `hle/modules/files.rs` |
| `VICTORY_INPUT_TRACE` | off | `1`: a line whenever a host XInput slot answers differently (connected, buttons, left stick). | `hle/modules/gameinput.rs` |
| `VICTORY_FRAME_TIMES` | none | A file path: one line per presented frame with its time and the submission totals. | `gpu/frametimes.rs` |
| `VICTORY_COHERENCE_CHECK` | 0 | `N`: every N frames, compares a sample of the host copies of title memory with title memory where the runtime decided nothing changed; only differences seen twice are reported (`coherence check: ...` line). | `gpu/coherence.rs` |
| `VICTORY_GPU_WORK` | 0 | `1`: one line per frame-rate line with the card's work by kind (the title's dispatches and indirect executions, the layer's own dispatches by site, barriers by kind). `2`: also moves a texture a list only reads to both read states at once instead of a transition per change of reader. | `gpu/work.rs` |
| `VICTORY_ADAPTIVE_TIMING` | off (on in diag) | `1`: the adaptive copy policy's counters and clocks in a release build. | `gpu/adapt.rs` |
| `VICTORY_MEM_CENSUS` | off | `1`: the memory census by owner (its own switch, no longer part of `VICTORY_RAM`). | `core/memory_census.rs` |
| `VICTORY_RAM_GIVE` | off | `1`: from the census thread, pages only our views of the title's sections hold are given back to the system (`VirtualUnlock`); not part of `VICTORY_RAM=2`. | `gpu/ram/give.rs` |
| `VICTORY_RAM_GIVE_S` | 30 (5..3600) | Seconds between those passes. | `gpu/ram/give.rs` |
| `VICTORY_RAM_COMMIT_NEED_MB` | 17000 | Once at start: warns when the PC's commit left is below this (allocations may fail while loading). | `gpu/ram/sys.rs` `warn_commit_once` |
| `VICTORY_GPU_MEM` | off | **translation** `1`: title memory reads in shaders take the card-side forms (page-directory reads with an extra page, repeated reads reused); `victory-gpu` ranks the card windows by binds. | `shader/emit/mod.rs` `gpu_mem` |
| `VICTORY_SHADER_CONST_FLOAT` | off | **translation** `1`: max/min against constants and medians between ordered constants skip the code that orders -0 and +0 where it cannot change the result (same bits). | `shader/emit/mod.rs` `const_float` |
| `VICTORY_SHADER_PIPE` | off | **translation** `1`: the IR passes (chains, hoisting, float joins, dead code); every form exact. | `shader/ir/opt.rs` |
| `VICTORY_WAVE_EXCHANGE` | off | **translation** `1`: exchanges between the two halves of a 64-lane wave in the shorter form (`lower::Lower::exchange_halves`); the same values. | `shader/emit/mod.rs` |
| `VICTORY_WAVE_FORM` | off | **translation** `1`: a program's lowering is chosen by what it needs of the 64-lane wave, not by what it was compiled for. | `shader/emit/wave_form.rs` |
| `VICTORY_SHADER_PROVEN` | off | **translation** `1`: forms proven equal by the `victory-xlat` prototype. Measured on the card by replay (2026-12-02): no gain. | `shader/emit/proven.rs` |

The title's `QueryPerformanceCounter` is served by the runtime (`hle/modules/clock.rs`, `gpu/title_clock.rs`): the
host's counter, except while the frame recorder holds the title (`VICTORY_RECORD`), when it runs 100 times slower so
the title's 30 s watchdog does not end the process during a capture.

Test-only (shader corpus tests in `shader/emit/corpus_tests.rs`, `bitcode/census.rs`, `victory-xlat/tests`):
`VICTORY_CORPUS_DUMP`, `VICTORY_CORPUS_FILES`, `VICTORY_CORPUS_LIMIT`, `VICTORY_CORPUS_ONE`, `VICTORY_CORPUS_PAUSE`,
`VICTORY_CORPUS_TOP`, `VICTORY_CORPUS_WAVE`, `VICTORY_CHAIN_TRACE`, `VICTORY_XLAT_GPU`, and `VICTORY_BANNED_WORDS`
(`tools/validate` tests: a local file of words the route files must not contain).

## Switches added on 2026-12-02 (evening)

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_UNWATCHED_DIFF` | off; **on in the defaults profile** | A card copy of title memory nobody tells us about (no write watch, no guards: big host-heap blocks of the title's default allocator) is compared 4 KiB at a time with its CPU side at each refresh, and only differing pages are taken and sent up, instead of all of it. Measured: -4 ms a frame (4 runs), 40 -> 18 MB a frame up the bus, picture unchanged. | `gpu/shadow.rs` `unwatched_diff`, `copy_differing` |
| `VICTORY_LAND_ECHO_CARD` | off | Pages a landing put into a copy with no CPU side are hashed (128 bits, of the fetched bytes) and not sent up again while unchanged. No measurable effect. | `gpu/shadow.rs` `land_echo_card` |
| `VICTORY_GUARD_BATCH_OPEN` | off | With `VICTORY_GUARD_BATCH=1`: the batched guard asking also takes view ranges whose first block is open. No measurable effect. | `gpu/watch.rs` `guard_batch_open` |
| `VICTORY_ASK_MERGE` | 0 | Blocks: kernel write-watch askings of hot runs this close are one call. Measured at 800 and 64: fewer calls, same time (the time was a few askings waiting on the address-space lock, not the calls or the pages; see below). | `gpu/adapt.rs` `merge_gap` |
| `VICTORY_ASK_PARALLEL` | off | A flush's kernel askings run on the kept helper threads, answers joined in order. No measurable effect. | `gpu/adapt.rs` `parallel` |
| `VICTORY_AHEAD_GAP_KB` | 8192 | KiB: the gap the submission's and the flush's kernel askings join across. Smaller values measured the same. | `gpu/watch.rs` `ahead_gap` |
| `VICTORY_STALE_GAP` | 0 | Blocks: stale runs of one refresh this close are one walk. No measurable effect. | `gpu/shadow.rs` `stale_gap` |

Every build now logs "kernel write-watch askings per frame by size" (calls, time, MiB and pages, by the size each
call covers: `gpu/watch.rs` `KERNEL_ASKS`, written in `gpu/host.rs`).
| `VICTORY_ALLOC_WATCH` | off | Big blocks of the title's default allocator become write-watched reservations. Measured slower (+30 ms: the CPU then waits for the card on memory both write); keep off. | `hle/modules/xmem.rs` `watched_alloc` |
| `VICTORY_REPLAY_MASTERS_CARD` | off | Replay only: its restore copies on the card where there is room, as before (they now lie in the PC's memory, which keeps the card's budget to the frame). | `gpu/replay/play.rs` `make_masters` |

`victory replay --compare` now runs a warm-up of each side and turns the order every loop (A B, B A); `--timing
detailed` also writes `copy-map.csv` and `memory-map.csv` beside the capture (local files: they name the capture's
resources).

## Switches added on 2026-12-03

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_LAZY_KNOWN` | **on** (`0` turns it off) | With `VICTORY_RAM_LAZY` (part of `VICTORY_RAM=1`): 64 KiB chunks of lazily committed title memory whose part in a lazy range is committed are remembered in a bitmap, so the commit and the check before every announced write (`watch::writing`, `landing`, `kernel_writing`) stop asking `VirtualQuery` region by region. A chunk is known only when it lies wholly in one lazy range, and only if no range was added or cut since the ranges were read (`GEN`); `reserved` and `cut` clear the bits. Measured: those queries were 27 ms a frame of threads' time and crowded the address-space lock that write-watch askings wait behind; askings over 1 ms went from 5-8 a frame to 0.1, frame 116-119 -> 109-112 ms (two runs). | `gpu/ram/lazy.rs` `known_on`, `Done`, `commit_known` |
| `VICTORY_UNWATCHED_ONEPASS` | **on** (`0` turns it off) | `Shadow::copy_differing` (`VICTORY_UNWATCHED_DIFF`) compares title memory with the CPU side in place, 32 bytes at a time (`safecopy::changed_wide`), instead of reading it into a buffer first. Not while held pieces are guarded. Measured: the compare of ~40 MB a frame 8.5 -> 5.7-6.6 ms. | `gpu/shadow.rs` `unwatched_one_pass` |
| `VICTORY_FAULT_WAIT_SPACED` | **on** (`0` turns it off) | A write fault waiting for another thread's opening of its block asks `VirtualQuery` at a few spaced moments instead of every 64 spins. No measurable effect on the frame. | `gpu/watch.rs` `fault_wait_spaced` |
| `VICTORY_DIRTY_CENSUS` | off | Measurement: the 4 KiB pages the kernel's write watch names written, sorted by what else is known of them (landed by us this frame or the last, named again this frame, named last frame, older) and by MiB of address; one log line a frame-rate line. | `gpu/watch.rs` `dirty_census` |
| `VICTORY_SEND_RUNS` | off in code; **65536** in the defaults profile | Runs of a send of whole words up to this many bytes are stored by one compute pass a copy (pieces of 256 words in a table in the submission's send memory, `victory: runs sent to the card`) instead of one `CopyBufferRegion` each. About 1,700 copy commands a frame became ~100 dispatches; in a captured frame the sends took 2.8 ms of the card instead of 5.1. | `gpu/host/send.rs` `runs_limit`, `scattered`, `RUNS` |
| `VICTORY_ON_USE_LOCAL` | **on** (`0` turns it off) | A list-recording thread keeps a small cache of the (heap, frame, slot range) it already noted as used this frame; a repeat skips the heap's lock (it had been 15.6 % of a recording thread's time). The frame time did not change (that wait was not on the critical path). | `gpu/descriptor/host.rs` `noted_here` |
| `VICTORY_GROUP_MERGE` | off | `<threads>`: a compute program with few threads a group runs several console groups in one host group (adaptive count, `VICTORY_GROUP_MERGE_MIN`, 192 groups). Neutral in the game: most dispatches of a frame are small and already fit. | `shader/emit/shader.rs`, `gpu/draw.rs` `merge_word` |
| `VICTORY_LEGACY_EXACT` | **on** | A legacy multiply (0 * anything = 0) of a value by itself, or by a finite non-zero constant, is lowered to the plain product or one select. Exact; no measurable change on the card. | `shader/emit/lower.rs` `legacy_mul` |
| `VICTORY_SHADER_CEILING` | off | Measurement only, wrong results: drops the legacy, quiet, min/max emulations to bound their cost (at most ~3 ms of the card). | `shader/emit/mod.rs` `ceiling` |
| `VICTORY_AMBIENT_GATHER_OLD` | off | The ambient stand-in's gather pass as it was before it read its cells through group-shared memory (the new one is 2.5 ms a frame cheaper). A control. | `gpu/ambient.rs` |

Defaults profile (`apps/victory/src/profile.rs`) from 2026-12-03: `VICTORY_SUBMIT=3`, `VICTORY_REFRESH_JOIN=late`,
`VICTORY_CARD_WINDOWS_MB=2048` (was 1024) and `VICTORY_SEND_RUNS=65536`. Measured together on the measuring PC
(card locked at 1900/5501 MHz, see MEASURING.md): 88.2 and 93.8 ms (two runs) against 94.0-94.4 without
`REFRESH_JOIN`, and 105 ms with none of them; picture unchanged; RAM within the spread of the base runs.

Replay: `--dedup-state` drops root arguments and buffers set again unchanged (a measurement of the command
processor's share; ~0 in the test capture). Fix: `adapt` no longer asks `VirtualQuery` again every asking about
blocks it found unfit to be made read-only (`UNFIT_FRAMES`, 64 frames).

Defaults profile of `development` only (2026-12-03): `VICTORY_TEXTURE_USE=2`, `VICTORY_BARRIERS=native`,
`VICTORY_WINDOW_UNIFY=2`, `VICTORY_WINDOW_HEAT=1`, `VICTORY_WATCH_SHARDS=64`, `VICTORY_PORT_DESCRIPTORS=1`,
`VICTORY_DRAW_LEAN=1`, `VICTORY_CARD_LIFE=1` (all existing switches, measured as one set). The submitting thread's
preparation 61-67 -> 53-54 ms a frame and the frame 91 -> 88.9 ms (three runs), picture unchanged; RAM ~+0.2 GB,
VRAM up to 7.9 GB, which is why `main` does not have them yet. Not with them: `VICTORY_TEXTURES=2`, whose single
budget turns windows away from the card (+1 GB of the PC's memory read by the card).

Fix (always on): `adapt::ask_timed` split one asking into several kernel calls; when a later call failed (a range
across two reservations), the pages the earlier calls had found, which the kernel had already reset, were dropped
and never named again. They are now noted written (`watch::orphans_noted`). Test
`adapt::tests::a_failed_call_keeps_what_the_calls_before_it_reset`.

`XMemFreeDefault` of a 32-bit block (made by `XMemVirtualAlloc`, lazily when big) now forgets its lazy range.

New log lines (every build): "kernel write-watch askings per frame by outcome" (failed / nothing written / written),
"... by caller" (ahead, flush, rest, writes), "... by duration" (<5, <20, <100 µs, <1 ms, longer), "lazy chunks
before announced writes per frame", "pages found written by askings that then failed"; the unwatched line now
gives the compare's time. A diagnostics profile (`VICTORY_PROFILE`) marks rounds in which a write-watch asking has
waited 0.5 ms or more with phase bit 0x100.


## Added 2026-12-04 (development)

| Name | Default | What it does | Read in |
|---|---|---|---|
| `VICTORY_SEND_OVERLAP` | off in code; **1** in the defaults profile (development) | The sends to copies in card memory go through one persistent ring (`VICTORY_SEND_OVERLAP_MB`, 1-256, 64 by default) copied by a copy queue, the drawing queue waiting on the copy fence on the card only; no CPU waits; a submission that does not fit falls back to the old path (counted). ~3.8 ms a frame faster in the test scene. | `gpu/host/queues.rs`, `gpu/host/send.rs` |
| `VICTORY_RANGE` | off | Forward f32 range facts (IEEE classes, intervals, joins) make legacy products cheaper where proved: never costlier than the base lowering (checked over a corpus by the ignored test `corpus_range`). Part of the shader cache key. | `shader/emit/bitcode/range.rs`, `shader/emit/lower.rs` `legacy_mul` |
| `VICTORY_REMAT` | off | Pixel inputs (`loadInput` of constants and their casts) are made again in each block that reads them, shortening their live ranges. Part of the shader cache key. | `shader/emit/bitcode/remat.rs` |
| `VICTORY_OWNED_REFRESH_SKIP` | **on** (`0` turns it off); acts only with `VICTORY_GPU_RESIDENT` | A refresh of unwatched memory leaves out the blocks its copy's card side owns (guarded no-access, so not written by the CPU). With `VICTORY_GPU_RESIDENT=1` the bytes copied back fall from ~21 to ~1 MB a frame. | `gpu/shadow.rs` `owned_refresh_skip` |
| `VICTORY_GPU_RESIDENT_WHO` | off | Measurement: who touches what the card wrote, now in bytes per origin and class, with the pieces fetched for the runtime's own reads. | `gpu/host/gpu_who.rs` |
| `VICTORY_ECHO_CENSUS` | off | Measurement: of the bytes sent up to copies, those on pages landed this frame or the one before. | `gpu/host/send.rs` `echo_census` |

Measured together on the measuring PC (1900/5501 MHz): defaults of development before 99.0-99.5 ms a frame; with
`VICTORY_SEND_OVERLAP` and `VICTORY_SEND_BAR` 94.3 and 95.3 ms; picture unchanged, RAM within the spread.
