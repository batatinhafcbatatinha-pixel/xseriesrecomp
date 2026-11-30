# Architecture

## One title, start to finish

```
game folder (your dump, read-only)
   │
   ├─ xsr inspect ── manifest (MicrosoftGame.config / AppxManifest.xml)
   │                 executable → import table → console (d3d12_xs = Series, d3d12_x = One GDK,
   │                 d3d11_x / Appx = One ERA) → who answers each import:
   │                 title DLL │ host Windows DLL │ API set │ runtime (built-in console libraries)
   │
   ├─ xsr verify ─── optional local profile (titles/*.json): sizes always, SHA-256 up to a size or --full
   │
   └─ xsr run ────── 1. plan: <run folder>/.xsr/plan.json and missing_imports.txt (the imports left to
                        the runtime); --plan-only stops here
                     2. start runtime/'s victory.exe: `victory run <exe> --execute`; it reads the game
                        folder in place, cache and saves under <run folder>/victory
```

The run folder defaults to `<game folder>.xsr-run`, on the same drive as the dump (the shader and texture cache
grows large). Nothing in the dump is changed.

## The pieces

- **`runtime/` (victory).** A loader runtime in Rust: it maps the title's executable into its own process, answers
  the console libraries with built-in modules (`crates/victory-hle`), runs Direct3D 12.x on PC Direct3D 12
  (`crates/victory-gpu`) and translates RDNA2 shader programs to DXIL directly (`crates/victory-shader`). It has
  its own workspace and pinned toolchain. Its own docs are in `runtime/docs/`; where to change what is in
  `STRUCTURE.md`.
- **`xsr/` (front end).** Reads the dump without changing it, writes the plan and starts the runtime with the
  cache and data folders set. It never decrypts anything: titles must be dumps whose files are readable.
- **`host/` (PC host DLL).** `xsr_host.dll`: Vulkan presentation (FSR 1.0, DLSS) and SDL3 controllers, built
  from `host/xsr_host.c` and the `tools/port-installer` sources. The runtime loads it at run time when it is
  beside `victory.exe` (`tools/xsport` puts it there with SDL3): controllers and the keyboard-and-mouse pad
  (`XSR_INPUT`); without it the runtime reads XInput, HID pads and its own keyboard pad.
- **`tools/xsport/` and `launcher.json`.** What the launcher (`tools/port-installer`) runs: build once, write
  the plan, start with the player's settings.

## Why one runtime

Several Series runtimes were tried side by side (a Direct3D 12 compatibility-DLL runtime, a Vulkan loader, an
Xbox One ERA runtime, a static recompiler). The loader runtime in `runtime/` is the one that runs a commercial
title furthest (menus, world, lit scenes, measured play), so the others were removed and the front end calls
only it. That keeps the repository small and its build to three steps.

## State and next steps

Order of work: no lost device, then memory within 16 GB of RAM and 8 GB of card memory, then frame time, then
picture. The measured numbers of the last release are in the README; how they are taken is in `MEASURING.md`;
the switches each step added are in `RUNTIME-SWITCHES.md`.

| Path (under `runtime/crates/`) | Owns | Change here when |
|---|---|---|
| `victory-gpu/src/streamline.rs`, `streamline/` | Vendor-SDK upscaling and frame generation: the loaded ABI, the frame plan, the present hook, jitter and motion vectors (`VICTORY_DLSS*`, `VICTORY_FRAMEGEN*`). | upscaling or a generated frame is wrong |
| `victory-gpu/src/host/menu.rs`, `host/font.rs`, `host/panel.rs` | F1 settings, their saved file and restart arguments; F3 statistics panel (`VICTORY_MENU_*`, `VICTORY_PANEL`). | a setting or a displayed statistic is wrong |
| `victory-gpu/src/host/two_queues.rs`, `queue/behind.rs` | A second submission line beside the direct queue (`VICTORY_ASYNC_QUEUE`) and the waiting flights behind a queue. | submission does not overlap preparation as expected |
| `victory-gpu/src/indirect/merge.rs`, `indirect/batch.rs` | Merging and batching indirect records into clamp passes (`VICTORY_INDIRECT_MERGE`, `VICTORY_INDIRECT_BATCH`). | an indirect record is clamped at the wrong point |
| `victory-gpu/src/land.rs`, `list/thin.rs` | Landing of card results and thinning of host lists (`VICTORY_LAND*`, `VICTORY_THIN*`). | a landing or a list shape is wrong |
| `victory-hle/src/modules/gameinput/dualsense.rs` | A pad of another vendor behind `VICTORY_DUALSENSE`, beside XInput and the keyboard stand-in. | that pad's reports are wrong |
| `victory-hle/src/modules/bink.rs` | Intro-video playback for the container the title asks for. | a video call or container is missing |
| `../apps/victory/src/play.rs`, `warm.rs`, `native_1440p.rs` | The `victory play` front end and vendor-SDK setup; `victory warm-archives`; the title's native-resolution image. | a play command, warm-up or image patch changes |
