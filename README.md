# xseriesrecomp

**English** | [Português (Brasil)](docs/README.pt-BR.md)


Runs Xbox Series titles on a Windows PC from **your own dump** of the title. The runtime in `runtime/` loads the
title's executable, answers the console's libraries itself and draws through Direct3D 12 on your graphics card.
`xsr` is the front end that checks a dump and starts it; the PC host adds presentation and controller support.

## Build

You need Windows 10 or 11 (x64), [Rust](https://rustup.rs), Python 3.12 or newer and the Visual Studio Build
Tools ("Desktop development with C++").

```
git clone --recursive <this repository>
cd xseriesrecomp
python build.py
```

The first build takes a while. One data file is supplied separately; see [docs/SOURCES.md](docs/SOURCES.md).
`python build.py --help` lists the steps.

## Run

```
build\xsr.exe doctor                    what is installed and built
build\xsr.exe inspect D:\MyDump         what the dump is and what it needs
build\xsr.exe run D:\MyDump             start it
```

The dump is never changed. Runtime options are environment variables: [docs/RUNTIME-SWITCHES.md](docs/RUNTIME-SWITCHES.md).

## Layout

| Path | What it is |
|---|---|
| `runtime/` | The runtime |
| `xsr/` | The front end |
| `host/` | The PC host (presentation, controllers) |
| `tools/`, `tests/` | Launcher glue, measuring tools, tests that need no game |
| `docs/` | How it works and where to change what |

More detail: [docs/STRUCTURE.md](docs/STRUCTURE.md) (the tree), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
(how a title runs), [docs/MEASURING.md](docs/MEASURING.md) (how to measure).

## Measurements

Branch `development` as it is here (its defaults profile on, `apps/victory/src/profile.rs`), measured on
2026-12-03: three runs of one test scene, native 720p render, no frame generation, one PC (Ryzen 5 3600, 16 GB,
RTX 3050 Laptop 8 GB, the card locked at 1900 MHz core and 5501 MHz memory, see
[docs/MEASURING.md](docs/MEASURING.md)). `main` has its own table.

| Measure | Value |
|---|---|
| Frame time | 88.9 ms (runs: 88.8, 88.6, 89.4; mean of the last 120 s) |
| FPS (no frame generation) | 11.2 |
| CPU use | 81% |
| GPU use | 93% |
| RAM (process) | 14.9 GB (runs: 14.7, 14.9, 15.2) |
| VRAM | 7.6 GB (runs: 7.0, 7.8, 7.9) |

Frame time varies about 3 ms from run to run. Against the previous table (110 ms, card at 1350 MHz): the clocks
give about 11 ms of it (the card was busy ~100 ms a frame, now ~84), the defaults the rest. RAM and VRAM are higher
than before (windows of title memory kept on the card, the set of switches only this branch has); both are to come
down again. The card is the limit again (busy ~84 ms a frame, mostly the title's own shaders, latency-bound). With `VICTORY_FILE_BUFFERED=1` (off by default) the
first scene comes about 120 s sooner; the frame time in it is the same.

## Legal

This repository contains no code, data, assets, shaders or keys from any game or console firmware. You need your
own legally obtained dump of a title you own. This project is not affiliated with or endorsed by Microsoft or any
publisher. The licences of the projects it includes are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the
whole is GPL-3.0-or-later ([LICENSE](LICENSE)).
