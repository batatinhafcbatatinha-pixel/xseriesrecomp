# xseriesrecomp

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

Branch `development` as it is here (its defaults on: adaptive memory, commit on first touch, compare of unwatched memory, shared texture
views), measured on 2026-12-02 (evening): four runs of one test scene, no frame generation, one PC (Ryzen 5 3600, 16 GB,
RTX 3050 Laptop 8 GB). `main` has its own table.

| Measure | Value |
|---|---|
| Frame time | 118 ms (runs: 117.6, 117.8, 119.9, 116.5; mean of the last 120 s) |
| FPS (no frame generation) | 8.5 |
| CPU use | 73% |
| GPU use | 90% |
| RAM (process) | 14.2 GB (runs: 14.1, 14.5, 14.0, 14.4) |
| VRAM | 6.9 GB (runs: 6.9, 7.1, 6.8, 7.0) |

Frame time varies about 4 ms from run to run. With `VICTORY_FILE_BUFFERED=1` (off by default) the
first scene comes about 120 s sooner; the frame time in it is the same (runs: 119.0, 118.5).

## Legal

This repository contains no code, data, assets, shaders or keys from any game or console firmware. You need your
own legally obtained dump of a title you own. This project is not affiliated with or endorsed by Microsoft or any
publisher. The licences of the projects it includes are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the
whole is GPL-3.0-or-later ([LICENSE](LICENSE)).
