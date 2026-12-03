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

Last release (2026-12-03), one PC (Ryzen 5 3600, 16 GB, RTX 3050 Laptop 8 GB, the card locked at 1900 MHz core and
5501 MHz memory, see [docs/MEASURING.md](docs/MEASURING.md)); two runs of one test scene, native 720p render, no
frame generation, mean of the last 120 s.

| Measure | Value |
|---|---|
| Frame time | 91.0 ms (runs: 88.2, 93.8) |
| FPS (no frame generation) | 11.0 |
| CPU use | 82% |
| GPU use | 94% |
| RAM (process) | 14.8 GB |
| VRAM | 7.5 GB |

Frame time varies about 3 ms from run to run. Against the previous table (110 ms, card at 1350 MHz): the card
clocks give about 11 ms of it, the new defaults the rest (sends by one pass a copy, 2048 MB of card room for windows
of title memory, `SUBMIT=3`, `REFRESH_JOIN=late`). RAM and VRAM are higher than before (+0.7 GB each, both within
16 GB / 8 GB) and are to come down again. The card is the limit (busy ~84 ms a frame).

## Legal

This repository contains no code, data, assets, shaders or keys from any game or console firmware. You need your
own legally obtained dump of a title you own. This project is not affiliated with or endorsed by Microsoft or any
publisher. The licences of the projects it includes are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the
whole is GPL-3.0-or-later ([LICENSE](LICENSE)).
