# Sources

Where each part of the repository comes from, what was changed and what was left out. Licences and authors are
in `../THIRD_PARTY_NOTICES.md`.

## What is in the tree

| Path | Origin | Licence |
|---|---|---|
| `runtime/` | VIctory (`github.com/Marvisak/VIctory`) with public GPL-3.0 forks of it and our changes, merged by hand (below). A plain copy: no subtree, no upstream history. | GPL-3.0-or-later |
| `third_party/tombox-pe/` | The PE parser crate of TomBox (drycheetah84), as continued in omonkeyz/xbox-emulator. Copied unchanged; only xsr uses it. | MIT OR Apache-2.0 for TomBox's code, GPL-3.0-or-later for the later changes |
| `tools/port-installer/` | Git submodule: our launcher repository (port_gfx, port_input). | MIT |
| `xsr/`, `host/`, `build.py`, `tools/`, `tests/`, `launcher.json` | This repository. | GPL-3.0-or-later |

GPL-3.0, GPL-3.0-or-later, MIT and Apache-2.0 combine; the whole is GPL-3.0-or-later.

## Gaps

- **The runtime's format tables.** VIctory's tree has one binary file,
  `crates/victory-formats/src/bcpack-tables.bin` (constant tables of a texture compression format). Its own asset
  policy (`runtime/docs/asset-policy.md`) says the project's licence does not cover that file, so it is not
  committed and git ignores it. The build embeds it: `build.py victory` takes it from `XSR_VICTORY_TABLES` or
  `<deps>/victory/` and stops with a message when it is not there. Writing those tables from the format's public
  description would close the gap.
- **Vendor SDKs.** The runtime's upscaling and frame generation use NVIDIA and AMD files that the scripts in
  `runtime/` fetch on the player's machine; they are never committed.

## The runtime's history

`runtime/` started as VIctory's main with a public GPL-3.0 fork of it on top (2026-11-24) and our changes, each
marked `xseriesrecomp` where it was written. Later steps, all merged by hand without the forks' histories:

- **2026-11-26.** VIctory's main at `63bcca4` (271 commits in two days; 56 files conflicted). For one day the two
  graphics crates stayed on the fork's line.
- **2026-11-27.** A three-way merge of `github.com/trustno1-coder/VIctory-NVIDIA` at `d12eb1b2` (base `a26859fc`;
  42 files, 344 conflict regions), and 30 commits ported from `github.com/Spaghetih/victory-sley-fork`
  (`ba6ce8e7`) and `github.com/Belobug/VIctory-Belobug-AMD` (`4eb6cfdf`). The live write-watch and copy-back path
  of ours stayed the default; the other line's features (vendor-SDK upscaling and frame generation, F1 settings,
  F3 statistics, a second queue line, indirect merging) sit behind their own switches.
- **Pieces of other forks.** Paired wave lowering from `github.com/Op-lite/victory-scarlett` and
  `github.com/soldsawn/victory-nvidia-8gb`; renderer port 1 and mesh fixes from `github.com/avatarmanz/VIctory-7900XTX`;
  renderer port 2 adapted from the GPL-3.0 project mandy; empty-structure probe rays from
  `github.com/Op-lite/victory-scarlett`. Each commit names what it took.
- **Since then.** The refactor of the runtime (memory classes, landing and submission, the census switches), on
  our own branch; `runtime/` is a copy of that branch's tracked files.

Left out of the runtime on purpose: the format tables above, the launchers and scripts that named a title, and
the forks' CI workflows (they do not run from a subfolder).

## Looked at, not taken

| Project | Licence | Why not |
|---|---|---|
| ivall/xcl | GPL-2.0-only | Cannot be combined with GPL-3.0 code. Read as reference only (design notes). |
| Freminet/ScarlettX | none (all rights reserved) | Nothing may be copied. Read as reference only (public docs). |
| Other Series runtimes and recompilation projects | GPL-3.0 / MIT | Imported earlier and removed: the front end now uses only the runtime above. |
