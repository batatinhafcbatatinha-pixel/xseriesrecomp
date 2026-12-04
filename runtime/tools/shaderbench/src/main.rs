//! `shaderbench`: times one translated compute shader on the host card.
//!
//! An offline measurement tool (no title, no runtime): it translates a console container
//! (`.cdxil`, as `victory translate`'s `VICTORY_DUMP_MATCH` writes them) with the translator
//! switches in the environment, or takes a ready DXIL container (`--dxil`), makes the compute
//! pipeline the runtime would make, binds SYNTHETIC resources of realistic size where the
//! translator's resource tracking says the program reads them, and times the dispatch with
//! timestamp queries over many repetitions.
//!
//! What the numbers mean: the cost of the instructions the driver made of this DXIL, on data
//! that is not the title's. Memory waits depend on real data sizes and access patterns, loop
//! trip counts and branches on real values: they are not reproduced. Compare variants of the
//! same program under the same bindings, not these times with a frame's.
//!
//! Output: one JSON line on stdout. `--help` for the options.

#[cfg(windows)]
mod bench;

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    bench::main()
}

#[cfg(not(windows))]
fn main() {
    eprintln!("shaderbench needs Windows and D3D12");
}
