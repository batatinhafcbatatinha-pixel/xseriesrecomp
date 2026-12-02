//! Prototype of a second translator (wave 11, front 2): console shader code to an own
//! semantic SSA IR ([`sir`]), whole-function analyses ([`analysis`]), rewrites that carry
//! their proof ([`rules`]), then target code ([`dxil`]; [`spirv`] for a subset).
//!
//! The working translator (`victory_shader::emit`) is untouched and stays the default;
//! nothing in the runtime calls this crate. Coverage is a subset of compute programs
//! ([`lift`] says what it reuses of the old translator's front and why); whatever it does
//! not cover is refused with a reason, which is where a switch-over would fall back to the
//! old translator per shader.

pub mod analysis;
pub mod asm;
pub mod corpus;
pub mod dxil;
pub mod interp;
pub mod lift;
pub mod mask;
pub mod rules;
pub mod sir;

use victory_shader::emit::HostShader;
use victory_shader::{NativeProgram, ShaderError, io, resource, spill, structure};

/// A program through the whole new pipeline.
pub struct Translated {
    pub shader: HostShader,
    pub stats: rules::Stats,
    /// Operations of the lane before and after the rules.
    pub ops: (usize, usize),
    /// Machine instructions with a lifting rule, and all.
    pub covered: (usize, usize),
}

/// The front shared with the old translator, then [`lift::lift`].
pub fn lift_program(native: &NativeProgram) -> Result<lift::Lifted, ShaderError> {
    let p = spill::build(native)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, native)?;
    let st = st?;
    lift::lift(native, &p, &st, &io, &res)
}

/// [`lift::survey`] of a program, then the rules: what the proofs reach in a program the
/// prototype cannot translate yet. Offline numbers only.
pub fn survey_program(native: &NativeProgram) -> Result<(lift::Lifted, rules::Stats, (usize, usize)), ShaderError> {
    let p = spill::build(native)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, native)?;
    let st = st?;
    let mut l = lift::survey(native, &p, &st, &io, &res)?;
    rules::dead_code(&mut l.func)?;
    let before = l.func.live_count();
    let stats = rules::optimise(&mut l.func)?;
    let after = l.func.live_count();
    Ok((l, stats, (before, after)))
}

/// Translates a compute program; `optimise`: with the rules (without: every node expanded
/// as the old translator expands it).
pub fn translate(native: &NativeProgram, optimise: bool) -> Result<Translated, ShaderError> {
    let lifted = lift_program(native)?;
    let mut f = lifted.func;
    rules::dead_code(&mut f)?;
    let before = f.live_count();
    let stats = if optimise { rules::optimise(&mut f)? } else { rules::Stats::default() };
    let facts = analysis::analyse(&f);
    let shader = dxil::emit(&f, &facts)?;
    Ok(Translated { shader, stats, ops: (before, f.live_count()), covered: (lifted.covered, lifted.total) })
}

/// The old translator's output for the same program (its default settings).
pub fn translate_old(native: &NativeProgram) -> Result<HostShader, ShaderError> {
    let p = spill::build(native)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, native)?;
    let st = st?;
    victory_shader::emit::lower_compute(native, &p, &st, &io, &res)
}

/// What the whole-function proofs of a program say to the OLD code generator
/// ([`victory_shader::emit::door::Hints`]): the machine offsets whose legacy products and
/// min/max are proven equal to the host's own (this crate's range analysis over a survey of
/// the program, [`lift::survey`]), and the vector writes that keep no old value
/// (`victory_shader::emit::proven`, the analysis behind `VICTORY_SHADER_PROVEN`). Returns
/// (sites proven, sites) for legacy and min/max, and the write verdicts: quiet, join, loop
/// exit, cross-lane, guard.
///
/// A legacy or min/max site counts only if every operation lifted from it has its proof.
pub fn hints(native: &NativeProgram) -> Result<(victory_shader::emit::door::Hints, [(usize, usize); 2], [usize; 5]), ShaderError> {
    use std::collections::HashMap;
    let p = spill::build(native)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, native)?;
    let st = st?;
    let writes = victory_shader::emit::proven::analyse(&p, &st);
    let mut l = lift::survey(native, &p, &st, &io, &res)?;
    let mut lifted: [HashMap<u32, u32>; 2] = Default::default();
    for (n, i) in l.func.insts.iter().enumerate() {
        let kind = match i.op {
            sir::Op::LegacyMul => 0,
            sir::Op::FMin | sir::Op::FMax => 1,
            _ => continue,
        };
        *lifted[kind].entry(l.func.origin[n]).or_default() += 1;
    }
    // (the range rules only: this crate's own guard rule is not what the hints carry)
    l.func.guard_writes.clear();
    l.func.plain_writes.clear();
    rules::dead_code(&mut l.func)?;
    let stats = rules::optimise(&mut l.func)?;
    let mut proven: [HashMap<u32, u32>; 2] = Default::default();
    for &(rule, offset, _) in &stats.proofs {
        *proven[usize::from(rule != "legacy")].entry(offset).or_default() += 1;
    }
    let mut h = victory_shader::emit::door::Hints { quiet: writes.quiet, ..Default::default() };
    let mut counts = [(0, 0); 2];
    for kind in 0..2 {
        for (&offset, &n) in &lifted[kind] {
            counts[kind].1 += 1;
            if proven[kind].get(&offset) == Some(&n) {
                counts[kind].0 += 1;
                let set = if kind == 0 { &mut h.legacy } else { &mut h.minmax };
                set.insert(offset as usize);
            }
        }
    }
    Ok((h, counts, writes.counts))
}
