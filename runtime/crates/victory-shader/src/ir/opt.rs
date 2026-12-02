//! The switch of the translator's SSA clean-up beyond `VICTORY_SHADER_OPT`.
//!
//! `VICTORY_SHADER_IR` | off | `1`: the translated module's joins, selects, moves between lanes
//! and constant and raw buffer reads carry floats as floats instead of as `i32` bits cast there
//! and back (`emit/bitcode/retype.rs`, pass `bitcode::opt::TYPES`); what both sides of a branch
//! compute alike is computed once before it (`bitcode::opt::HOIST`); `v_mul_legacy_f32 x, x` is
//! a plain product (`emit/lower.rs` `legacy_mul`). Every form is exact: the same bits for every
//! input. Part of the translation and of the shader cache key (the literal is in this crate:
//! `VICTORY_SHADER_SWITCHES`). | `shader/ir/opt.rs` `on`
//!
//! Where the work is done: the console-level form (`ir::Program`) is one SSA value per register
//! dword and keeps each machine instruction as it is; the lowering turns it into DXIL one
//! instruction at a time with every register an SSA value (no register arrays: nothing is
//! stored to and reloaded from an emulated register file), and `bitcode::opt` then numbers
//! values over the dominator tree (`REUSE`), folds integer constants and identities (`FOLD`),
//! drops what nothing reads (`DEAD`) and uses what a branch says (`FACTS`). The passes of this
//! switch act on the same module, where the types the lowering chose are visible.

/// `VICTORY_SHADER_IR=1`: see the module. Off when unset; on with [`pipe`].
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_IR.get() {
        return on;
    }
    if pipe() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_IR").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's setting of [`on`], for its thread only.
    pub(crate) static TEST_IR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_SHADER_PIPE=1` (off when unset): the translated module goes through one pass
/// pipeline run to a fixed point (`emit/bitcode/pipe.rs`): value numbering, folding, branch
/// facts, the lanes a value is seen in (guard selects of guarded sequences), shift and mask
/// chains, hoisting, float joins as floats, dead code. Implies [`on`]. Every form is exact.
/// Part of the translation and of the shader cache key (`VICTORY_SHADER_SWITCHES`).
pub fn pipe() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PIPE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_PIPE").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's setting of [`pipe`], for its thread only.
    pub(crate) static TEST_PIPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
