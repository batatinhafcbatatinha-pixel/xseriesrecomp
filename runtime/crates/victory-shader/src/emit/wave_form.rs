//! `VICTORY_WAVE_FORM=1` (off when unset or any other value): the lowering of a program is
//! chosen by what it needs of the console's 64-lane wave, not by what it was compiled for.
//! Off, every switch below is the path of before, bit for bit. Part of the translation: the
//! shader cache keys on it through `VICTORY_SHADER_SWITCHES`.

use std::cell::Cell;

thread_local! {
    /// Tests: this thread's value of the switch, whatever the environment says.
    pub(crate) static TEST_FORM: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the classified forms are on.
pub(crate) fn on() -> bool {
    if let Some(v) = TEST_FORM.with(Cell::get) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WAVE_FORM").is_ok_and(|v| v.trim() == "1"))
}
