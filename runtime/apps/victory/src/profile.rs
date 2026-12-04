//! The runtime's default settings: the configuration the measured runs use,
//! applied at the start of `run` to every switch the environment does not set.
//! `VICTORY_PROFILE=none` applies none of them (every switch at its code
//! default, as before this table). A value given in the environment always
//! wins. Switches tied to one title (draws to leave out, lighting stand-ins),
//! paths and logging are not here.

/// (switch, value) of the default profile.
const DEFAULTS: &[(&str, &str)] = &[
    ("VICTORY_ADAPTIVE", "1"),
    ("VICTORY_ALIAS_VIEW", "1"),
    ("VICTORY_ASK_FLUSH", "1"),
    ("VICTORY_ASYNC_SUBMIT", "1"),
    ("VICTORY_BACK_ALL_DIFFER", "1"),
    ("VICTORY_BACK_FETCH_JOIN", "1"),
    ("VICTORY_BACK_NOTE_BATCH", "1"),
    ("VICTORY_BARRIER_SCOPED", "1"),
    ("VICTORY_BARRIERS", "native"),
    ("VICTORY_BUFFER_NO_CPU", "1"),
    ("VICTORY_CARD_AWAKE", "0"),
    ("VICTORY_CARD_BUFFERS_MB", "1536"),
    ("VICTORY_CARD_BUFFERS_MIN_KB", "64"),
    ("VICTORY_CARD_CPU_PLAIN", "1"),
    ("VICTORY_CARD_DIRTY_ORDERED", "1"),
    ("VICTORY_CARD_LIFE", "1"),
    ("VICTORY_CARD_REHASH_RUNS", "1"),
    ("VICTORY_CARD_STEPS", "2"),
    ("VICTORY_CARD_STEPS_LOOKUP", "1"),
    ("VICTORY_CARD_WINDOWS_FULL", "1"),
    ("VICTORY_CARD_WINDOWS_MB", "2048"),
    ("VICTORY_COMPARE_JOIN", "1"),
    ("VICTORY_COMPARE_SCOPED", "1"),
    ("VICTORY_COPY_PLAIN", "1"),
    ("VICTORY_CPU_DISCARD", "1"),
    ("VICTORY_DRAW_LEAN", "1"),
    ("VICTORY_EARLY_DEPTH", "1"),
    ("VICTORY_FAULT_UNLOCKED", "1"),
    ("VICTORY_FETCH_ONE", "1"),
    ("VICTORY_GUARD_BATCH", "1"),
    ("VICTORY_HASH_INDEX_CACHE", "1"),
    ("VICTORY_HASH_JOIN", "1"),
    ("VICTORY_HASH_WRITTEN_ONLY", "1"),
    ("VICTORY_HEAP_ON_USE", "1"),
    ("VICTORY_HEAP_SYNC_AT_SUBMIT", "1"),
    ("VICTORY_HEAP_SYNC_FIRST", "1"),
    ("VICTORY_HOST_RANGE_SPANS", "1"),
    ("VICTORY_INDIRECT_BATCH", "2"),
    ("VICTORY_INDIRECT_WINDOW", "1"),
    ("VICTORY_INPLACE", "0"),
    ("VICTORY_JOIN_COPIES", "1"),
    ("VICTORY_JOIN_PARTS", "8"),
    ("VICTORY_LAND_SKIP", "1"),
    ("VICTORY_LEAN_FLUSH", "1"),
    ("VICTORY_LEVELS_ON_DEMAND", "0"),
    ("VICTORY_MAP_THREADS", "1"),
    ("VICTORY_MERGE_GAP", "64"),
    ("VICTORY_MERGE_RUNS", "16384"),
    ("VICTORY_PARTIAL_STAMP", "1"),
    ("VICTORY_POOL_SMALL", "0"),
    ("VICTORY_PORT_DESCRIPTORS", "1"),
    ("VICTORY_PORT_ALL", "0"),
    ("VICTORY_PORT_CONSTANTS", "0"),
    ("VICTORY_PRELUDE_UPLOADS", "1"),
    ("VICTORY_QUEUE_DEFER", "1"),
    ("VICTORY_QUEUE_HOST_TEXTURES", "0"),
    ("VICTORY_RAM", "1"),
    ("VICTORY_REFRESH_BYTES", "1"),
    ("VICTORY_REFRESH_JOIN", "late"),
    ("VICTORY_REFRESH_STAMP", "1"),
    ("VICTORY_REFRESH_STAMP_RANGE", "1"),
    ("VICTORY_RELAY", "2"),
    ("VICTORY_RELAY_COPY", "1"),
    ("VICTORY_RIPE_BLOCKS", "0"),
    ("VICTORY_SEND_BAR", "1"),
    ("VICTORY_SEND_CHANGED", "1"),
    ("VICTORY_SEND_GIVE_BACK", "1"),
    ("VICTORY_SEND_OVERLAP", "1"),
    ("VICTORY_SEND_RUNS", "65536"),
    ("VICTORY_SEND_WIDE", "1"),
    ("VICTORY_SHOW_AFTER", "1"),
    ("VICTORY_SHOW_NEW_LATER", "1"),
    ("VICTORY_SOFT_VIEWS", "copies"),
    ("VICTORY_SPANS_QUICK", "1"),
    ("VICTORY_SUBMIT", "3"),
    ("VICTORY_SYNC_FINE", "1"),
    ("VICTORY_SYNC_IN_PLACE", "1"),
    ("VICTORY_SYNC_WIDE", "1"),
    ("VICTORY_TABLED_REREAD", "1"),
    ("VICTORY_TEXTURE_CATCHUP", "0"),
    ("VICTORY_TEXTURE_NO_WAIT", "1"),
    ("VICTORY_TEXTURE_POOL", "1"),
    ("VICTORY_TEXTURE_STAGE_MS", "16"),
    ("VICTORY_TEXTURE_USE", "2"),
    ("VICTORY_THIN", "1"),
    ("VICTORY_UNDER_SPAN", "1"),
    ("VICTORY_UNWATCHED_DIFF", "1"),
    ("VICTORY_UPDATE_SCRATCH", "1"),
    ("VICTORY_UPLOAD_AHEAD", "1"),
    ("VICTORY_VRAM_PRIORITY", "1"),
    ("VICTORY_WATCH_ASK_INDEX", "1"),
    ("VICTORY_WATCH_MEMO", "1"),
    ("VICTORY_WATCH_SHARDS", "64"),
    ("VICTORY_WAVE_PAIRS", "1"),
    ("VICTORY_WC_NO_BACK", "1"),
    ("VICTORY_WC_NO_BACK_MIN_KB", "1024"),
    ("VICTORY_WIDE_BACK", "1"),
    ("VICTORY_WIDE_MERGE", "1"),
    ("VICTORY_WINDOW_KB", "64"),
    ("VICTORY_WINDOW_HEAT", "1"),
    ("VICTORY_WINDOW_NO_CPU", "1"),
    ("VICTORY_WINDOW_UNIFY", "2"),
];

/// Sets every switch of [`DEFAULTS`] the environment leaves unset, unless
/// `VICTORY_PROFILE=none`. Call it first in `run`, before any thread starts and
/// before any switch is read. Returns how many were set.
pub fn apply() -> usize {
    if std::env::var_os("VICTORY_PROFILE").is_some_and(|v| v == "none") {
        return 0;
    }
    let mut set = 0;
    for &(name, value) in DEFAULTS {
        if std::env::var_os(name).is_none() {
            // SAFETY: called at the start of `run`, while this is the only
            // thread of the process that reads or writes the environment.
            unsafe { std::env::set_var(name, value) };
            set += 1;
        }
    }
    set
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_profile_has_no_duplicates_and_only_runtime_switches() {
        let mut names: Vec<&str> = super::DEFAULTS.iter().map(|d| d.0).collect();
        names.sort_unstable();
        let all = names.len();
        names.dedup();
        assert_eq!(all, names.len(), "a switch twice in the profile");
        assert!(names.iter().all(|n| n.starts_with("VICTORY_")));
        for excluded in ["VICTORY_LEAVE_OUT", "VICTORY_KEYS", "VICTORY_FRAMEGEN", "VICTORY_AMBIENT", "VICTORY_LOG"] {
            assert!(!names.contains(&excluded), "{excluded} is per run or per title");
        }
    }
}
