//! Diagnostics: the bytes of host resources that draws and dispatches bind,
//! counted once per frame per resource, by where each resource lives.
//!
//! `VICTORY_READ_CENSUS=1` turns it on (off by default; diagnostics builds
//! only). Every resource a draw or dispatch binds for reading or writing
//! (vertex and index buffers, root views, descriptor-table views, buffers
//! of a heap that shaders pick by index, copies of title memory read by
//! address, indirect arguments, render and depth targets) is stamped with
//! the number of the frame; the first stamp of a frame adds its bytes to
//! its class. A second stamp does the same over the interval of the line,
//! which gives the bytes all frames of that interval touched together.
//!
//! The line, logged once a second with the frame-rate line, reads:
//! `read census per frame: <class> <MB> (<n>), ...; over the line's <k>
//! frames together: <class> <MB>, ...`. Per frame is the mean over the
//! frames presented since the last line. Classes:
//! - `title copies` / `title windows` / `title in place`: copies of title
//!   memory (title buffers, windows outside buffers, title memory itself
//!   placed in a heap) in PC memory the card reads over the bus;
//! - `upload`: constants and argument copies put in a list's scratch
//!   memory per draw (summed per use, not by resource);
//! - `card buffers`: buffers in the card's own memory (copies of title
//!   buffers on the card, and other default-heap buffers);
//! - `card mapped`: buffers in card memory the CPU maps;
//! - `pool textures`: host textures cut from the texture blocks
//!   (`crate::pool`); `committed textures`: host textures with their own
//!   allocation (targets, depth, unordered access, the rest);
//! - `tiled textures`: textures without memory of their own (`crate::tiles`;
//!   counted, 0 bytes);
//! - `other`: buffers in another heap kind (upload, readback, custom L1).
//!
//! Classes are found once per resource from its heap properties. What it
//! does not see: textures shaders pick from a heap by index without a table
//! naming them (the heap pass makes them ready, no draw says it reads them),
//! depth twins, and the host's own buffers bound by address (the memory
//! directory's faults buffer, stride tables).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_L0, ID3D12Resource,
};

/// Where a bound resource lives.
#[derive(Clone, Copy)]
pub(crate) enum Class {
    TitleBuffers = 0,
    TitleWindows = 1,
    TitleInPlace = 2,
    Upload = 3,
    CardBuffers = 4,
    CardMapped = 5,
    PoolTextures = 6,
    CommittedTextures = 7,
    TiledTextures = 8,
    Other = 9,
}

const CLASSES: usize = 10;
const NAMES: [&str; CLASSES] = [
    "title copies",
    "title windows",
    "title in place",
    "upload",
    "card buffers",
    "card mapped",
    "pool textures",
    "committed textures",
    "tiled textures",
    "other",
];

/// Whether the census runs (`VICTORY_READ_CENSUS=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READ_CENSUS").is_some_and(|v| v == "1"))
}

/// Frames presented (starts at 1: a stamp of 0 is no frame) and lines
/// logged.
static FRAME: AtomicU64 = AtomicU64::new(1);
static LINE: AtomicU64 = AtomicU64::new(1);
/// Since the last line: bytes and resources per class, first seen in their
/// frame (summed over frames), and first seen in the line's interval.
static FRAME_BYTES: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static FRAME_COUNT: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static LINE_BYTES: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Textures the pass over slots picked by index looked at ([`picked`]):
/// bytes and count first seen in their frame, bytes first seen in the
/// line's interval.
static PICKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// What a resource carries for the census: its last frame and line stamps
/// and its class once found (0: not yet; else the class + 1).
#[derive(Default)]
pub(crate) struct Seen {
    frame: AtomicU64,
    line: AtomicU64,
    class: AtomicU8,
}

impl Seen {
    /// Whether this is the first time in the frame, and in the line's
    /// interval, that it is seen.
    fn firsts(&self) -> (bool, bool) {
        let frame = FRAME.load(Relaxed);
        let line = LINE.load(Relaxed);
        let new_frame =
            self.frame.load(Relaxed) != frame && self.frame.swap(frame, Relaxed) != frame;
        let new_line = self.line.load(Relaxed) != line && self.line.swap(line, Relaxed) != line;
        (new_frame, new_line)
    }

    /// Counts `bytes` for the class `find` gives (asked once), if this is
    /// the resource's first binding in the frame or the line's interval.
    fn bound(&self, bytes: u64, find: impl FnOnce() -> Class) {
        let (new_frame, new_line) = self.firsts();
        if !new_frame && !new_line {
            return;
        }
        let known = self.class.load(Relaxed);
        let class = if known == 0 {
            let c = find() as u8;
            self.class.store(c + 1, Relaxed);
            usize::from(c)
        } else {
            usize::from(known - 1)
        };
        if new_frame {
            FRAME_BYTES[class].fetch_add(bytes, Relaxed);
            FRAME_COUNT[class].fetch_add(1, Relaxed);
        }
        if new_line {
            LINE_BYTES[class].fetch_add(bytes, Relaxed);
        }
    }
}

/// The class of a buffer by its heap: `window`/`placed` say which kind of
/// title memory copy one in PC memory is.
fn buffer_class(buffer: &ID3D12Resource, window: bool, placed: bool) -> Class {
    let mut props = D3D12_HEAP_PROPERTIES::default();
    let mut flags = D3D12_HEAP_FLAGS::default();
    // SAFETY: a live buffer; out pointers are ours.
    if unsafe { buffer.GetHeapProperties(Some(&mut props), Some(&mut flags)) }.is_err() {
        return Class::Other;
    }
    let custom = props.Type == D3D12_HEAP_TYPE_CUSTOM;
    let pc = custom && props.MemoryPoolPreference == D3D12_MEMORY_POOL_L0;
    if placed {
        Class::TitleInPlace
    } else if pc && window {
        Class::TitleWindows
    } else if pc {
        Class::TitleBuffers
    } else if props.Type == D3D12_HEAP_TYPE_DEFAULT {
        Class::CardBuffers
    } else if props.Type == D3D12_HEAP_TYPE_GPU_UPLOAD || custom {
        Class::CardMapped
    } else if props.Type == D3D12_HEAP_TYPE_UPLOAD {
        Class::Upload
    } else {
        Class::Other
    }
}

/// A host copy of title memory (or a card buffer shaped as one) a draw or
/// dispatch binds.
pub(crate) fn buffer(shadow: &crate::shadow::Shadow) {
    if !on() {
        return;
    }
    shadow.census().bound(shadow.width(), || {
        buffer_class(&shadow.buffer, shadow.is_window(), shadow.is_placed())
    });
}

/// A title texture a draw or dispatch binds: its host copy, if made.
pub(crate) fn texture(this: crate::object::This) {
    if !on() {
        return;
    }
    let Some(host) = crate::resource::made_copy(this) else {
        return;
    };
    host.census.bound(host.census_bytes(), || {
        if host.tiled.is_some() {
            Class::TiledTextures
        } else if crate::pool::pooled(&host.texture) {
            Class::PoolTextures
        } else {
            Class::CommittedTextures
        }
    });
}

/// A title texture the pass over slots shaders pick by index looked at
/// (`draw.rs` `heap_textures`): such shaders may read any of them, and no
/// draw says which. Counted apart from the classes (most are pool
/// textures).
pub(crate) fn picked(this: crate::object::This) {
    if !on() {
        return;
    }
    let Some(host) = crate::resource::made_copy(this) else {
        return;
    };
    let (new_frame, new_line) = host.census_picked.firsts();
    if new_frame {
        PICKED[0].fetch_add(host.census_bytes(), Relaxed);
        PICKED[1].fetch_add(1, Relaxed);
    }
    if new_line {
        PICKED[2].fetch_add(host.census_bytes(), Relaxed);
    }
}

/// Bytes a draw put into a list's scratch memory (counted per use).
pub(crate) fn upload(bytes: u64) {
    if !on() {
        return;
    }
    FRAME_BYTES[Class::Upload as usize].fetch_add(bytes, Relaxed);
    FRAME_COUNT[Class::Upload as usize].fetch_add(1, Relaxed);
    LINE_BYTES[Class::Upload as usize].fetch_add(bytes, Relaxed);
}

/// A frame was presented: the next bindings are the next frame's.
pub(crate) fn presented() {
    if !on() {
        return;
    }
    FRAME.fetch_add(1, Relaxed);
    FRAMES.fetch_add(1, Relaxed);
}

/// Logs the line (with the frame-rate line) and starts the next interval.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let frames = FRAMES.swap(0, Relaxed);
    LINE.fetch_add(1, Relaxed);
    if frames == 0 {
        return;
    }
    let mb = |b: u64| b as f64 / f64::from(1 << 20);
    let mut per_frame = String::new();
    let mut together = String::new();
    let (mut all_frame, mut all_line, mut bus_frame) = (0u64, 0u64, 0u64);
    for c in 0..CLASSES {
        let bytes = FRAME_BYTES[c].swap(0, Relaxed);
        let count = FRAME_COUNT[c].swap(0, Relaxed);
        let line = LINE_BYTES[c].swap(0, Relaxed);
        all_frame += bytes;
        all_line += line;
        if c <= Class::Upload as usize || c == Class::Other as usize {
            bus_frame += bytes;
        }
        if !per_frame.is_empty() {
            per_frame.push_str(", ");
            together.push_str(", ");
        }
        per_frame.push_str(&format!(
            "{} {:.1} MB ({:.0})",
            NAMES[c],
            mb(bytes) / frames as f64,
            count as f64 / frames as f64
        ));
        together.push_str(&format!("{} {:.0} MB", NAMES[c], mb(line)));
    }
    let picked = PICKED.each_ref().map(|p| p.swap(0, Relaxed));
    tracing::info!(
        "read census per frame (VICTORY_READ_CENSUS): {per_frame}; all {:.0} MB, of PC memory {:.0} MB; \
         over the line's {frames} frames together: {together}; all {:.0} MB; textures the pass over \
         slots picked by index looked at: {:.1} MB ({:.0}) per frame, {:.0} MB together",
        mb(all_frame) / frames as f64,
        mb(bus_frame) / frames as f64,
        mb(all_line),
        mb(picked[0]) / frames as f64,
        picked[1] as f64 / frames as f64,
        mb(picked[2])
    );
}
