//! The title's enhanced barrier groups, translated to the host's own.
//!
//! `VICTORY_BARRIERS` (read once; xseriesrecomp RUNTIME-SWITCHES style):
//! unset keeps today's path (one legacy UAV barrier with no resource per
//! group, or per-resource ones with `VICTORY_BARRIER_SCOPED=1`);
//! `native` records the title's groups as host enhanced barriers (its
//! sync and access bits, global barriers as global, buffer barriers on the
//! host buffer that holds the title's range; texture barriers keep their
//! sync and access as a global barrier, never their layouts, as the layer
//! moves host textures between states itself, `list::ensure_state`);
//! `merge` is `native` and also merges the layer's own back-to-back waits
//! (the indirect clamps wait for earlier shader writes only when some were
//! recorded since the last wait; no second wait behind a clamp). Hosts
//! without enhanced barriers, and groups that cannot be read or resolved,
//! keep today's path.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// How the layer orders what it records: 0 as it was, 1 the title's groups
/// native, 2 also its own waits merged.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("VICTORY_BARRIERS").as_deref() {
        Ok("native") => 1,
        Ok("merge") => 2,
        _ => 0,
    })
}

/// Counts one barrier call at a site of the layer's own (diagnostics).
macro_rules! site {
    ($c:ident) => {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::copystat::add(crate::copystat::C::$c, 1);
    };
}
pub(crate) use site;

/// Sync and access, before and after, as the title wrote them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Masks {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

/// What a title barrier names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Item {
    Global(Masks),
    Buffer(u64, Masks),
    Texture(u64, Masks),
}

const SYNC_ALL: u32 = 1;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
const ACCESS_SHADER_RESOURCE: u32 = 0x80;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
/// Access bits a buffer can have: vertex, constant, index, unordered access,
/// shader resource, stream output, indirect argument, copy dest and source,
/// acceleration structure read and write.
const BUFFER_ACCESS: u32 = 0x1 | 0x2 | 0x4 | 0x10 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x4000 | 0x8000;

impl Masks {
    fn read(bytes: &[u8]) -> Option<Masks> {
        let word = |i: usize| Some(u32::from_ne_bytes(bytes.get(i * 4..i * 4 + 4)?.try_into().ok()?));
        Some(Masks {
            sync_before: word(0)?,
            sync_after: word(1)?,
            access_before: word(2)?,
            access_after: word(3)?,
        })
    }

    /// Both sides together: waits for what either waits for.
    fn union(self, o: Masks) -> Masks {
        let access = |a: u32, b: u32| {
            if a & !ACCESS_NO_ACCESS == 0 && b & !ACCESS_NO_ACCESS == 0 {
                a | b
            } else {
                (a | b) & !ACCESS_NO_ACCESS
            }
        };
        let mut m = Masks {
            sync_before: self.sync_before | o.sync_before,
            sync_after: self.sync_after | o.sync_after,
            access_before: access(self.access_before, o.access_before),
            access_after: access(self.access_after, o.access_after),
        };
        // Access with nothing to sync on is not valid: wait on everything.
        if m.sync_before == 0 && m.access_before & !ACCESS_NO_ACCESS != 0 {
            m.sync_before = SYNC_ALL;
        }
        if m.sync_after == 0 && m.access_after & !ACCESS_NO_ACCESS != 0 {
            m.sync_after = SYNC_ALL;
        }
        m
    }

    /// The title's next reader of indirect arguments is the layer's clamp
    /// first (a compute pass that reads them as a shader resource): the
    /// barrier makes them visible to it too.
    fn for_layer(mut self) -> Masks {
        if self.sync_after & SYNC_EXECUTE_INDIRECT != 0 || self.access_after & ACCESS_INDIRECT_ARGUMENT != 0 {
            self.sync_after |= SYNC_COMPUTE_SHADING;
            self.access_after &= !ACCESS_NO_ACCESS;
            self.access_after |= ACCESS_SHADER_RESOURCE;
        }
        self
    }

    fn buffer_legal(self) -> bool {
        let legal = |a: u32| a == ACCESS_NO_ACCESS || a & !BUFFER_ACCESS == 0;
        legal(self.access_before) && legal(self.access_after)
    }
}

/// The title's groups `(count, groups)` as owned descriptions, as
/// [`crate::scoped::names`] reads them (public D3D12 layouts). `None` if
/// something cannot be read or is of a kind not known.
pub(crate) fn parse(count: u32, groups: *const u8) -> Option<Vec<Item>> {
    fn read(at: usize, len: usize) -> Option<Vec<u8>> {
        let mut bytes = vec![0; len];
        crate::host::read_into(at as *const u8, &mut bytes).then_some(bytes)
    }
    if count > 4096 || (count != 0 && groups.is_null()) {
        return None;
    }
    let mut items = Vec::new();
    for i in 0..count as usize {
        let group = read((groups as usize).checked_add(i * 16)?, 16)?;
        let kind = u32::from_ne_bytes(group[0..4].try_into().ok()?);
        let n = u32::from_ne_bytes(group[4..8].try_into().ok()?) as usize;
        let at = u64::from_ne_bytes(group[8..16].try_into().ok()?) as usize;
        if n == 0 {
            continue;
        }
        let (stride, offset) = match kind {
            0 => (size_of::<D3D12_GLOBAL_BARRIER>(), None),
            1 => (
                size_of::<D3D12_TEXTURE_BARRIER>(),
                Some(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource)),
            ),
            2 => (
                size_of::<D3D12_BUFFER_BARRIER>(),
                Some(std::mem::offset_of!(D3D12_BUFFER_BARRIER, pResource)),
            ),
            _ => return None,
        };
        if n > 65536 || at == 0 {
            return None;
        }
        let bytes = read(at, n.checked_mul(stride)?)?;
        for j in 0..n {
            let b = &bytes[j * stride..(j + 1) * stride];
            let masks = Masks::read(b)?;
            items.push(match offset {
                None => Item::Global(masks),
                Some(o) => {
                    let name = u64::from_ne_bytes(b[o..o + 8].try_into().ok()?);
                    if name == 0 {
                        return None;
                    }
                    if kind == 1 {
                        Item::Texture(name, masks)
                    } else {
                        Item::Buffer(name, masks)
                    }
                }
            });
        }
    }
    Some(items)
}

/// What the host records for a title's groups: at most one global barrier,
/// and one barrier on each host buffer.
#[derive(Debug, PartialEq)]
pub(crate) struct Plan<R> {
    pub global: Option<Masks>,
    pub buffers: Vec<(R, Masks)>,
}

/// Maps the title's barriers. `resolve` gives the host buffers (with an
/// identity to merge by) that hold a named buffer. `None` if one cannot be
/// resolved or its access does not fit a buffer: the caller keeps today's
/// path, never an omitted barrier.
pub(crate) fn plan<R>(
    items: &[Item],
    mut resolve: impl FnMut(u64) -> Option<Vec<(usize, R)>>,
) -> Option<Plan<R>> {
    let mut global: Option<Masks> = None;
    let mut buffers: Vec<(usize, R, Masks)> = Vec::new();
    for item in items {
        match *item {
            // A texture keeps what it waits for and makes visible; its
            // layouts are the layer's (`list::ensure_state`).
            Item::Global(m) | Item::Texture(_, m) => {
                global = Some(global.map_or(m, |g| g.union(m)));
            }
            Item::Buffer(name, m) => {
                if !m.buffer_legal() {
                    return None;
                }
                for (key, r) in resolve(name)? {
                    match buffers.iter_mut().find(|b| b.0 == key) {
                        Some(b) => b.2 = b.2.union(m),
                        None => buffers.push((key, r, m)),
                    }
                }
            }
        }
    }
    let global = global.map(Masks::for_layer);
    let buffers = buffers.into_iter().map(|(_, r, m)| (r, m.for_layer())).collect();
    Some(Plan { global, buffers })
}

/// Whether the host device has enhanced barriers (read once).
fn enhanced(list: &ID3D12GraphicsCommandList) -> bool {
    static ENHANCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENHANCED.get_or_init(|| {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: a live list; the device it came from.
        if unsafe { list.GetDevice(&mut device) }.is_err() {
            return false;
        }
        let Some(device) = device else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
                .is_ok()
                && o.EnhancedBarriersSupported.as_bool()
        }
    })
}

/// The host buffers (`shadow::peek`) that hold the title buffer `name`.
fn host_buffers(name: u64) -> Option<Vec<(usize, ID3D12Resource)>> {
    let this = name as crate::object::This;
    if !crate::resource::is_resource(this) {
        return None;
    }
    let (at, len) = crate::resource::buffer_bytes(this)?;
    let buffer = crate::shadow::peek(at as u64, len)?.buffer.clone();
    Some(vec![(buffer.as_raw() as usize, buffer)])
}

/// Records the title's groups into `list` as host enhanced barriers. False,
/// with nothing recorded, if they cannot be (the caller keeps today's path).
/// True also says the list now waited for what it had recorded if the
/// plan has a global barrier that waits on all of it.
pub(crate) fn record(list: &crate::host::HostList, count: u32, groups: *const u8) -> Option<bool> {
    if level() == 0 || !enhanced(&list.list) {
        return None;
    }
    let items = parse(count, groups)?;
    let plan = plan(&items, host_buffers)?;
    let l7 = list.list.cast::<ID3D12GraphicsCommandList7>().ok()?;
    for (resource, _) in &plan.buffers {
        list.keep(resource);
    }
    let global = plan.global.map(|m| D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(m.sync_before as i32),
        SyncAfter: D3D12_BARRIER_SYNC(m.sync_after as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(m.access_before as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(m.access_after as i32),
    });
    let buffers: Vec<D3D12_BUFFER_BARRIER> = plan
        .buffers
        .iter()
        .map(|(resource, m)| D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(m.sync_before as i32),
            SyncAfter: D3D12_BARRIER_SYNC(m.sync_after as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(m.access_before as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(m.access_after as i32),
            // Borrowed: the barrier is consumed now and never released.
            // SAFETY: a live resource kept by the list.
            pResource: std::mem::ManuallyDrop::new(Some(unsafe { ID3D12Resource::from_raw(resource.as_raw()) })),
            Offset: 0,
            Size: u64::MAX,
        })
        .collect();
    let mut out = Vec::with_capacity(2);
    if let Some(g) = &global {
        out.push(D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: g },
        });
    }
    if !buffers.is_empty() {
        out.push(D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr() },
        });
    }
    if !out.is_empty() {
        // SAFETY: an open list; the descriptions live through the call.
        unsafe { l7.Barrier(&out) };
    }
    Some(plan.global.is_some_and(|m| m.sync_before == SYNC_ALL))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(sb: u32, sa: u32, ab: u32, aa: u32) -> Masks {
        Masks { sync_before: sb, sync_after: sa, access_before: ab, access_after: aa }
    }

    fn words(m: Masks) -> Vec<u8> {
        [m.sync_before, m.sync_after, m.access_before, m.access_after]
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect()
    }

    fn group(kind: u32, n: u32, at: *const u8) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[..4].copy_from_slice(&kind.to_ne_bytes());
        bytes[4..8].copy_from_slice(&n.to_ne_bytes());
        bytes[8..].copy_from_slice(&(at as u64).to_ne_bytes());
        bytes
    }

    #[test]
    fn reads_the_three_kinds_with_their_masks_and_names() {
        let global = words(m(1, 2, 3, 4));
        let mut buffer = vec![0u8; size_of::<D3D12_BUFFER_BARRIER>()];
        buffer[..16].copy_from_slice(&words(m(5, 6, 0x10, 0x80)));
        let o = std::mem::offset_of!(D3D12_BUFFER_BARRIER, pResource);
        buffer[o..o + 8].copy_from_slice(&77u64.to_ne_bytes());
        let mut texture = vec![0u8; size_of::<D3D12_TEXTURE_BARRIER>()];
        texture[..16].copy_from_slice(&words(m(7, 8, 9, 10)));
        let o = std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource);
        texture[o..o + 8].copy_from_slice(&88u64.to_ne_bytes());
        let groups = [
            group(0, 1, global.as_ptr()),
            group(2, 1, buffer.as_ptr()),
            group(1, 1, texture.as_ptr()),
        ];
        let items = parse(3, groups.as_ptr().cast()).unwrap();
        assert_eq!(
            items,
            vec![
                Item::Global(m(1, 2, 3, 4)),
                Item::Buffer(77, m(5, 6, 0x10, 0x80)),
                Item::Texture(88, m(7, 8, 9, 10)),
            ]
        );
    }

    #[test]
    fn unreadable_and_unknown_groups_do_not_parse() {
        let g = group(9, 1, 8usize as *const u8);
        assert_eq!(parse(1, g.as_ptr()), None);
        let g = group(2, 1, std::ptr::null());
        assert_eq!(parse(1, g.as_ptr()), None);
        assert_eq!(parse(1, std::ptr::null()), None);
        assert_eq!(parse(0, std::ptr::null()), Some(vec![]));
    }

    #[test]
    fn globals_and_textures_merge_into_one_global_barrier() {
        let items = [
            Item::Global(m(0x1000, 0x2000, 0x10, 0x80)),
            Item::Texture(5, m(0x4, 0x8, 0x8, 0x80)),
        ];
        let p = plan::<u8>(&items, |_| None).unwrap();
        assert_eq!(p.global, Some(m(0x1004, 0x2008, 0x18, 0x80)));
        assert!(p.buffers.is_empty());
    }

    #[test]
    fn buffer_barriers_follow_their_host_buffers_and_merge_per_buffer() {
        let items = [
            Item::Buffer(1, m(0x10, 0x20, 0x10, 0x80)),
            Item::Buffer(1, m(0x40, 0x20, 0x400, 0x80)),
            Item::Buffer(2, m(0x10, 0x20, 0x10, 0x80)),
        ];
        let p = plan(&items, |name| Some(vec![(name as usize, name as u8)])).unwrap();
        assert_eq!(p.global, None);
        assert_eq!(
            p.buffers,
            vec![(1, m(0x50, 0x20, 0x410, 0x80)), (2, m(0x10, 0x20, 0x10, 0x80))]
        );
    }

    #[test]
    fn what_cannot_be_resolved_or_fit_a_buffer_falls_back() {
        let items = [Item::Buffer(1, m(0x10, 0x20, 0x10, 0x80))];
        assert!(plan::<u8>(&items, |_| None).is_none());
        // Render target access on a buffer.
        let items = [Item::Buffer(1, m(0x10, 0x20, 0x8, 0x80))];
        assert!(plan(&items, |n| Some(vec![(n as usize, 0u8)])).is_none());
    }

    #[test]
    fn indirect_readers_are_widened_to_the_layers_clamp() {
        let items = [Item::Global(m(SYNC_ALL, SYNC_EXECUTE_INDIRECT, 0x10, ACCESS_INDIRECT_ARGUMENT))];
        let p = plan::<u8>(&items, |_| None).unwrap();
        assert_eq!(
            p.global,
            Some(m(SYNC_ALL, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING, 0x10, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE))
        );
    }

    #[test]
    fn no_access_is_dropped_when_merged_with_access() {
        let a = m(0, 0, ACCESS_NO_ACCESS, ACCESS_NO_ACCESS);
        let b = m(0x10, 0x20, 0x10, 0x80);
        assert_eq!(a.union(b), b);
        assert_eq!(a.union(a), a);
        // Access with no sync stage waits on everything.
        assert_eq!(m(0, 0, 0, 0).union(m(0, 0, 0x10, 0x80)), m(SYNC_ALL, SYNC_ALL, 0x10, 0x80));
    }
}
