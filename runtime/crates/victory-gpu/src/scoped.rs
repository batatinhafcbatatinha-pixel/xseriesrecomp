//! Resource ordering shared by list barriers and our compute passes.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// `VICTORY_BARRIER_SCOPED=1` waits for the named host resources instead of
/// every shader write (off otherwise, read once). Assumes the public D3D12
/// enhanced-barrier layout and that resolved host copies cover the named
/// memory. Unknown groups/resources retain the global wait. Missing aliases
/// or a different ABI can leave consumers seeing stale data or flickering.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BARRIER_SCOPED").is_some_and(|v| v == "1"))
}

/// Orders these live resources, without taking ownership of their COM refs.
pub(crate) fn wait(list: &ID3D12GraphicsCommandList, resources: &[&ID3D12Resource]) {
    let mut seen = Vec::new();
    let mut barriers = Vec::new();
    for resource in resources {
        let raw = resource.as_raw();
        if seen.contains(&raw) {
            continue;
        }
        seen.push(raw);
        // Borrowed COM pointer: the barrier's ManuallyDrop fields do not
        // release it, and ResourceBarrier consumes the description now.
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(unsafe {
                        ID3D12Resource::from_raw(raw)
                    })),
                }),
            },
        };
        barriers.push(barrier);
    }
    if !barriers.is_empty() {
        // SAFETY: callers supply an open list and live resources.
        unsafe { list.ResourceBarrier(&barriers) };
    }
}

/// Copies only object identities at recording time, not pointers into the
/// caller's temporary barrier arrays. Public D3D12 layouts; unreadable or
/// unsupported descriptions ask for the existing global wait.
pub(crate) fn names(count: u32, groups: *const u8) -> Option<Vec<u64>> {
    fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
        let mut bytes = [0; N];
        crate::host::read_into(at as *const u8, &mut bytes).then_some(bytes)
    }
    if count > 4096 || (count != 0 && groups.is_null()) {
        return None;
    }
    let mut names = Vec::new();
    for i in 0..count as usize {
        let group = read::<16>((groups as usize).checked_add(i * 16)?)?;
        let kind = u32::from_ne_bytes(group[0..4].try_into().ok()?);
        let n = u32::from_ne_bytes(group[4..8].try_into().ok()?);
        let at = u64::from_ne_bytes(group[8..16].try_into().ok()?) as usize;
        if n == 0 {
            continue;
        }
        let (stride, offset) = match kind {
            1 => (
                size_of::<D3D12_TEXTURE_BARRIER>(),
                std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource),
            ), // texture: sync/access, layouts, resource
            2 => (
                size_of::<D3D12_BUFFER_BARRIER>(),
                std::mem::offset_of!(D3D12_BUFFER_BARRIER, pResource),
            ), // buffer: sync/access, resource, range
            _ => return None, // global and unknown barriers
        };
        if n > 65536 || at == 0 {
            return None;
        }
        for j in 0..n as usize {
            let name = u64::from_ne_bytes(read::<8>(at.checked_add(j * stride + offset)?)?);
            if name == 0 {
                return None;
            }
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    Some(names)
}

/// Resolve all identities before narrowing the wait. A partial resolution
/// must never turn an unknown dependency into an omitted barrier.
pub(crate) fn resolve(names: &[u64]) -> Option<Vec<ID3D12Resource>> {
    let mut resources = Vec::new();
    for &name in names {
        let this = name as crate::object::This;
        if !crate::resource::is_resource(this) {
            return None;
        }
        if let Some((at, len)) = crate::resource::buffer_bytes(this) {
            resources.push(crate::shadow::peek(at as u64, len)?.buffer.clone());
        } else {
            let resource = crate::resource::twin_resource(this)
                .or_else(|| crate::resource::host_resource(this))?;
            resources.push(resource.clone());
            if let Some(plane) = crate::resource::twin_plane_resource(this) {
                resources.push(plane.clone());
            }
        }
    }
    // Legacy named UAV barriers require unordered-access-capable resources.
    // Other texture accesses retain the old global ordering.
    if resources.iter().any(|resource| {
        // SAFETY: these are live resources retained above.
        (unsafe { resource.GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS })
            == D3D12_RESOURCE_FLAG_NONE
    }) {
        return None;
    }
    Some(resources)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(kind: u32, n: u32, at: *const u8) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[..4].copy_from_slice(&kind.to_ne_bytes());
        bytes[4..8].copy_from_slice(&n.to_ne_bytes());
        bytes[8..].copy_from_slice(&(at as u64).to_ne_bytes());
        bytes
    }

    #[test]
    fn group_names_snapshot_resources_and_deduplicate() {
        let mut buffers = vec![0u8; 2 * size_of::<D3D12_BUFFER_BARRIER>()];
        let offset = std::mem::offset_of!(D3D12_BUFFER_BARRIER, pResource);
        for i in 0..2 {
            let at = i * size_of::<D3D12_BUFFER_BARRIER>() + offset;
            buffers[at..at + 8].copy_from_slice(&123u64.to_ne_bytes());
        }
        let mut texture = vec![0u8; size_of::<D3D12_TEXTURE_BARRIER>()];
        let at = std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource);
        texture[at..at + 8].copy_from_slice(&456u64.to_ne_bytes());
        let groups = [group(2, 2, buffers.as_ptr()), group(1, 1, texture.as_ptr())];
        let snapshot = names(2, groups.as_ptr().cast());
        buffers.fill(0);
        texture.fill(0);
        assert_eq!(snapshot, Some(vec![123, 456]));
    }

    #[test]
    fn unknown_global_null_and_unreadable_groups_fall_back() {
        for kind in [0, 3, u32::MAX] {
            let g = group(kind, 1, std::ptr::null());
            assert_eq!(names(1, g.as_ptr()), None);
        }
        let g = group(2, 1, std::ptr::null());
        assert_eq!(names(1, g.as_ptr()), None);
        assert_eq!(names(1, std::ptr::null()), None);
        assert_eq!(names(1, 1usize as *const u8), None);
        assert_eq!(names(0, std::ptr::null()), Some(vec![]));
        let g = group(2, 0, std::ptr::null());
        assert_eq!(names(1, g.as_ptr()), Some(vec![]));
    }
}
