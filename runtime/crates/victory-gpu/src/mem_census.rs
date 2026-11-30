//! Optional release-build census. Logical resource bytes overlap driver
//! mappings and must not be summed into process private commit.
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering, Ordering::Relaxed};
use std::sync::{Mutex, Once};
use windows::core::{GUID, IUnknown, Interface};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Heap, ID3D12Object, ID3D12Resource, D3D12_CPU_PAGE_PROPERTY,
    D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
    D3D12_HEAP_DESC, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL,
    D3D12_MEMORY_POOL_L0, D3D12_MEMORY_POOL_L1, D3D12_MEMORY_POOL_UNKNOWN,
};
use windows_sys::Win32::System::Memory::*;

#[cfg(feature = "diagnostics")]
pub(crate) use victory_core::memory_census::HeapSnapshot;

pub(crate) static STAGING_FREED: AtomicU64 = AtomicU64::new(0);
pub(crate) static DECOMMITTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SNAPSHOT_FREED: AtomicU64 = AtomicU64::new(0);


/// Owner classes of CPU-visible D3D12 memory, taken from the names the
/// resources are given by their makers (`host::name`). Mapped card memory is
/// listed with them but is not a private-commit owner.
#[derive(Clone, Copy)]
pub(crate) enum Owner {
    CardCopies = 0,
    UploadRings = 1,
    ListUpload = 2,
    ListScratch = 3,
    Staging = 4,
    IndirectBudgets = 5,
    Readback = 6,
    MappedCard = 7,
    Other = 8,
}

pub(crate) const OWNER_NAMES: [&str; 9] = [
    "card_copy_cpu_sides",
    "upload_rings",
    "list_upload",
    "list_scratch",
    "staging",
    "indirect_budgets",
    "readback",
    "mapped_card",
    "other",
];

static WC_BYTES: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static WC_BLOCKS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct HeapKey {
    heap_type: i32,
    cpu: i32,
    pool: i32,
}

impl HeapKey {
    fn from_props(p: &D3D12_HEAP_PROPERTIES) -> Self {
        Self { heap_type: p.Type.0, cpu: p.CPUPageProperty.0, pool: p.MemoryPoolPreference.0 }
    }
    fn label(&self) -> String {
        match D3D12_HEAP_TYPE(self.heap_type) {
            D3D12_HEAP_TYPE_DEFAULT => "default".into(),
            D3D12_HEAP_TYPE_UPLOAD => "upload".into(),
            D3D12_HEAP_TYPE_READBACK => "readback".into(),
            D3D12_HEAP_TYPE_GPU_UPLOAD => "gpu_upload".into(),
            D3D12_HEAP_TYPE_CUSTOM => {
                let cpu = match D3D12_CPU_PAGE_PROPERTY(self.cpu) {
                    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK => "write_back",
                    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE => "write_combine",
                    D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE => "not_available",
                    D3D12_CPU_PAGE_PROPERTY_UNKNOWN => "unknown",
                    _ => "cpu_other",
                };
                let pool = match D3D12_MEMORY_POOL(self.pool) {
                    D3D12_MEMORY_POOL_L0 => "L0",
                    D3D12_MEMORY_POOL_L1 => "L1",
                    D3D12_MEMORY_POOL_UNKNOWN => "unknown",
                    _ => "pool_other",
                };
                format!("custom(cpu={cpu},pool={pool})")
            }
            _ => format!("heap_type({})", self.heap_type),
        }
    }
    fn is_cpu_visible(&self) -> bool {
        match D3D12_HEAP_TYPE(self.heap_type) {
            D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK | D3D12_HEAP_TYPE_GPU_UPLOAD => true,
            D3D12_HEAP_TYPE_CUSTOM => !matches!(
                D3D12_CPU_PAGE_PROPERTY(self.cpu),
                D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE | D3D12_CPU_PAGE_PROPERTY_UNKNOWN
            ),
            _ => false,
        }
    }
    fn is_dedicated_like(&self) -> bool {
        match D3D12_HEAP_TYPE(self.heap_type) {
            D3D12_HEAP_TYPE_DEFAULT => true,
            D3D12_HEAP_TYPE_CUSTOM => matches!(
                D3D12_MEMORY_POOL(self.pool),
                D3D12_MEMORY_POOL_L1
            ) && matches!(
                D3D12_CPU_PAGE_PROPERTY(self.cpu),
                D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE | D3D12_CPU_PAGE_PROPERTY_UNKNOWN
            ),
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ResourceKind {
    Committed,
    Placed,
    Reserved,
    Heap,
}

impl ResourceKind {
    fn name(self) -> &'static str {
        match self {
            ResourceKind::Committed => "committed",
            ResourceKind::Placed => "placed",
            ResourceKind::Reserved => "reserved",
            ResourceKind::Heap => "heap",
        }
    }
}

#[derive(Clone, Copy)]
struct ResourceRecord {
    heap: HeapKey,
    owner: u8,
    bytes: u64,
    kind: ResourceKind,
    mapped: bool,
}

static RESOURCES: Mutex<std::collections::BTreeMap<usize, ResourceRecord>> = Mutex::new(std::collections::BTreeMap::new());
static MAP_SITES: Mutex<std::collections::BTreeMap<&'static str, (u64, u64)>> = Mutex::new(std::collections::BTreeMap::new());
static MAPPED_OBJECTS: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());

fn heap_kind_totals() -> (std::collections::BTreeMap<String, (u64, u64, u64, u64)>, std::collections::BTreeMap<String, (u64, u64)>, u64, u64, u64) {
    let resources = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let mapped = MAPPED_OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    // heap_label -> (bytes, blocks, mapped_bytes, mapped_blocks)
    let mut by_heap: std::collections::BTreeMap<String, (u64, u64, u64, u64)> = std::collections::BTreeMap::new();
    // owner -> (bytes, blocks)
    let mut by_owner: std::collections::BTreeMap<String, (u64, u64)> = std::collections::BTreeMap::new();
    let mut cpu_visible_created: u64 = 0;
    let mut dedicated_created: u64 = 0;
    let mut cpu_visible_mapped: u64 = 0;
    for (addr, r) in resources.iter() {
        let is_mapped = r.mapped || mapped.contains(addr);
        let label = r.heap.label();
        let e = by_heap.entry(label).or_default();
        e.0 += r.bytes;
        e.1 += 1;
        if is_mapped { e.2 += r.bytes; e.3 += 1; }
        let owner = OWNER_NAMES.get(r.owner as usize).copied().unwrap_or("other");
        let o = by_owner.entry(owner.into()).or_default();
        o.0 += r.bytes;
        o.1 += 1;
        if r.heap.is_cpu_visible() {
            cpu_visible_created += r.bytes;
            if is_mapped { cpu_visible_mapped += r.bytes; }
        }
        if r.heap.is_dedicated_like() {
            dedicated_created += r.bytes;
        }
    }
    (by_heap, by_owner, cpu_visible_created, dedicated_created, cpu_visible_mapped)
}

pub(crate) fn record_resource(object: &impl Interface, props: &D3D12_HEAP_PROPERTIES, bytes: u64, owner: Owner, kind: ResourceKind) {
    if !enabled() || bytes == 0 { return; }
    let key = HeapKey::from_props(props);
    let addr = object.as_raw() as usize;
    let mut resources = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
    resources.insert(addr, ResourceRecord { heap: key, owner: owner as u8, bytes, kind, mapped: false });
}

pub(crate) fn record_heap(heap: &ID3D12Heap, desc: &D3D12_HEAP_DESC, owner: Owner) {
    if !enabled() || desc.SizeInBytes == 0 { return; }
    record_resource(heap, &desc.Properties, desc.SizeInBytes, owner, ResourceKind::Heap);
}

pub(crate) fn record_map(object: &impl Interface, bytes: u64, site: &'static str) {
    if !enabled() { return; }
    let addr = object.as_raw() as usize;
    {
        let mut resources = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = resources.get_mut(&addr) {
            r.mapped = true;
        }
        MAPPED_OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).insert(addr);
    }
    let mut sites = MAP_SITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = sites.entry(site).or_insert((0, 0));
    e.0 += 1;
    e.1 += bytes;
}

/// The owner class a maker's name says a buffer belongs to. Names are only
/// needed to split what was counted at creation; a name that says nothing
/// leaves the buffer in `Other`.
pub(crate) fn owner_from_label(label: &str) -> Owner {
    let lower = label.to_ascii_lowercase();
    if lower.contains("mapped on the card") || lower.contains("mapped card") {
        Owner::MappedCard
    } else if lower.contains("title ") || lower.contains("alias copy") || lower.contains("card cop") || lower.contains("shared buffer") {
        Owner::CardCopies
    } else if lower.contains("sends up") || lower.contains("bytes between copies") || lower.contains("upload ring") {
        Owner::UploadRings
    } else if lower.contains("list upload") {
        Owner::ListUpload
    } else if lower.contains("list scratch") || lower.contains("scratch {") {
        Owner::ListScratch
    } else if lower.contains("staging") {
        Owner::Staging
    } else if lower.contains("budget") || lower.contains("indirect arguments") {
        Owner::IndirectBudgets
    } else if lower.contains("read back") || lower.contains("read-back") || lower.contains("readback") {
        Owner::Readback
    } else {
        Owner::Other
    }
}

/// The COM notice attached to a resource: the device owns one reference and
/// releases it when it destroys the resource, which is the only safe moment
/// to subtract the bytes it once committed.
#[repr(C)]
struct Notice {
    /// A COM object's first word is a thin pointer to its vtable, as in the
    /// interfaces the windows crate lays out; a slice reference would be fat.
    methods: *const [*const (); 3],
    references: AtomicU32,
    owner: AtomicU8,
    wc_tracked: bool,
    bytes: u64,
    object: usize,
}

/// Which resources were counted, by their raw address. The public host
/// interface has no getter for a private-data interface, so the maker's
/// name reclassifies through this map instead; it is only used with the
/// census on and never holds a reference to the resource.
static WC_SEEN: Mutex<std::collections::BTreeMap<usize, (u8, u64, usize)>> = Mutex::new(std::collections::BTreeMap::new());

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut std::ffi::c_void, iid: *const GUID, out: *mut *mut std::ffi::c_void) -> windows::core::HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return windows::core::HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return windows::core::HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    windows::core::HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let notice = this.cast::<Notice>();
        let left = (*notice).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(notice);
            // Lock order: WC_SEEN -> RESOURCES -> MAPPED_OBJECTS.
            let mut seen = WC_SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let owner = gone.owner.load(Relaxed) as usize;
            seen.remove(&gone.object);
            if gone.wc_tracked {
                WC_BYTES[owner].fetch_sub(gone.bytes, Relaxed);
                WC_BLOCKS[owner].fetch_sub(1, Relaxed);
            }
            drop(seen);
            RESOURCES.lock().unwrap_or_else(|e| e.into_inner()).remove(&gone.object);
            MAPPED_OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).remove(&gone.object);
        }
        left
    }
}

fn attach_notice(object: &impl Interface, owner: Owner, bytes: u64, wc_tracked: bool) {
    let Ok(object) = object.cast::<ID3D12Object>() else { return };
    let address = object.as_raw() as usize;
    let notice = Box::into_raw(Box::new(Notice {
        methods: &raw const NOTICE.0,
        references: AtomicU32::new(1),
        owner: AtomicU8::new(owner as u8),
        wc_tracked,
        bytes,
        object: address,
    }));
    // SAFETY: our own COM object with one reference, which this wrapper
    // gives up after the device takes its own.
    let held = unsafe { IUnknown::from_raw(notice.cast()) };
    // SAFETY: a live object and a live interface of ours.
    if unsafe { object.SetPrivateDataInterface(&NOTICE_KEY, &held) }.is_ok() {
        if wc_tracked {
            WC_SEEN.lock().unwrap_or_else(|e| e.into_inner()).insert(address, (owner as u8, bytes, notice as usize));
            WC_BYTES[owner as usize].fetch_add(bytes, Relaxed);
            WC_BLOCKS[owner as usize].fetch_add(1, Relaxed);
        }
    }
}

/// Counts `bytes` of a CPU-visible resource against `owner`, and subtracts
/// them when the device lets the resource go. `Map` does not create memory:
/// every mapping here is of a resource counted at its creation. Off by
/// default with the census, so no COM notice is attached in a normal run.
pub(crate) fn observe(object: &impl Interface, owner: Owner, bytes: u64) {
    observe_resource(object, None, owner, bytes, ResourceKind::Committed);
}

/// Records a host resource/heap creation for the census. `props` describes
/// the heap kind; pass `None` only when unavailable (counted as unknown).
pub(crate) fn observe_resource(
    object: &impl Interface,
    props: Option<&D3D12_HEAP_PROPERTIES>,
    owner: Owner,
    bytes: u64,
    kind: ResourceKind,
) {
    if !enabled() || bytes == 0 { return; }
    let key = props.map(HeapKey::from_props).unwrap_or(HeapKey {
        heap_type: -1,
        cpu: D3D12_CPU_PAGE_PROPERTY_UNKNOWN.0,
        pool: D3D12_MEMORY_POOL_UNKNOWN.0,
    });
    let addr = object.as_raw() as usize;
    // `observe()` has no heap props; its callers are CPU-visible buffers.
    let wc_tracked = props.map_or(true, |p| HeapKey::from_props(p).is_cpu_visible());
    {
        let mut resources = RESOURCES.lock().unwrap_or_else(|e| e.into_inner());
        resources.insert(addr, ResourceRecord { heap: key, owner: owner as u8, bytes, kind, mapped: false });
    }
    attach_notice(object, owner, bytes, wc_tracked);
}



/// Moves an observed resource to the class its maker's name says. SAFETY:
/// `object` is live; the private interface, if any, is one of ours.
pub(crate) fn classify(object: &impl Interface, label: &str) {
    if !enabled() {
        return;
    }
    let address = object.as_raw() as usize;
    let to = owner_from_label(label) as usize;
    let mut seen = WC_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((from, bytes, notice)) = seen.get_mut(&address).copied() {
        let from = from as usize;
        if from != to {
            WC_BYTES[from].fetch_sub(bytes, Relaxed);
            WC_BLOCKS[from].fetch_sub(1, Relaxed);
            // SAFETY: `notice` is the box attached to this live object;
            // its last COM release removes the registry entry under this lock.
            unsafe { (*(notice as *mut Notice)).owner.store(to as u8, Relaxed) };
            seen.get_mut(&address).unwrap().0 = to as u8;
            WC_BYTES[to].fetch_add(bytes, Relaxed);
            WC_BLOCKS[to].fetch_add(1, Relaxed);
        }
    }
    drop(seen);
    if let Some(r) = RESOURCES.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&address) {
        r.owner = to as u8;
    }
}

const NOTICE_KEY: GUID = GUID::from_u128(0x7a3f5c19_2d84_4e6b_a0d2_9f1c8b4e730a);

/// `VICTORY_MEM_CENSUS=1` reports memory every five seconds in release
/// builds. OFF by default. It only reads state and starts no work on the
/// card, so no picture can change by it; the walk can contend with
/// allocation and make a frame longer. The sampled owners overlap and are
/// not an atomic snapshot, so the numbers are for finding where memory went,
/// not for proving a byte count.
pub(crate) fn enabled() -> bool {
    victory_core::memory_census::enabled()
}

pub(crate) fn start() {
    if !enabled() {
        return;
    }
    static START: Once = Once::new();
    START.call_once(|| {
        if let Err(error) = std::thread::Builder::new()
            .name("victory-mem-census".into())
            .spawn(|| {
                let mut last_frame = crate::frame::current();
                let mut last_released = [0; 3];
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(5));
                    let frame = crate::frame::current();
                    let released = [
                        DECOMMITTED.load(Relaxed),
                        SNAPSHOT_FREED.load(Relaxed),
                        STAGING_FREED.load(Relaxed),
                    ];
                    let frames = frame.saturating_sub(last_frame);
                    report(
                        frames,
                        std::array::from_fn(|i| released[i].saturating_sub(last_released[i])),
                    );
                    last_frame = frame;
                    last_released = released;
                }
            })
        {
            tracing::warn!(%error, "memory census thread could not start");
        }
    });
}

#[derive(Default)]
struct Regions {
    private: u64,
    mapped: u64,
    image: u64,
    reserved: u64,
    title_private: u64,
    title_mapped: u64,
    protections: std::collections::BTreeMap<(u32, u32), u64>,
}
impl Regions {
    fn add(&mut self, base: usize, bytes: u64, state: u32, kind: u32, protection: u32) {
        if state == MEM_RESERVE {
            self.reserved += bytes;
        }
        if state != MEM_COMMIT {
            return;
        }
        *self.protections.entry((kind, protection)).or_default() += bytes;
        match kind {
            MEM_PRIVATE => {
                self.private += bytes;
                if base < 1 << 40 {
                    self.title_private += bytes;
                }
            }
            MEM_MAPPED => {
                self.mapped += bytes;
                if base < 1 << 40 {
                    self.title_mapped += bytes;
                }
            }
            MEM_IMAGE => self.image += bytes,
            _ => (),
        }
    }
}

fn report(frames: u64, released: [u64; 3]) {
    let mut regions = Regions::default();
    let mut at = 0usize;
    loop {
        // SAFETY: a sized output structure and a query of our own process.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        regions.add(
            m.AllocationBase as usize,
            m.RegionSize as u64,
            m.State,
            m.Type,
            m.Protect,
        );
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut process = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: sized output, current process.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, process.cb) } != 0;
    let plain = crate::shadow::PLAIN_BYTES[0].load(Relaxed);
    let copies = crate::shadow::memory();
    let staging = crate::texture::memory();
    let pools = crate::pool::memory();
    let shaders = crate::pipeline::kept();
    let views = crate::descriptor::views_kept();
    let mirrors = crate::descriptor::mirror_memory();
    let alive = crate::host::ALIVE.each_ref().map(|v| v.load(Relaxed));
    // Plain uses private VirtualAlloc storage. Subtract it and the inferred
    // title-address category for an estimate only: no allocation registry
    // proves ownership or placement. Driver/logical sizes below can overlap
    // and stay in this remainder. Sampling is not an atomic process snapshot.
    let remainder = regions
        .private
        .saturating_sub(regions.title_private)
        .saturating_sub(plain);
    tracing::info!(
        "memory census MiB: process_query_ok={ok} private={} working={} walk_private={} mapped={} image={} reserved={} title_address_private={} title_address_mapped={} plain_cpu={} estimated_unassigned_walk_private={} (title ownership inferred below 1 TiB; mappings may alias; driver and Rust allocations remain unassigned)",
        process.PagefileUsage >> 20,
        process.WorkingSetSize >> 20,
        regions.private >> 20,
        regions.mapped >> 20,
        regions.image >> 20,
        regions.reserved >> 20,
        regions.title_private >> 20,
        regions.title_mapped >> 20,
        plain >> 20,
        remainder >> 20
    );
    tracing::info!(
        "memory census logical MiB (overlapping, not additive to private): shadow_extent={} loose_extent={} snapshot_pool_bytes={} texture_staging={} texture_pool={} staging_pool={} shader_containers={} translation_code={} pipeline_file={} descriptor_views_estimate={} lists={} scratch={} spare_scratch={} other_list_upload={} allocator_bytes=unknown descriptor_mirror_arrays={} descriptor_record_copies={} busy_record_copies_omitted={}",
        copies[1] >> 20,
        copies[3] >> 20,
        copies[5] >> 20,
        staging[1] >> 20,
        pools[0],
        pools[1],
        shaders[1] >> 20,
        shaders[3] >> 20,
        shaders[4] >> 20,
        views[2] >> 20,
        alive[0],
        alive[2] >> 20,
        alive[4] >> 20,
        alive[7] >> 20,
        mirrors[0] >> 20,
        mirrors[1] >> 20,
        mirrors[2]
    );
    tracing::info!(protections = ?regions.protections, "memory census committed bytes by (region type, protection), Windows numeric flags");
    let wc_walk: u64 = regions
        .protections
        .iter()
        .filter(|((kind, protect), _)| *kind == MEM_PRIVATE && protect & PAGE_WRITECOMBINE != 0)
        .map(|(_, bytes)| bytes)
        .sum();
    let named: [u64; 9] = std::array::from_fn(|i| WC_BYTES[i].load(Relaxed));
    let named_total: u64 = named.iter().sum();
    tracing::info!(
        "memory census write-combined MiB: walk_private_wc={} named={} missing={} ({}) blocks={} (names travel with the resources; unnamed buffers, driver mappings and aliases stay missing)",
        wc_walk >> 20,
        named_total >> 20,
        wc_walk.saturating_sub(named_total) >> 20,
        OWNER_NAMES.iter().zip(named).map(|(n, b)| format!("{n}={}", b >> 20)).collect::<Vec<_>>().join(" "),
        WC_BLOCKS.iter().map(|b| b.load(Relaxed)).sum::<u64>()
    );
    let (by_heap, by_owner, cpu_visible_created, dedicated_created, cpu_visible_mapped) = heap_kind_totals();
    let by_heap_text = by_heap
        .iter()
        .map(|(k, (bytes, blocks, mapped_bytes, mapped_blocks))| {
            format!("{k}: bytes={}MiB blocks={blocks} mapped={}MiB mapped_blocks={mapped_blocks}", bytes >> 20, mapped_bytes >> 20)
        })
        .collect::<Vec<_>>()
        .join("; ");
    let by_owner_text = by_owner
        .iter()
        .map(|(k, (bytes, blocks))| format!("{k}={}MiB/{blocks}", bytes >> 20))
        .collect::<Vec<_>>()
        .join(" ");
    tracing::info!(
        "memory census host resources by heap kind: {by_heap_text} (bytes/blocks include committed/placed/reserved/heaps counted at creation; mapped means Map observed)"
    );
    tracing::info!(
        "memory census host resources by owner class: {by_owner_text} (overlaps with heap-kind totals; owner from maker name/classification)"
    );
    let map_sites = MAP_SITES.lock().unwrap_or_else(|e| e.into_inner());
    let mut map_sites: Vec<_> = map_sites.iter().map(|(site, (count, bytes))| (*site, *count, *bytes)).collect();
    map_sites.sort_by_key(|(_, _, bytes)| std::cmp::Reverse(*bytes));
    let map_sites_text = if map_sites.is_empty() {
        "none (census enabled but no Map recorded)".to_string()
    } else {
        map_sites.iter().map(|(site, count, bytes)| format!("{site}: count={count} bytes={}MiB", bytes >> 20)).collect::<Vec<_>>().join("; ")
    };
    tracing::info!("memory census Map call sites: {map_sites_text}");
    let dxgi = crate::host::host().and_then(|h| h.video_memory_groups());
    if let Some([local, non_local]) = dxgi {
        tracing::info!(
            "memory census reconcile: cpu_visible_created={}MiB cpu_visible_mapped={}MiB walk_private_wc={}MiB named_wc={}MiB missing_wc={}MiB; dedicated_created={}MiB dxgi_local_budget={}MiB dxgi_local_current={}MiB dxgi_local_available_reservation={}MiB dxgi_local_current_reservation={}MiB; dxgi_non_local_budget={}MiB dxgi_non_local_current={}MiB dxgi_non_local_available_reservation={}MiB dxgi_non_local_current_reservation={}MiB (created bytes are D3D12 resource/heap sizes counted at creation; DXGI current usage is driver-reported process usage)",
            cpu_visible_created >> 20,
            cpu_visible_mapped >> 20,
            wc_walk >> 20,
            named_total >> 20,
            wc_walk.saturating_sub(named_total) >> 20,
            dedicated_created >> 20,
            local[0] >> 20,
            local[1] >> 20,
            local[2] >> 20,
            local[3] >> 20,
            non_local[0] >> 20,
            non_local[1] >> 20,
            non_local[2] >> 20,
            non_local[3] >> 20,
        );
    } else {
        tracing::info!(
            "memory census reconcile: cpu_visible_created={}MiB cpu_visible_mapped={}MiB walk_private_wc={}MiB named_wc={}MiB missing_wc={}MiB; dedicated_created={}MiB dxgi=unavailable",
            cpu_visible_created >> 20,
            cpu_visible_mapped >> 20,
            wc_walk >> 20,
            named_total >> 20,
            wc_walk.saturating_sub(named_total) >> 20,
            dedicated_created >> 20,
        );
    }
    let heap = {
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::heap_snapshot()
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            victory_core::memory_census::heap_snapshot()
        }
    };
    tracing::info!(
        "memory census Rust heap MiB (VICTORY_MEM_CENSUS=1 only): under_4k={} to_64k={} to_1m={} to_16m={} larger={} blocks={} largest_liveBlocks={}",
        heap.bytes[0] >> 20,
        heap.bytes[1] >> 20,
        heap.bytes[2] >> 20,
        heap.bytes[3] >> 20,
        heap.bytes[4] >> 20,
        heap.blocks.iter().sum::<u64>(),
        heap.largest.iter().map(|b| format!("{:.1}", *b as f64 / (1 << 20) as f64)).collect::<Vec<_>>().join(", ")
    );
    let commits = victory_core::memory_census::commit_snapshot();
    tracing::info!(
        "memory census virtual commits MiB by our call site (not the title's API): {} (gaps: driver commits, and views that are not private commit)",
        victory_core::memory_census::COMMIT_CLASSES
            .iter()
            .zip(commits)
            .map(|(name, bytes)| format!("{name}={}", bytes >> 20))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let per_frame = frames.max(1) as f64;
    tracing::info!(
        frames,
        decommitted_bytes = released[0],
        snapshot_freed_bytes = released[1],
        staging_freed_bytes = released[2],
        decommitted_bytes_per_frame = released[0] as f64 / per_frame,
        snapshot_freed_bytes_per_frame = released[1] as f64 / per_frame,
        staging_freed_bytes_per_frame = released[2] as f64 / per_frame,
        "memory reductions since census (VICTORY_CPU_DECOMMIT, VICTORY_SNAPSHOT_CAP, VICTORY_STAGING_TRIM)"
    );
    if let Some(host) = crate::host::host() {
        host.log_video_memory("memory census");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn labels_name_the_owner_class() {
        assert!(matches!(owner_from_label("title memory 0x1000+0x2000 by address"), Owner::CardCopies));
        assert!(matches!(owner_from_label("list upload 0x40000"), Owner::ListUpload));
        assert!(matches!(owner_from_label("list scratch"), Owner::ListScratch));
        assert!(matches!(owner_from_label("staging of textures (a block)"), Owner::Staging));
        assert!(matches!(owner_from_label("indirect budgets"), Owner::IndirectBudgets));
        assert!(matches!(owner_from_label("bytes a submission sends up"), Owner::UploadRings));
        assert!(matches!(owner_from_label("a read-back buffer"), Owner::Readback));
        assert!(matches!(owner_from_label("a title buffer mapped on the card"), Owner::MappedCard));
        assert!(matches!(owner_from_label("an unnamed buffer"), Owner::Other));
    }

    #[test]
    fn memory_census_separates_state_type_and_protection() {
        let mut r = Regions::default();
        r.add(0x10000, 4096, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE);
        r.add(1 << 40, 8192, MEM_COMMIT, MEM_PRIVATE, PAGE_READONLY);
        r.add(0x20000, 16384, MEM_COMMIT, MEM_MAPPED, PAGE_READWRITE);
        r.add(1 << 40, 32768, MEM_COMMIT, MEM_IMAGE, PAGE_EXECUTE_READ);
        r.add(0x30000, 65536, MEM_RESERVE, MEM_PRIVATE, 0);
        r.add(0, 100, MEM_FREE, 0, 0);
        assert_eq!(
            (r.private, r.mapped, r.image, r.reserved),
            (12288, 16384, 32768, 65536)
        );
        assert_eq!((r.title_private, r.title_mapped), (4096, 16384));
        assert_eq!(r.protections[&(MEM_PRIVATE, PAGE_READWRITE)], 4096);
        assert_eq!(r.protections.len(), 4);
    }

    #[test]
    fn heap_kind_labels_and_visibility() {
        let default = HeapKey::from_props(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() });
        assert_eq!(default.label(), "default");
        assert!(!default.is_cpu_visible());
        assert!(default.is_dedicated_like());

        let upload = HeapKey::from_props(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() });
        assert_eq!(upload.label(), "upload");
        assert!(upload.is_cpu_visible());
        assert!(!upload.is_dedicated_like());

        let readback = HeapKey::from_props(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() });
        assert_eq!(readback.label(), "readback");
        assert!(readback.is_cpu_visible());

        let gpu_upload = HeapKey::from_props(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() });
        assert_eq!(gpu_upload.label(), "gpu_upload");
        assert!(gpu_upload.is_cpu_visible());

        let custom = HeapKey::from_props(&D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        });
        assert_eq!(custom.label(), "custom(cpu=write_back,pool=L0)");
        assert!(custom.is_cpu_visible());
        assert!(!custom.is_dedicated_like());
    }

    #[test]
    fn resource_kind_names_are_stable() {
        assert_eq!(ResourceKind::Committed.name(), "committed");
        assert_eq!(ResourceKind::Placed.name(), "placed");
        assert_eq!(ResourceKind::Reserved.name(), "reserved");
        assert_eq!(ResourceKind::Heap.name(), "heap");
    }
}

/// Reports deltas independently of the expensive census switch.
pub(crate) fn log_reductions(frames: f64) {
    static PREVIOUS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let now = [
        DECOMMITTED.load(Relaxed),
        SNAPSHOT_FREED.load(Relaxed),
        STAGING_FREED.load(Relaxed),
    ];
    let delta: [u64; 3] =
        std::array::from_fn(|i| now[i].saturating_sub(PREVIOUS[i].swap(now[i], Relaxed)));
    if delta.iter().any(|&v| v != 0) {
        tracing::info!(
            "memory released per frame: CPU decommit {:.1} KiB, snapshot cap {:.1} KiB, staging trim {:.1} KiB (cumulative MiB: {}, {}, {})",
            delta[0] as f64 / frames.max(1.0) / 1024.0,
            delta[1] as f64 / frames.max(1.0) / 1024.0,
            delta[2] as f64 / frames.max(1.0) / 1024.0,
            now[0] >> 20,
            now[1] >> 20,
            now[2] >> 20
        );
    }
}
