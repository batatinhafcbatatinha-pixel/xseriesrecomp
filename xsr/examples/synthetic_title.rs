//! A stand-in Series title for tests: an executable that imports from the console Direct3D
//! library (d3d12_xs.dll), as real titles do, so the front end can inspect, stage and start
//! it without any game. It only checks that the import was bound and exits.

#[link(name = "d3d12_xs", kind = "raw-dylib")]
extern "system" {
    fn GetFrameBufferPreserveMemorySizeBytes() -> u64;
}

fn main() {
    let f = GetFrameBufferPreserveMemorySizeBytes as *const () as usize;
    println!("synthetic title: started, d3d12_xs bound at {:#x}", std::hint::black_box(f));
}
