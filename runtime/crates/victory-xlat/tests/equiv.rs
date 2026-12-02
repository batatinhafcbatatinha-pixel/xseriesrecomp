//! Equivalence, two ways:
//!
//! * the rules against the reference execution of the IR ([`victory_xlat::interp`]): a
//!   function before and after them leaves the same memory, on inputs chosen to break a
//!   wrong proof (no number, both zeros, infinities, shift counts of 32 and more);
//! * the new translator's DXIL against the old translator's, on a D3D12 device with the
//!   same inputs: bit for bit. On the software adapter always (`VICTORY_XLAT_GPU=1`: on the
//!   hardware adapter too; only one agent may use the card at a time).
#![cfg(windows)]

use victory_shader::emit::HostShader;
use victory_shader::emit::host::{Dispatch, Host, Root, View};
use victory_shader::emit::validator::Validator;
use victory_shader::{NativeProgram, RootType};
use victory_xlat::asm::*;
use victory_xlat::{interp, lift_program, rules, translate, translate_old};

const NAN: u32 = 0x7FC0_0000;
const INF: u32 = 0x7F80_0000;
const NEG0: u32 = 0x8000_0000;

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// Inputs that tell an emulation from its plain form.
fn hard() -> Vec<[u32; 4]> {
    let xs = [0, NEG0, f(1.0), f(-1.5), f(3.25), INF, INF | NEG0, NAN, f(1e-30), f(-1e30), 31, 32, 33, 0xFFFF_FFFF, 0x0100_0001, 0x00FF_FFFF];
    let mut cases = Vec::new();
    for (n, &a) in xs.iter().enumerate() {
        for (m, &b) in xs.iter().enumerate() {
            cases.push([a, b, xs[(n + m) % xs.len()], xs[(n * 3 + m) % xs.len()]]);
        }
    }
    cases
}

/// The programs: name, body (result in `v0`), threads.
fn programs() -> Vec<(&'static str, Vec<u32>, u32)> {
    let mut all: Vec<(&'static str, Vec<u32>, u32)> = Vec::new();
    let mut one = |name, body: Vec<u32>| all.push((name, body, 1));
    one("legacy multiply", vec![vop2(0x07, 0, v(1), 2)]);
    one("legacy square", vec![vop2(0x07, 0, v(1), 1)]);
    // u32 -> f32 of both, then the legacy product: both finite and not negative.
    one("legacy multiply of converted integers", vec![vop1(0x06, 5, v(1)), vop1(0x11, 6, v(2)), vop2(0x07, 0, v(5), 6)]);
    one("min", vec![vop2(0x0F, 0, v(1), 2)]);
    one("max", vec![vop2(0x10, 0, v(1), 2)]);
    one("max with a constant", vec![vop2(0x10, 0, 242, 1)]);
    one("min of converted integers", vec![vop1(0x06, 5, v(1)), vop1(0x06, 6, v(2)), vop2(0x0F, 0, v(5), 6)]);
    one("shift left", vec![vop2(0x1A, 0, v(1), 2)]);
    one("shift right", vec![vop2(0x16, 0, v(1), 2)]);
    one("arithmetic shift", vec![vop2(0x18, 0, v(1), 2)]);
    one("shift by a masked count", vec![vop2(0x1B, 5, k(15), 1), vop2(0x1A, 0, v(5), 2)]);
    one("24-bit multiply", vec![vop2(0x0B, 0, v(1), 2)]);
    one("24-bit multiply of bytes", vec![vop2(0x1B, 5, LIT, 1), 0xFFFF, vop2(0x1B, 6, LIT, 2), 0xFF, vop2(0x0B, 0, v(5), 6)]);
    one("add, and, xor", vec![vop2(0x25, 5, v(1), 2), vop2(0x1B, 6, v(3), 5), vop2(0x1D, 0, v(6), 4)]);
    one("float sum and product", vec![vop2(0x03, 5, v(1), 2), vop2(0x08, 0, v(5), 3)]);
    one("fused multiply-add", vop3(0x14B, 0, v(1), v(2), v(3)).to_vec());
    one("multiply-add", vop3(0x141, 0, v(1), v(2), v(3)).to_vec());
    one("bit field", vop3(0x148, 0, v(1), v(2), v(3)).to_vec());
    one("bit field at constants", vop3(0x148, 0, v(1), k(5), k(9)).to_vec());
    one("24-bit multiply-add", vop3(0x143, 0, v(1), v(2), v(3)).to_vec());
    one("low product", vop3(0x169, 0, v(1), v(2), 0).to_vec());
    one("minimum of three", vop3(0x151, 0, v(1), v(2), v(3)).to_vec());
    one("float to unsigned", vec![vop1(0x07, 0, v(1))]);
    one("square root, floor", vec![vop1(0x33, 5, v(1)), vop1(0x24, 0, v(5))]);
    // v0 = v1 < v2 ? v3 : v4 (cndmask picks src1 where the bit is set).
    one("compare and select", vec![vopc(0x01, v(1), 2), vop2(0x01, 0, v(4), 3)]);
    one("unordered compare and select", vec![vopc(0x0E, v(1), 2), vop2(0x01, 0, v(4), 3)]);
    one("integer compare and select", vec![vopc(0xC4, v(1), 2), vop2(0x01, 0, v(4), 3)]);
    one("scalar arithmetic", vec![sop2(0x00, 16, s(0), s(1)), sop2(0x0E, 17, s(16), s(2)), sop2(0x1E, 17, s(17), s(3)), vop1(0x01, 0, s(17))]);
    one("scalar compare and select", vec![sopc(0x0A, s(0), s(1)), sop2(0x0A, 16, s(2), s(3)), vop1(0x01, 0, s(16))]);
    // if (s0 < s1) v0 = v3 * v4 (legacy) else v0 = max(v3, v4)
    one(
        "a uniform branch",
        vec![
            sopc(0x0A, s(0), s(1)),
            sopp(0x05, 2),
            vop2(0x10, 0, v(3), 4),
            sopp(0x02, 1),
            vop2(0x07, 0, v(3), 4),
        ],
    );
    // v0 = v3; if (v1 > v2 in this lane) v0 = v3 + v4, by the mask in EXEC.
    one(
        "a lane branch",
        vec![
            vop1(0x01, 0, v(3)),
            vopc(0x04, v(1), 2),
            sop1(0x3C, 16, s(VCC) as u16),
            sopp(0x08, 1),
            vop2(0x03, 0, v(3), 4),
            sop2(0x10, 126, s(16), s(126)),
        ],
    );
    // A loop: v0 = 0; s16 = s0 & 7 | 1; do { v0 += v1 (float); s16 -= 1 } while (s16 != 0 after) -- runs 1..8 times.
    one(
        "a loop",
        vec![
            vop1(0x01, 0, k(0)),
            sop2(0x0E, 16, s(0), k(7)),
            sop2(0x10, 16, s(16), k(1)),
            vop2(0x03, 0, v(0), 1),
            sop2(0x03, 16, s(16), k(1)),
            sopc(0x07, s(16), k(0)),
            sopp(0x05, -4i16),
        ],
    );
    // Guards without a branch. s16 = EXEC; EXEC &= (v1 > v2); v5 = v3 + v4 and v0 = v5 * v5
    // (legacy) under that guard; EXEC = s16; the store runs in every lane: v0's old value (the
    // thread's number) is observed where the compare failed, v5's never.
    one(
        "a guarded temporary and a guarded result",
        vec![
            sop1(0x03, 16, s(126)),
            vopc(0x14, v(1), 2),
            vop2(0x03, 5, v(3), 4),
            vop2(0x07, 0, v(5), 5),
            sop1(0x03, 126, s(16)),
        ],
    );
    // The same without restoring EXEC: the store is guarded too, nothing outside is observed.
    one("a guarded result stored under the guard", vec![vopc(0x14, v(1), 2), vop2(0x03, 5, v(3), 4), vop2(0x07, 0, v(5), 5)]);
    // Threads: v0 is the thread's number; store only where it is below s0 & 3 ... each lane writes dword 0,
    // so use one thread per case and thread-dependent math instead.
    all.push(("thread number", vec![vop1(0x06, 5, v(0)), vop2(0x08, 0, v(5), 1)], 1));
    all
}

fn devices() -> Vec<(&'static str, Host)> {
    let mut d = Vec::new();
    if let Ok(h) = Host::new(true) {
        d.push(("warp", h));
    }
    if std::env::var_os("VICTORY_XLAT_GPU").is_some_and(|v| v == "1")
        && let Ok(h) = Host::new(false)
    {
        d.push(("hardware", h));
    }
    d
}

fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]]) -> Vec<u32> {
    let (root, pso) = host.compute_pipeline(shader).expect("pipeline");
    cases
        .iter()
        .map(|inputs| {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
            }
            let d = Dispatch { roots: vec![(0, Root::Constants(ud))], views: &[View::RawUav(1)], samplers: &[], groups: [1, 1, 1] };
            host.dispatch(&root, &pso, &d).expect("dispatch")[0][0]
        })
        .collect()
}

fn env(native: &NativeProgram, inputs: [u32; 4]) -> interp::Env {
    let _ = native;
    interp::Env {
        // (root constants at 0..4, the table's offset at 4)
        user_data: vec![inputs[0], inputs[1], inputs[2], inputs[3], 0],
        thread: [0; 3],
        group: [0; 3],
        buffers: [(0u32, vec![0xDEAD_BEEFu32])].into_iter().collect(),
    }
}

#[test]
fn the_rules_keep_what_the_lane_computes() {
    let cases = hard();
    let mut fired = rules::Stats::default();
    for (name, body, threads) in programs() {
        let native = program(&body, threads);
        let lifted = lift_program(&native).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(lifted.covered, lifted.total, "{name}: every instruction has a rule");
        let mut plain = lifted.func;
        rules::dead_code(&mut plain).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut opt = plain.clone();
        let stats = rules::optimise(&mut opt).unwrap_or_else(|e| panic!("{name}: {e}"));
        fired.add(&stats);
        for &inputs in &cases {
            interp::same(&plain, &opt, &env(&native, inputs))
                .unwrap_or_else(|e| panic!("{name} with {inputs:x?}: {e}\nbefore:\n{plain}\nafter:\n{opt}"));
        }
    }
    // Every rule had a program it fires on and one it must leave alone (fired, left).
    for (rule, (hit, left)) in [("legacy", fired.legacy), ("minmax", fired.minmax), ("shift", fired.shift), ("mul24", fired.mul24), ("bfe", fired.bfe), ("guard", fired.guard)] {
        assert!(hit >= 1 && left >= 1, "{rule}: {fired:?}");
    }
}

#[test]
fn both_translations_compute_the_same_on_a_device() {
    let devices = devices();
    if devices.is_empty() {
        eprintln!("no SM 6.6 device; skipped");
        return;
    }
    let cases = hard();
    let mut validated = 0;
    let (mut hinted_sites, mut all_sites) = (0, 0);
    for (name, body, threads) in programs() {
        let native = program(&body, threads);
        let old = translate_old(&native).unwrap_or_else(|e| panic!("{name}: old: {e}"));
        let plain = translate(&native, false).unwrap_or_else(|e| panic!("{name}: new: {e}"));
        let opt = translate(&native, true).unwrap_or_else(|e| panic!("{name}: new, rules: {e}"));
        // The old code generator steered by the new analysis ([`victory_xlat::hints`]).
        let (h, sites, writes) = victory_xlat::hints(&native).unwrap_or_else(|e| panic!("{name}: hints: {e}"));
        hinted_sites += h.legacy.len() + h.minmax.len() + h.quiet.len();
        all_sites += sites[0].1 + sites[1].1 + writes.iter().sum::<usize>();
        let hinted = victory_shader::emit::door::with_hints(h, || translate_old(&native)).unwrap_or_else(|e| panic!("{name}: hinted: {e}"));
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            for shader in [&plain.shader, &opt.shader] {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).unwrap_or_else(|e| panic!("{name}: DXIL validation: {e}"));
                assert_eq!(copy[4..20], shader.dxil[4..20], "{name}: container hash");
            }
            validated += 1;
        }
        for (label, host) in &devices {
            let want = run(host, &old, &cases);
            for (which, shader) in [("plain", &plain.shader), ("rules", &opt.shader), ("old with the proofs as hints", &hinted)] {
                let got = run(host, shader, &cases);
                for (k, (w, g)) in want.iter().zip(&got).enumerate() {
                    assert_eq!(w, g, "{name} ({which}) on {label} with {:x?}: old {w:#x}, new {g:#x}", cases[k]);
                }
            }
        }
        eprintln!("{name}: {} cases equal on {} device(s); ops {} -> {}", cases.len(), devices.len(), opt.ops.0, opt.ops.1);
    }
    eprintln!("{validated} programs passed the DXIL validator in both forms; {hinted_sites} of {all_sites} sites hinted");
    assert!(hinted_sites >= 4 && hinted_sites < all_sites);
}
