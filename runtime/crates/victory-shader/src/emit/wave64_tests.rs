//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    native_with(body, wave64, threads, 0)
}

/// [`native_of`] with `lds` bytes of group-shared memory.
fn native_with(body: &[u32], wave64: bool, threads: u32, lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | lds.div_ceil(512) << 15, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        raw_constants: lowered.raw_constants,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        wave_pairs: false,
        wave_form: String::new(),
        group: Default::default(),
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        raw_constants: lowered.raw_constants,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        wave_pairs: false,
        wave_form: String::new(),
        group: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    dispatched_words(shader, constants, 1).map(|words| words[0])
}

/// The first `dwords` dwords of the UAV after `shader` ran with root constants `constants`;
/// none without a device that takes it.
fn dispatched_words(shader: &HostShader, constants: &[u32], dwords: u32) -> Option<Vec<u32>> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][..dwords as usize].to_vec())
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 64-bit mask the program does not track, read as a number by a select, in a console wave of
/// 64 that runs as two host waves of 32 (the DPP move makes it take the console's lanes, so the
/// halves form): `v_cndmask_b32` reads s[2:3] (root constants), so each lane takes its own bit of
/// it, lanes 32-63 the high dword's. Their host lane numbers are 0-31 in the second host wave, so
/// they must be numbered by their console lane, not by the host lane.
#[test]
fn lanes_past_32_take_the_high_dword_of_a_mask_held_as_a_number() {
    let words = [
        0x7E0E_02FA,
        0xFFFF_B100, // v_mov_b32_dpp v7, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        0xD501_0005,
        0x0009_0280, // v_cndmask_b32 v5, 0, 1, s[2:3]
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1000,
        0x8002_0506, // buffer_store_dword v5, v6, s[8:11], 0 offen
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    for (lo, hi) in [(0x5555_0F0F, 0xA0F0_1234), (u32::MAX, 0), (0, u32::MAX)] {
        let Some(out) = dispatched_words(&shader, &[0, 0, lo, hi], 64) else {
            return;
        };
        for lane in 0..64u32 {
            let bit = if lane < 32 {
                (lo >> lane) & 1
            } else {
                (hi >> (lane - 32)) & 1
            };
            assert_eq!(
                out[lane as usize], bit,
                "lane {lane} of the mask {hi:08x}{lo:08x}"
            );
        }
    }
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The wave size a lowering of `native` at a host of 32-lane waves asks for, and the shader.
fn lowered_with_wave(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
) -> (Option<u32>, HostShader) {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        raw_constants: lowered.raw_constants,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        wave_pairs: false,
        wave_form: String::new(),
        group: Default::default(),
    };
    (lowered.wave_size, shader)
}

/// Two console waves in a group of 128 threads, each run as two host waves of 32. Lane t goes
/// round a per-lane loop (t >> 4) + 1 times: it writes its sum to LDS and adds that of lane
/// t ^ 63 (in the other host wave of its console wave) with no barrier between, as one console
/// wave may; after the loop every lane adds lane 63's sum (`v_readlane_b32`). The loop's back
/// edge is taken as the console takes it, by each console wave as a whole, and the two console
/// waves go round 4 and 8 times: their host waves meet per console wave
/// ([`lower::with_pair_meetings`]). A group barrier in the loop would wait for the threads of
/// the console wave that left it (`CS_DefragHeap_ComputeRelocations`, groups of 128, whose
/// console waves walk a heap each its own way).
#[test]
fn console_waves_of_one_group_meet_on_their_own_in_loops_of_their_own() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other half, same wave)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let back = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("the back edge");
    // per lane, the loop's LDS write and read stand where not every lane runs: still 64 lanes,
    // and the lowering names the loop
    lower::take_needs();
    let (wave, _) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &HashSet::new()));
    assert_eq!(wave, Some(64));
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::with_pair_meetings(|| lower::branches_around(&st, &needs)), Some(vec![back]));
    // the back edge taken per console wave: waves of 32, meeting per console wave
    let wide = HashSet::from([back]);
    let (wave, shader) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &wide));
    assert_eq!(wave, Some(32));
    assert!(lower::take_needs().is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: each wave's lanes in step, writes before reads
    let console = |s0: u32| {
        let mut out = [0u32; 128];
        let mut lds = [0u32; 128];
        for w in 0..2u32 {
            let lanes = 64 * w..64 * w + 64;
            let mut sum: Vec<u32> = lanes.clone().map(|t| s0.wrapping_add(t)).collect();
            for round in 0..8 {
                let on: Vec<u32> = lanes.clone().filter(|t| round < (t >> 4) + 1).collect();
                if on.is_empty() {
                    break;
                }
                for &t in &on {
                    lds[t as usize] = sum[(t - 64 * w) as usize];
                }
                for &t in &on {
                    let k = (t - 64 * w) as usize;
                    sum[k] = sum[k].wrapping_add(lds[(t ^ 63) as usize]);
                }
            }
            let last = sum[63];
            for t in lanes {
                out[t as usize] = sum[(t - 64 * w) as usize].wrapping_add(last);
            }
        }
        out
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    for s0 in [0u32, 1000, 0xFFFF_FF00] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(128)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let want = console(s0);
        assert_eq!(&out[0][..128], &want[..], "s0 = {s0:#x}");
    }
    eprintln!("ran on the hardware device: both console waves' loops, as the console runs them");
}

/// Which LDS accesses need the host waves of their console wave to meet
/// ([`lower::LdsOrder`]): before a barrier a lane writes its dword and reads it back (the
/// order counts); after it the lanes read and add with atomics only (it does not: a read
/// there may see another lane's atomic, so it is not taken as alike in every lane).
#[test]
fn lds_accesses_after_the_last_plain_write_need_no_meeting() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0500_0001, // ds_read_b32 v5, v1
        0xD800_0000,
        0x0000_0001, // ds_add_u32 v1, v0
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st);
    let name = |&(b, i): &(usize, usize)| (p.blocks[b].insts[i].name(), p.blocks[b].insts[i].machine.offset);
    let mut unordered: Vec<_> = order.unordered.iter().map(name).collect();
    unordered.sort_unstable_by_key(|x| x.1);
    let unstable: Vec<_> = order.unstable.iter().map(name).collect();
    assert_eq!(unordered.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32", "ds_add_u32"]);
    assert_eq!(unstable.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32"]);
    assert!(unordered[0].1 > 0x10, "the read after the barrier");
}

/// A console wave32 program with console lanes (`v_mbcnt`) in a 32 x 2 group: thread (x, y)
/// stores 1 at dword 32y + x. Every dword must be written once: the host's relabelled thread
/// ids are a bijection of the group. A 32-lane host need not give a host wave a 32-aligned run
/// of flat ids (2-D groups are filled from 16 x 2 tiles on NVIDIA and RDNA), so the first flat
/// id of a wave rounded down gave two waves the same ids (issue #1243); the waves now take
/// their threads from a group counter. With `VICTORY_THREAD_TICKET=0` (the old rounding) the
/// count of dwords written is printed, not checked: it depends on the card.
#[test]
fn the_console_threads_of_a_two_dimensional_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0285, // v_lshlrev_b32 v4, 5, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [32, 2, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lower_with = |ticket: bool| {
        // This thread's choice only: no process-wide switch to race with other tests.
        lower::TEST_TICKET.set(Some(ticket));
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        lower::TEST_TICKET.set(None);
        shader.expect("lower")
    };
    let shader = lower_with(true);
    let old = lower_with(false);
    assert_ne!(shader.dxil, old.dxil, "the counter is used for a group of two host waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let run = |shader: &HostShader| -> Option<Vec<u32>> {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return None;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        Some(out[0][..64].to_vec())
    };
    let Some(got) = run(&shader) else { return };
    let missing: Vec<usize> = (0..64).filter(|&i| got[i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    if let Some(before) = run(&old) {
        let written = before.iter().filter(|&&d| d == 1).count();
        eprintln!("the old rounding on this device: {written} of 64 dwords written");
    }
    eprintln!("ran on the hardware device: 64 of 64 console threads, each once");
}

// xseriesrecomp: the paired form: one host wave of 32 for one console wave of 64, host lane n
// running console lanes n and n + 32. These cases are adapted from the public fork's runtime
// tests (GPL-3.0-or-later; see THIRD_PARTY_NOTICES.md). No title data is copied.
const VCC: u32 = 106;
const EXEC: u32 = 126;
const LIT: u32 = 255;

const fn v(n: u32) -> u32 {
    256 + n
}

const fn k(n: u32) -> u32 {
    128 + n
}

const fn sop1(op: u32, sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src0
}

const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | src1 << 8 | src0
}

/// A branch by `imm` dwords from the next instruction (or `s_barrier`, `imm` 0).
const fn sopp(op: u32, imm: i16) -> u32 {
    0xBF80_0000 | op << 16 | imm as u16 as u32
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}

const fn vop3(op: u32, dst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | dst, src0 | src1 << 9]
}

const fn ds(op: u32, vdst: u32, addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0xD800_0000 | op << 18 | offset, vdst << 24 | data << 8 | addr]
}

/// A dword per thread at `v0 * 16` of the raw UAV.
const fn store(data: u32, addr: u32, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x8002_0000 | data << 8 | addr]
}

/// `v<regs>` as each thread's dwords of the UAV, the thread's index (v0) times 16 on.
fn stores(regs: [u32; 4]) -> Vec<u32> {
    let mut w = vec![vop2(0x1A, 15, k(4), 0)]; // v_lshlrev_b32 v15, 4, v0
    for (n, r) in regs.into_iter().enumerate() {
        w.extend(store(r, 15, 4 * n as u32));
    }
    w
}

/// `native` lowered in the paired form on a host of 32-lane waves. The switch is chosen for
/// this test thread only; the process-wide default (off) is left alone.
fn paired_of(native: &NativeProgram) -> Result<(HostShader, Option<u32>), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let pairs = super::TEST_PAIRS.replace(Some(true));
    let r = super::paired(&c, native, &p, &io, &res);
    super::TEST_PAIRS.set(pairs);
    lower::TEST_HOST_WAVE.set(wave);
    r
}

/// [`paired_of`] with the assertions every paired case makes: a 32-lane host wave, and DXIL
/// that the host validator takes when one is present.
fn paired(native: &NativeProgram) -> HostShader {
    let (shader, wave) = paired_of(native).expect("the paired form");
    assert_eq!(wave, Some(32));
    if let Ok(mut validator) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        validator.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// `shader` on the hardware device: one group, root constants `s0..s3`, a raw UAV of `dwords`
/// zeroed dwords, which come back; None (and a line) without a device that takes it.
fn run_paired(shader: &HostShader, constants: [u32; 4], dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=3) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let mut out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out.swap_remove(0))
}

/// Panics at the first dword of `got` that is not the console's (`want`), naming the thread
/// and which of its four dwords.
fn same_as_console(got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len());
    if let Some(n) = (0..want.len()).find(|&n| got[n] != want[n]) {
        panic!("thread {}, dword {}: {:#x}, the console's {:#x}", n / 4, n % 4, got[n], want[n]);
    }
}

/// xseriesrecomp: one console wave of 64 threads with 256 bytes of group-shared memory. The
/// even lanes write their dword in one arm of a per-lane branch; the odd lanes theirs in the
/// other arm, then, in that arm and with no barrier, read their mirror lane's (63 - n, an
/// even lane's); the even lanes read theirs after the join. Then lanes 5 and 40 are read, the
/// lanes holding more than 250 are counted and counted below each lane: each takes lanes of
/// both halves. No barrier is added between the two arms' accesses to different dwords.
#[test]
fn paired_lanes_share_lds_and_lanes_across_halves_without_barriers() {
    let mut w = vec![vop2(0x1A, 1, k(2), 0)]; // v_lshlrev_b32 v1, 2, v0
    w.extend(vop3(0x169, 2, v(0), k(7))); // v_mul_lo_u32 v2, v0, 7
    w.extend([
        vop2(0x26, 5, k(63), 0), // v_sub_nc_u32 v5, 63, v0: the mirror lane
        vop2(0x1A, 5, k(2), 5),  // v_lshlrev_b32 v5, 2, v5
        vop2(0x1B, 3, k(1), 0),  // v_and_b32 v3, 1, v0
        vopc(0xC2, k(0), 3),     // v_cmp_eq_u32 vcc, 0, v3: the even lanes
        sop1(0x24, 12, VCC),     // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, 4),           // s_cbranch_execz past the even lanes' arm
        vop2(0x25, 4, LIT, 2),   // v_add_nc_u32 v4, 100, v2
        100,
    ]);
    w.extend(ds(0x0D, 0, 1, 4, 0)); // ds_write_b32 v1, v4
    w.extend([
        sop2(0x15, EXEC, 12, EXEC), // s_andn2_b64 exec, s[12:13], exec: the odd lanes
        sopp(0x08, 6),              // s_cbranch_execz past their arm
        vop2(0x25, 4, LIT, 2),      // v_add_nc_u32 v4, 200, v2
        200,
    ]);
    w.extend(ds(0x0D, 0, 1, 4, 0)); // ds_write_b32 v1, v4
    w.extend(ds(0x36, 6, 5, 0, 0)); // ds_read_b32 v6, v5: an even lane's, from the other arm
    w.extend([
        sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
        sop1(0x24, 12, VCC),  // s_and_saveexec_b64 s[12:13], vcc: the even lanes again
    ]);
    w.extend(ds(0x36, 6, 5, 0, 0)); // ds_read_b32 v6, v5: an odd lane's
    w.push(sop1(0x04, EXEC, 12)); // s_mov_b64 exec, s[12:13]
    w.extend(vop3(0x360, 14, v(6), k(5))); // v_readlane_b32 s14, v6, 5
    w.extend(vop3(0x360, 15, v(6), k(40))); // v_readlane_b32 s15, v6, 40
    w.extend([
        sop2(0x00, 14, 14, 15), // s_add_u32 s14, s14, s15
        vopc(0xC1, LIT, 6),     // v_cmp_lt_u32 vcc, 250, v6
        250,
        sop1(0x10, 16, VCC), // s_bcnt1_i32_b64 s16, vcc
    ]);
    w.extend(vop3(0x365, 7, VCC, k(0))); // v_mbcnt_lo_u32_b32 v7, vcc_lo, 0
    w.extend(vop3(0x366, 7, VCC + 1, v(7))); // v_mbcnt_hi_u32_b32 v7, vcc_hi, v7
    w.extend([
        vop1(0x01, 9, 14),  // v_mov_b32 v9, s14
        vop1(0x01, 10, 16), // v_mov_b32 v10, s16
    ]);
    w.extend(stores([6, 9, 10, 7]));
    let shader = paired(&native_with(&w, true, 64, 256));
    let dword = |n: u32| 7 * n + if n.is_multiple_of(2) { 100 } else { 200 };
    let read: Vec<u32> = (0..64).map(|n| dword(63 - n)).collect();
    let big = (0..64).filter(|&n| read[n] > 250).fold(0u64, |m, n| m | 1 << n);
    assert!(big as u32 != 0 && big >> 32 != 0, "lanes of both halves counted");
    let want: Vec<u32> = (0..64)
        .flat_map(|n| [read[n], read[5] + read[40], big.count_ones(), (big & ((1 << n) - 1)).count_ones()])
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = run_paired(&shader, [0; 4], 256) else { return };
    same_as_console(&got, &want);
    eprintln!("ran on the hardware device: group-shared memory and lane reads across the halves");
}

/// xseriesrecomp: two console waves of 64 in a group of 128 (512 bytes of group-shared memory).
/// In each, lane 0 zeroes the wave's dword; every lane loops (lane & 3) + 1 + wave times,
/// adding its lane number to its sum and 1 to the wave's dword each round; after the loop each
/// lane reads the wave's total with no barrier, lanes 40-63 and 20-63 take their first lane's
/// sum, and past `s_barrier` each lane reads the other wave's total.
#[test]
fn paired_lanes_loop_apart_and_meet_the_other_wave_at_the_barrier() {
    let mut w = vec![
        vop2(0x16, 1, k(6), 0),  // v_lshrrev_b32 v1, 6, v0: the console wave
        vop2(0x1B, 2, k(63), 0), // v_and_b32 v2, 63, v0: the lane in it
        vop2(0x1A, 11, k(2), 1), // v_lshlrev_b32 v11, 2, v1
        vop1(0x01, 12, k(0)),    // v_mov_b32 v12, 0
        sop1(0x04, 22, EXEC),    // s_mov_b64 s[22:23], exec
        vopc(0xD2, k(0), 2),     // v_cmpx_eq_u32 exec, 0, v2: lane 0
    ];
    w.extend(ds(0x0D, 0, 11, 12, 0)); // ds_write_b32 v11, v12
    w.extend([
        sop1(0x04, EXEC, 22),   // s_mov_b64 exec, s[22:23]
        vop2(0x1B, 3, k(3), 2), // v_and_b32 v3, 3, v2
        vop2(0x25, 3, k(1), 3), // v_add_nc_u32 v3, 1, v3
        vop2(0x25, 3, v(1), 3), // v_add_nc_u32 v3, v1, v3: the rounds
        vop1(0x01, 4, k(0)),    // v_mov_b32 v4, 0
        vop1(0x01, 13, k(1)),   // v_mov_b32 v13, 1
        sop1(0x04, 20, EXEC),   // s_mov_b64 s[20:21], exec
        vop2(0x25, 4, v(2), 4), // loop: v_add_nc_u32 v4, v2, v4
    ]);
    w.extend(ds(0x00, 0, 11, 13, 0)); // ds_add_u32 v11, v13
    w.extend([
        vop2(0x25, 3, 193, 3),       // v_add_nc_u32 v3, -1, v3
        vopc(0xC5, k(0), 3),         // v_cmp_ne_u32 vcc, 0, v3
        sop2(0x0F, EXEC, EXEC, VCC), // s_and_b64 exec, exec, vcc
        sopp(0x09, -7),              // s_cbranch_execnz loop
        sop1(0x04, EXEC, 20),        // s_mov_b64 exec, s[20:21]
    ]);
    w.extend(ds(0x36, 5, 11, 0, 0)); // ds_read_b32 v5, v11
    w.extend([
        sop1(0x04, 24, EXEC), // s_mov_b64 s[24:25], exec
        vopc(0xD1, k(39), 2), // v_cmpx_lt_u32 exec, 39, v2: lanes 40-63
        vop1(0x02, 6, v(4)),  // v_readfirstlane_b32 s6, v4
        sop1(0x04, EXEC, 24), // s_mov_b64 exec, s[24:25]
        vopc(0xD1, k(19), 2), // v_cmpx_lt_u32 exec, 19, v2: lanes 20-63
        vop1(0x02, 7, v(4)),  // v_readfirstlane_b32 s7, v4
        sop1(0x04, EXEC, 24), // s_mov_b64 exec, s[24:25]
        vop1(0x01, 6, 6),     // v_mov_b32 v6, s6
        vop1(0x01, 9, 7),     // v_mov_b32 v9, s7
        0xD400_0000 | 0x346 << 16 | 6, // v_lshl_add_u32 v6, v9, 16, v6
        v(9) | k(16) << 9 | v(6) << 18,
        sopp(0x0A, 0),            // s_barrier
        vop2(0x1D, 14, k(4), 11), // v_xor_b32 v14, 4, v11
    ]);
    w.extend(ds(0x36, 7, 14, 0, 0)); // ds_read_b32 v7, v14
    w.extend(stores([4, 5, 6, 7]));
    let shader = paired(&native_with(&w, true, 128, 512));
    let rounds = |wave: u32, lane: u32| (lane & 3) + 1 + wave;
    let total = |wave: u32| (0..64).map(|lane| rounds(wave, lane)).sum::<u32>();
    let first = |wave: u32, lane: u32| lane * rounds(wave, lane);
    let want: Vec<u32> = (0..128)
        .flat_map(|t| {
            let (wave, lane) = (t / 64, t % 64);
            [first(wave, lane), total(wave), first(wave, 20) << 16 | first(wave, 40), total(1 - wave)]
        })
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = run_paired(&shader, [0; 4], 512) else { return };
    same_as_console(&got, &want);
    eprintln!("ran on the hardware device: two console waves, their loops and group-shared memory");
}

/// xseriesrecomp: one console wave: a permute from the mirror lane; a DPP row shift whose row
/// mask leaves rows 0 and 3 alone (rows 2 and 3 are lanes 32-63: rows are counted in console
/// lanes); a swizzle swapping the 16-lane rows of each 32 lanes; a lane write into lane 45.
#[test]
fn paired_lanes_permute_shift_and_write_lanes_of_both_halves() {
    let mut w = vop3(0x169, 1, v(0), k(3)).to_vec(); // v_mul_lo_u32 v1, v0, 3
    w.extend([
        vop2(0x25, 1, k(1), 1),  // v_add_nc_u32 v1, 1, v1
        vop2(0x26, 2, k(63), 0), // v_sub_nc_u32 v2, 63, v0
        vop2(0x1A, 2, k(2), 2),  // v_lshlrev_b32 v2, 2, v2
    ]);
    w.extend(ds(0xB3, 3, 2, 1, 0)); // ds_bpermute_b32 v3, v2, v1
    w.extend([
        vop1(0x01, 4, LIT), // v_mov_b32 v4, 1000
        1000,
        vop1(0x01, 4, 0xFA), // v_mov_b32 v4, v1 row_shr:1 row_mask:0x6 bank_mask:0xf
        0x6 << 28 | 0xF << 24 | 0x111 << 8 | 1,
    ]);
    w.extend(ds(0x35, 5, 1, 0, 0x401F)); // ds_swizzle_b32 v5, v1
    w.push(vop1(0x01, 6, v(0))); // v_mov_b32 v6, v0
    w.extend(vop3(0x361, 6, 0, k(45))); // v_writelane_b32 v6, s0, 45
    w.extend(stores([3, 4, 5, 6]));
    let shader = paired(&native_with(&w, true, 64, 0));
    let s0 = 0xABCD_1234;
    let x = |n: u32| 3 * n + 1;
    let want: Vec<u32> = (0..64)
        .flat_map(|n| {
            let shifted = if matches!(n >> 4, 1 | 2) && n & 15 != 0 { x(n - 1) } else { 1000 };
            let swizzled = x(n & 32 | (n & 31) ^ 16);
            [x(63 - n), shifted, swizzled, if n == 45 { s0 } else { n }]
        })
        .collect();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(got) = run_paired(&shader, [s0, 0, 0, 0], 256) else { return };
    same_as_console(&got, &want);
    eprintln!("ran on the hardware device: permutes, row masks, swizzles and lane writes");
}

/// xseriesrecomp: [`program`]'s wave OR inside a per-lane branch: the OR of both halves' lanes,
/// whichever take the branch; nothing stored when none does.
#[test]
fn paired_lanes_or_a_wave_inside_a_lane_branch() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        let shader = paired(&program(skip));
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let cases = [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1), (0, 0)];
        for (below, expected) in cases {
            let Some(got) = on_the_card(&shader, [below, 0]) else { return };
            assert_eq!(got, expected, "{name}: {below} threads in the branch");
        }
    }
    eprintln!("ran on the hardware device: the OR of both halves in every case");
}

/// xseriesrecomp: a wave value used past a per-lane branch: a per-half form gives each half its
/// own result; with the paired form on it is taken before that approximate one.
#[test]
fn a_wave_value_past_a_lane_branch_takes_the_paired_form_not_an_approximate_one() {
    let mut w = vec![
        sop1(0x03, 7, LIT), // s_mov_b32 s7, 0x77
        0x77,
        vop1(0x01, 5, k(1)),    // v_mov_b32 v5, 1
        vop2(0x16, 6, k(1), 0), // v_lshrrev_b32 v6, 1, v0
        vop2(0x1A, 7, v(6), 5), // v_lshlrev_b32 v7, v6, v5
        vopc(0xC4, 0, 0),       // v_cmp_gt_u32 vcc, s0, v0
        sop1(0x24, 12, VCC),    // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, 20),         // s_cbranch_execz past the OR
    ];
    w.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    w.extend([
        sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
        vop1(0x01, 8, 7),     // v_mov_b32 v8, s7
    ]);
    w.extend(stores([8, 7, 6, 0]));
    let native = native_with(&w, true, 64, 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    // xseriesrecomp: the wave-wide form is off here by default, so the paired form wins over
    // the approximate half-wave forms without `FIRST`.
    let first = super::TEST_PAIRS_FIRST.replace(Some(false));
    let pairs = super::TEST_PAIRS.replace(Some(true));
    let chosen = super::emit(&c, &native, &p, &st, &io, &res);
    super::TEST_PAIRS.set(Some(false));
    let approximate = super::emit(&c, &native, &p, &st, &io, &res);
    super::TEST_PAIRS.set(pairs);
    super::TEST_PAIRS_FIRST.set(first);
    lower::TEST_HOST_WAVE.set(wave);
    let (pairs, chosen, approximate) = (
        paired_of(&native).expect("the paired form").0,
        chosen.expect("emit"),
        approximate.expect("an approximate form"),
    );
    assert!(chosen.wave_pairs, "emit did not choose the paired form");
    assert!(chosen.dxil == pairs.dxil, "emit's choice is not the paired form");
    assert!(!approximate.wave_pairs && approximate.dxil != pairs.dxil, "without the paired form");
    let want = |s0: u32| -> Vec<u32> {
        let or = (0..64u32).filter(|&t| t < s0).fold(0u32, |m, t| m | 1 << (t >> 1));
        let s7 = if s0 == 0 { 0x77 } else { or };
        (0..64u32).flat_map(|t| [s7, 1 << (t >> 1), t >> 1, t]).collect()
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for s0 in [64u32, 40, 33, 32, 10, 1, 0] {
        let Some(got) = run_paired(&chosen, [s0, 0, 0, 0], 256) else { return };
        same_as_console(&got, &want(s0));
    }
    let Some(halves) = run_paired(&approximate, [10, 0, 0, 0], 256) else { return };
    // xseriesrecomp: without `PAIRS` an approximate half-wave form is taken, so a thread of
    // the upper half does not see the whole wave's value.
    assert!(halves != want(10), "the half-wave form is not meant to match the console");
    eprintln!("ran on the hardware device: the wave's value past the branch in every lane");
}

/// xseriesrecomp: with `VICTORY_WAVE_PAIRS_FIRST` on, the paired form is tried before the
/// wave-wide branch form: the same program takes a different form when it is off.
#[test]
fn pairs_first_takes_the_paired_form_before_the_wave_wide_form() {
    let native = program(0xBF88_0000);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let pairs = super::TEST_PAIRS.replace(Some(true));
    super::TEST_PAIRS_FIRST.set(Some(true));
    let first = super::emit(&c, &native, &p, &st, &io, &res).expect("paired first");
    super::TEST_PAIRS_FIRST.set(Some(false));
    let late = super::emit(&c, &native, &p, &st, &io, &res).expect("ordinary form");
    super::TEST_PAIRS_FIRST.set(None);
    super::TEST_PAIRS.set(pairs);
    lower::TEST_HOST_WAVE.set(wave);
    assert!(first.wave_pairs, "first did not take the paired form");
    assert!(!late.wave_pairs && first.dxil != late.dxil, "off took the same form");
}

/// xseriesrecomp: the paired form is only for whole console waves of compute work: a partial
/// group would need lanes past its end kept out of every effect, and a non-compute stage has no
/// console waves to pair. Both are refused with a reason instead of guessed at.
#[test]
fn paired_lanes_refuse_partial_groups_and_other_stages() {
    let native = native_with(&[], true, 96, 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).expect("container");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let partial = super::paired(&c, &native, &p, &io, &res).unwrap_err();
    let mut other = native.clone();
    other.stage = HwStage::Ps;
    // xseriesrecomp: the stage and its I/O must both say what stage the program is.
    other.io = StageIo::Ps {
        inputs: vec![],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let stage = super::paired(&c, &other, &p, &io, &res).unwrap_err();
    lower::TEST_HOST_WAVE.set(wave);
    assert!(partial.to_string().contains("does not fill its console waves"), "{partial}");
    assert!(stage.to_string().contains("outside compute"), "{stage}");
}


/// `VICTORY_SHADER_LEAN` for the lowering of `native` on a host of 32-lane waves, counted by
/// kind (`bitcode::census`); the switch is the thread's own (`lower::TEST_LEAN`).
fn census_with_lean(native: &NativeProgram, lean: bool) -> super::census::Census {
    census_at_level(native, u32::from(lean))
}

fn census_at_level(native: &NativeProgram, level: u32) -> super::census::Census {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let was = lower::TEST_LEAN.replace(Some(level));
    let shader = lowered_on(native, &p, &HashSet::new(), 32);
    lower::TEST_LEAN.set(was);
    let shader = shader.expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    super::census::take(&shader.dxil).expect("counted")
}

fn count(c: &super::census::Census, kind: &str) -> u32 {
    c.counts[super::census::KINDS.iter().position(|k| *k == kind).unwrap()]
}

/// A console wave64 program reading its thread index (`v_mbcnt`) in a one-dimensional group of
/// 64: with `VICTORY_SHADER_LEAN` no group barrier and no LDS counter make the wave's base.
#[test]
fn a_one_dimensional_group_takes_no_wave_base_meeting_when_lean() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    for (wave64, threads) in [(true, 64)] {
        let mut native = native_of(&words, wave64, threads);
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [threads, 1, 1] });
        let (old, lean) = (census_with_lean(&native, false), census_with_lean(&native, true));
        // (what is left are the exchanges of the program's own lane reads)
        assert!(count(&lean, "barrier") < count(&old, "barrier"), "wave64={wave64}: the wave base's meeting is gone");
        assert!(count(&lean, "total") < count(&old, "total"), "wave64={wave64}");
        // a two-dimensional group keeps the counter
        native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 2, 1] });
        assert_eq!(census_with_lean(&native, true), census_with_lean(&native, false), "wave64={wave64}");
    }
}

/// Two loads at one address (a VGPR pair from root constants): one read of the page directory
/// with `VICTORY_SHADER_LEAN`, two without.
#[test]
fn two_loads_of_one_page_read_the_directory_once_when_lean() {
    // Measures its own switch against the translation of today: not the pipeline's forms.
    crate::ir::opt::TEST_PIPE.set(Some(false));
    super::lower::TEST_GPU_MEM.set(Some(false));
    let flat = |vdst: u32| [0xDC30_8000, 0x007D_0002 | vdst << 24];
    let mut words = vec![
        0x7E04_0200, // v_mov_b32 v2, s0
        0x7E06_0201, // v_mov_b32 v3, s1
    ];
    words.extend(flat(4)); // global_load_dword v4, v[2:3], off
    words.extend(flat(5));
    words.extend_from_slice(&[
        0x4A08_0B04, // v_add_nc_u32 v4, v4, v5
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 4 << 8, // buffer_store_dword v4, off, s[8:11], 0
    ]);
    let native = native_of(&words, false, 64);
    let (old, lean) = (census_with_lean(&native, false), census_with_lean(&native, true));
    // (the second data load is the first's again once the one handle is shared)
    assert_eq!((count(&old, "buffer_load"), count(&lean, "buffer_load")), (4, 2));
    assert!(count(&lean, "total") < count(&old, "total"));
}

/// A value made under a lane guard and read only under the same guard needs no old value:
/// with `VICTORY_SHADER_LEAN=2` its select is gone; one read where every lane runs keeps it.
#[test]
fn a_guarded_value_read_only_under_its_guard_has_no_select_at_level_two() {
    // Measures its own switch against the translation of today: not the pipeline's forms.
    // (the counts are of the level alone: not with `VICTORY_SHADER_PROVEN` in the environment)
    super::proven::TEST_ON.set(Some(false));
    crate::ir::opt::TEST_PIPE.set(Some(false));
    super::lower::TEST_GPU_MEM.set(Some(false));
    let head = [
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x4A08_0100, // v_add_nc_u32 v4, v0, v0
        0x4A0A_0904, // v_add_nc_u32 v5, v4, v4
    ];
    let store = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | 2 << 16 | 5 << 8];
    let mut words = head.to_vec();
    words.extend(store);
    words.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let native = native_of(&words, true, 64);
    let (one, two) = (census_at_level(&native, 1), census_at_level(&native, 2));
    assert_eq!(count(&one, "guard_select"), 2);
    assert_eq!(count(&two, "guard_select"), 0);
    eprintln!("guarded program: total {} -> {}", count(&one, "total"), count(&two, "total"));
    assert!(count(&two, "total") < count(&one, "total"));
    // v4 read again after the guard ends: its select stays
    let mut words = head.to_vec();
    words.push(0xBEFE_040C);
    words.extend([0x4A0C_0904 | 0x0 /* v_add_nc_u32 v6, v4, v4 */]);
    words.extend([0x38 << 26 | 0x1C << 18, 0x80 << 24 | 2 << 16 | 6 << 8]);
    let native = native_of(&words, true, 64);
    assert_eq!(count(&census_at_level(&native, 2), "guard_select"), 1 + 0);
}

/// The counts of `native` with `VICTORY_SHADER_MEM` on or off (the thread's own setting).
fn census_with_mem(native: &NativeProgram, on: bool) -> super::census::Census {
    let was = lower::TEST_MEM.replace(Some(on));
    let census = census_at_level(native, 0);
    lower::TEST_MEM.set(was);
    census
}

fn print_counts(what: &str, off: &super::census::Census, on: &super::census::Census) {
    for kind in ["total", "arith", "select", "cast", "buffer_load", "cbuffer_load", "lds_load", "lds_store", "clamp"] {
        eprintln!("{what} {kind}: {} -> {}", count(off, kind), count(on, kind));
    }
}

/// A 16-byte LDS write and read at `thread * 16` in a group of 64 threads with 1 KiB of
/// shared memory: every dword is provably inside, so with `VICTORY_SHADER_MEM` no index is
/// clamped and no read is selected against 0.
#[test]
fn lds_accesses_inside_the_allocation_have_no_clamp_with_mem() {
    let mut w = vec![vop2(0x1A, 1, k(4), 0)]; // v_lshlrev_b32 v1, 4, v0
    for n in 0..4 {
        w.push(vop1(1, 4 + n, k(n + 1))); // v_mov_b32 v(4+n), n + 1
    }
    w.extend(ds(0xDF, 0, 1, 4, 0)); // ds_write_b128 v1, v[4:7]
    w.extend(ds(0xFF, 8, 1, 0, 0)); // ds_read_b128 v[8:11], v1
    w.extend(stores([8, 9, 10, 11]));
    let native = native_with(&w, false, 64, 1024);
    let (off, on) = (census_with_mem(&native, false), census_with_mem(&native, true));
    print_counts("lds", &off, &on);
    assert!(count(&on, "select") < count(&off, "select"));
    assert!(count(&on, "total") < count(&off, "total"));
    assert_eq!((count(&on, "lds_load"), count(&on, "lds_store")), (count(&off, "lds_load"), count(&off, "lds_store")));
    // half the memory: the upper threads' accesses are past it and keep their clamp
    let native = native_with(&w, false, 64, 512);
    let (off, on) = (census_with_mem(&native, false), census_with_mem(&native, true));
    assert_eq!(count(&on, "select"), count(&off, "select"));
}

/// 16-bit floats widened by `v_cvt_f32_f16` and packed halves: no mask before `f16tof32`.
#[test]
fn half_widening_takes_no_mask_with_mem() {
    // Measures its own switch against the translation of today: not the pipeline's forms.
    crate::ir::opt::TEST_PIPE.set(Some(false));
    super::lower::TEST_GPU_MEM.set(Some(false));
    let mut w = vec![vop2(0x32, 5, v(0), 0)]; // v_add_f16 v5, v0, v0 (a thread's number: no constants)
    w.extend(stores([5, 5, 5, 5]));
    let native = native_of(&w, false, 64);
    let (off, on) = (census_with_mem(&native, false), census_with_mem(&native, true));
    print_counts("half", &off, &on);
    assert!(count(&on, "total") < count(&off, "total"));
}

/// A four-dword scalar buffer load at a computed byte (a lane's value taken as the
/// wave's): the rows its dwords lie in are read once, not once per dword.
#[test]
fn a_computed_scalar_buffer_load_of_four_dwords_reads_two_rows_with_mem() {
    let mut w = vec![
        vop1(2, 16, v(0)), // v_readfirstlane_b32 s16, v0
        0xF400_0000 | 0x0A << 18 | 12 << 6 | 4, // s_buffer_load_dwordx4 s[12:15], s[8:11], s16
        16 << 25,
    ];
    for n in 0..4 {
        w.push(vop1(1, 4 + n, 12 + n)); // v_mov_b32 v(4+n), s(12+n)
    }
    w.extend(stores([4, 5, 6, 7]));
    let native = native_of(&w, false, 64);
    let (off, on) = (census_with_mem(&native, false), census_with_mem(&native, true));
    print_counts("sbuffer", &off, &on);
    // (one more read is the root constants')
    assert_eq!(count(&off, "cbuffer_load") - count(&on, "cbuffer_load"), 2);
    assert!(count(&on, "total") < count(&off, "total"));
}

#[test]
fn paired_only_list_parses_and_matches_hash_prefixes() {
    let only = super::parse_paired_only(Some("0A5ecfee6b79e13b, 71883e40;;  55679a05"));
    assert_eq!(only, ["0a5ecfee6b79e13b", "71883e40", "55679a05"]);
    assert!(super::parse_paired_only(None).is_empty());
    assert!(super::parse_paired_only(Some(" , ")).is_empty());
    assert!(super::hash_listed("0a5ecfee6b79e13b", &only));
    assert!(super::hash_listed("71883e40620a567a", &only));
    assert!(!super::hash_listed("89d08e561897d4e5", &only));
    assert!(!super::hash_listed("", &only));
    assert!(!super::hash_listed("0a5ecfee6b79e13b", &[]));
}

/// The counts of `native` with `VICTORY_SHADER_BRANCH_LOADS` on or off (the thread's own
/// setting).
fn census_with_branch_loads(native: &NativeProgram, on: bool) -> super::census::Census {
    let was = lower::TEST_BRANCH_LOADS.replace(Some(on));
    let census = census_at_level(native, 0);
    lower::TEST_BRANCH_LOADS.set(was);
    census
}

/// A buffer load under a lane guard, read after the guard ends: without
/// `VICTORY_SHADER_BRANCH_LOADS` every lane loads and a select keeps the old value; with it the
/// load is in a branch on the guard and a phi joins the old value (valid DXIL either way).
#[test]
fn a_guarded_load_is_branched_with_the_switch() {
    let words = [
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0x38 << 26 | 0x0C << 18,
        0x80 << 24 | 2 << 16 | 4 << 8, // buffer_load_dword v4, off, s[8:11], 0
        0xBEFE_040C,                   // s_mov_b64 exec, s[12:13]
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 4 << 8, // buffer_store_dword v4, off, s[8:11], 0
    ];
    for wave64 in [true] {
        let native = native_of(&words, wave64, 64);
        let (off, on) = (census_with_branch_loads(&native, false), census_with_branch_loads(&native, true));
        assert!(count(&off, "guard_select") >= 1, "wave64={wave64}");
        assert_eq!(count(&on, "guard_select"), 0, "wave64={wave64}");
        assert!(count(&on, "phi") > count(&off, "phi"), "wave64={wave64}");
        assert_eq!(count(&on, "buffer_load"), count(&off, "buffer_load"), "wave64={wave64}");
        assert!(count(&on, "blocks") > count(&off, "blocks"), "wave64={wave64}");
    }
}

/// A load every lane that reaches it runs has no guard: the switch changes nothing.
#[test]
fn an_unguarded_load_is_not_branched() {
    let words = [
        0x38 << 26 | 0x0C << 18,
        0x80 << 24 | 2 << 16 | 4 << 8, // buffer_load_dword v4, off, s[8:11], 0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 4 << 8, // buffer_store_dword v4, off, s[8:11], 0
    ];
    let native = native_of(&words, true, 64);
    assert_eq!(census_with_branch_loads(&native, true), census_with_branch_loads(&native, false));
}

/// The lowering of `native` on a host of 32-lane waves with `VICTORY_WAVE_EXCHANGE` on or off
/// (the thread's own setting), validated, and its counts.
fn exchanged(native: &NativeProgram, on: bool) -> (HostShader, super::census::Census) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let was = lower::TEST_EXCHANGE_ONCE.replace(Some(on));
    // (`VICTORY_WAVE_FORM=1` has its own exchange in place of this one: off here)
    let form = super::wave_form::TEST_FORM.replace(Some(false));
    let shader = lowered_on(native, &p, &HashSet::new(), 32);
    super::wave_form::TEST_FORM.set(form);
    lower::TEST_EXCHANGE_ONCE.set(was);
    let shader = shader.expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let census = super::census::take(&shader.dxil).expect("counted");
    (shader, census)
}

/// Two lane masks read as data in one block, in a group of two console waves of 64 (halves
/// exchanged through LDS): with `VICTORY_WAVE_EXCHANGE=1` the exchanges take the two buffers
/// in turn and the block pays one barrier per exchange and one at its end, not two per
/// exchange.
#[test]
fn exchanges_in_one_block_share_their_second_barrier() {
    let store = |v: u32| [0x38 << 26 | 0x1C << 18, 0x80 << 24 | 2 << 16 | v << 8];
    let mut words = Vec::new();
    for (k, s) in [(1u32, 0u32), (3, 1), (5, 2)] {
        words.push(0x7D86_0000 | s); // v_cmp_le_u32 vcc, s<s>, v0
        words.push(0x7E00_026A | k << 17); // v_mov_b32 v<k>, vcc_lo
        words.push(0x7E00_026B | (k + 1) << 17); // v_mov_b32 v<k+1>, vcc_hi
    }
    for v in 1..=6 {
        words.extend(store(v));
    }
    let mut native = native_of(&words, true, 128);
    native.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [128, 1, 1] });
    let (_, off) = exchanged(&native, false);
    let (_, on) = exchanged(&native, true);
    eprintln!("barriers {} -> {}", count(&off, "barrier"), count(&on, "barrier"));
    assert!(count(&on, "barrier") < count(&off, "barrier"));
    assert_eq!(count(&on, "lds_store"), count(&off, "lds_store"));
    assert_eq!(count(&on, "lds_load"), count(&off, "lds_load"));
}

/// One console wave of 64 (two host waves), one exchange in its last block: nothing writes
/// the buffer after it, so with `VICTORY_WAVE_EXCHANGE=1` it has no second barrier; the rest
/// of the program is the same.
#[test]
fn an_exchange_nothing_follows_has_no_second_barrier() {
    let words = [
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0x7E02_026A, // v_mov_b32 v1, vcc_lo
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
    ];
    let native = native_of(&words, true, 64);
    let (off, on) = (exchanged(&native, false).1, exchanged(&native, true).1);
    assert_eq!(count(&on, "barrier") + 1, count(&off, "barrier"));
    assert_eq!(count(&on, "total") + 1, count(&off, "total"));
}

/// A lane mask exchanged in a loop: the next turn's exchange writes the buffer this turn's
/// read, before any other barrier, so the loop keeps its second barrier (valid DXIL either way).
#[test]
fn an_exchange_in_a_loop_keeps_its_second_barrier() {
    let store = |v: u32| [0x38 << 26 | 0x1C << 18, 0x80 << 24 | 2 << 16 | v << 8];
    let mut words = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
        // loop:
        0x7D86_0200, // v_cmp_le_u32 vcc, s0, v1
        0x7E04_026A, // v_mov_b32 v2, vcc_lo
        0x4A02_0281, // v_add_nc_u32 v1, 1, v1
        0x8000_8100, // s_add_u32 s0, s0, 1
        0xBF0A_8400, // s_cmp_lt_u32 s0, 4
    ];
    // s_cbranch_scc1 loop (word 1; the offset counts from the next word)
    let back = 1 - (words.len() as i32 + 1);
    words.push(0xBF85_0000 | (back as u32 & 0xFFFF));
    words.extend(store(2));
    let native = native_of(&words, true, 128);
    let (off, on) = (exchanged(&native, false).1, exchanged(&native, true).1);
    eprintln!("loop barriers {} -> {}", count(&off, "barrier"), count(&on, "barrier"));
    assert!(count(&off, "blocks") > 1, "a loop");
    assert_eq!(count(&on, "barrier"), count(&off, "barrier"));
}

/// `native` lowered for a host of 32-lane waves with `VICTORY_WAVE_FORM` on or off for this
/// thread only, validated when a validator is present, with its counts.
fn formed(native: &NativeProgram, on: bool) -> (HostShader, super::census::Census) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let was = super::wave_form::TEST_FORM.replace(Some(on));
    let shader = lowered_on(native, &p, &HashSet::new(), 32);
    super::wave_form::TEST_FORM.set(was);
    let shader = shader.expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let census = super::census::take(&shader.dxil).expect("counted");
    (shader, census)
}

/// One console wave of `threads` threads whose lanes cross halves (`v_mbcnt`, so the two host
/// waves exchange). v1 = 4 t + 5. Under EXEC = the lanes past s0 (`v_cmpx`, a guard, no
/// branch) v4 takes the first lane's v1 (`v_readfirstlane`); then, every lane in EXEC, three
/// first-lane reads in a row (v1, the lane number, v1 ^ 48) go to v5, v6, v8. Each thread
/// stores v4, v5, its lane number (`v_mbcnt` of EXEC on entry), v8.
fn first_lane_reads(threads: u32) -> NativeProgram {
    let mut w = Vec::new();
    w.extend(vop3(0x365, 7, EXEC, k(0))); // v_mbcnt_lo_u32_b32 v7, exec_lo, 0
    w.extend(vop3(0x366, 7, EXEC + 1, v(7))); // v_mbcnt_hi_u32_b32 v7, exec_hi, v7
    w.extend([
        vop2(0x1A, 1, k(2), 0),  // v_lshlrev_b32 v1, 2, v0
        vop2(0x25, 1, k(5), 1),  // v_add_nc_u32 v1, 5, v1
        vop2(0x1D, 8, k(48), 1), // v_xor_b32 v8, 48, v1
        vop1(0x01, 4, k(0)),     // v_mov_b32 v4, 0
        sop1(0x04, 24, EXEC),    // s_mov_b64 s[24:25], exec
        vopc(0xD1, 0, 0),        // v_cmpx_lt_u32 exec, s0, v0: the lanes past s0
        vop1(0x02, 6, v(1)),     // v_readfirstlane_b32 s6, v1
        vop1(0x01, 4, 6),        // v_mov_b32 v4, s6
        sop1(0x04, EXEC, 24),    // s_mov_b64 exec, s[24:25]
        vop1(0x02, 7, v(1)),     // v_readfirstlane_b32 s7, v1
        vop1(0x02, 17, v(7)),    // v_readfirstlane_b32 s17, v7
        vop1(0x02, 18, v(8)),    // v_readfirstlane_b32 s18, v8
        vop1(0x01, 5, 7),        // v_mov_b32 v5, s7
        vop1(0x01, 6, 17),       // v_mov_b32 v6, s17
        vop1(0x01, 8, 18),       // v_mov_b32 v8, s18
    ]);
    w.extend(stores([4, 5, 7, 8]));
    native_of(&w, true, threads)
}

/// The console's dwords of [`first_lane_reads`] with root constant `s0`.
fn first_lane_reads_want(threads: u32, s0: u32) -> Vec<u32> {
    let first = (s0 + 1 < threads).then_some(s0 + 1);
    (0..threads)
        .flat_map(|t| {
            let guarded = match first {
                Some(f) if t > s0 => 4 * f + 5,
                _ => 0,
            };
            [guarded, 5, t % 64, 5 ^ 48]
        })
        .collect()
}

/// `VICTORY_WAVE_FORM=1`: a first-lane read under a guard exchanges "this half has a lane"
/// and its value in one exchange (two group barriers, not four), first-lane reads in a row
/// share one exchange, and EXEC on entry of a full group is all 64 lanes with no exchange; on
/// the card each gives the console's value, whether the first lane is in the lower half, at
/// the boundary, in the upper half or nowhere.
#[test]
fn first_lane_reads_share_one_exchange_with_the_classified_forms() {
    let native = first_lane_reads(64);
    let (off, off_n) = formed(&native, false);
    let (on, on_n) = formed(&native, true);
    eprintln!("barriers {} -> {}", count(&off_n, "barrier"), count(&on_n, "barrier"));
    // 1 guarded read (2 exchanges -> 1), 3 in a row (3 -> 1) and EXEC on entry read as a
    // number, all 64 lanes of a full group (1 -> 0): 6 exchanges -> 2
    assert_eq!(count(&off_n, "barrier") - count(&on_n, "barrier"), 2 * 4);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for s0 in [0, 3, 30, 31, 32, 40, 62, 63, 100] {
        let want = first_lane_reads_want(64, s0);
        let Some(got_off) = run_paired(&off, [s0, 0, 0, 0], 256) else { return };
        let Some(got_on) = run_paired(&on, [s0, 0, 0, 0], 256) else { return };
        same_as_console(&got_off, &want);
        same_as_console(&got_on, &want);
    }
    eprintln!("ran on the hardware device: first-lane reads, both forms");
}

/// The same in groups of two console waves (128 threads: each console wave has its own
/// exchange area) and in a group that is not a whole number of console waves (96 threads:
/// the second console wave has no upper half).
#[test]
fn first_lane_reads_in_groups_of_several_and_partial_console_waves() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for threads in [128u32, 96] {
        let native = first_lane_reads(threads);
        let (off, _) = formed(&native, false);
        let (on, on_n) = formed(&native, true);
        assert!(count(&on_n, "barrier") > 0, "the halves exchange");
        for s0 in [0, 31, 40, 63, 70, 100, 127] {
            // each console wave on its own: lanes t - 64 w, the first lane past s0 in it
            let want: Vec<u32> = (0..threads)
                .flat_map(|t| {
                    let base = t / 64 * 64;
                    let end = (base + 64).min(threads);
                    let first = (base..end).find(|&u| u > s0);
                    let guarded = match first {
                        Some(f) if t > s0 => 4 * f + 5,
                        _ => 0,
                    };
                    let lane0 = 4 * base + 5;
                    [guarded, lane0, t % 64, lane0 ^ 48]
                })
                .collect();
            let dwords = 4 * threads;
            let Some(got_off) = run_paired(&off, [s0, 0, 0, 0], dwords) else { return };
            let Some(got_on) = run_paired(&on, [s0, 0, 0, 0], dwords) else { return };
            same_as_console(&got_off, &want);
            same_as_console(&got_on, &want);
        }
    }
    eprintln!("ran on the hardware device: several and partial console waves");
}

/// `native` lowered with `VICTORY_WAVE_FORM=1`, the elections and own first-lane reads of
/// [`super::elect`] proved or not (`elect`), with its counts.
fn elected(native: &NativeProgram, elect: bool) -> (HostShader, super::census::Census) {
    let was = super::elect::TEST_OFF.replace(!elect);
    let r = formed(native, true);
    super::elect::TEST_OFF.set(was);
    r
}

/// One console wave of 64 threads: v1 = the lane's number (`v_mbcnt` over all lanes); the lane
/// whose number is EXEC's first lane (`s_ff1`) is elected (`v_cmpx`) and, alone, loads the
/// UAV's dword at `address` and adds s1 (and, with `store`, writes a dword); EXEC is restored
/// and every lane reads the elected lane's sum (`v_readfirstlane`). Each thread stores its
/// lane number and that sum.
fn election(address: &[u32], store: bool) -> NativeProgram {
    let mut w = Vec::new();
    w.extend(vop3(0x365, 1, 193, k(0))); // v_mbcnt_lo_u32_b32 v1, -1, 0
    w.extend(vop3(0x366, 1, 193, v(1))); // v_mbcnt_hi_u32_b32 v1, -1, v1
    w.extend([
        sop1(0x04, 24, EXEC), // s_mov_b64 s[24:25], exec
        sop1(0x14, 6, EXEC),  // s_ff1_i32_b64 s6, exec
        vop1(0x01, 4, k(3)),  // v_mov_b32 v4, 3
        vopc(0xD2, 6, 1),     // v_cmpx_eq_u32 exec, s6, v1: the elected lane
    ]);
    w.extend_from_slice(address); // v2: the address
    w.extend([0xE030_1000, 0x8002_0000 | 3 << 8 | 2]); // buffer_load_dword v3, v2, s[8:11], 0 offen
    w.push(vop2(0x25, 4, 1, 3)); // v_add_nc_u32 v4, s1, v3
    if store {
        w.extend(store_at(4, 2)); // buffer_store_dword v4, v2, s[8:11], 0 offen
    }
    w.extend([
        sop1(0x04, EXEC, 24), // s_mov_b64 exec, s[24:25]
        vop1(0x02, 16, v(4)), // v_readfirstlane_b32 s16, v4
        vop1(0x01, 5, 16),    // v_mov_b32 v5, s16
    ]);
    w.extend(stores([1, 5, 1, 5]));
    native_of(&w, true, 64)
}

/// A dword of `data` at the byte offset in `addr` of the raw UAV.
const fn store_at(data: u32, addr: u32) -> [u32; 2] {
    [0xE070_1000, 0x8002_0000 | data << 8 | addr]
}

/// `VICTORY_WAVE_FORM=1`: an election whose lane loads at an address every lane holds alike
/// and adds a scalar, read back by the whole wave, is made by each host wave on its own (no
/// exchange for the read); at an address that differs between lanes, or with a write in the
/// elected code, the form of before stays. On the card every form gives the console's values.
#[test]
fn an_elected_lanes_load_is_made_by_each_host_wave_when_its_address_is_the_waves() {
    let uniform = [vop1(0x01, 2, 2)]; // v_mov_b32 v2, s2
    let per_lane = [vop2(0x1A, 2, k(2), 0)]; // v_lshlrev_b32 v2, 2, v0
    let cases: [(&str, NativeProgram, bool); 3] = [
        ("a wave-uniform address", election(&uniform, false), true),
        ("a per-lane address", election(&per_lane, false), false),
        ("a write in the elected code", election(&uniform, true), false),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (what, native, taken) in cases {
        let (off, _) = formed(&native, false);
        let (without, without_n) = elected(&native, false);
        let (with, with_n) = elected(&native, true);
        let (b0, b1) = (count(&without_n, "barrier"), count(&with_n, "barrier"));
        eprintln!("{what}: barriers {b0} -> {b1}");
        if taken {
            assert_eq!(b0 - b1, 2, "{what}: the read of the elected lane's sum needs no exchange");
        } else {
            assert_eq!(b0, b1, "{what}: the form of before");
            assert_eq!(with.dxil, without.dxil, "{what}: the form of before");
        }
        // (dwords past the 256 the threads store: zero, whichever host wave loads first)
        for (s1, s2) in [(7u32, 1024u32), (1000, 1028), (u32::MAX, 1040)] {
            // the console: lane 0 is elected; it reads a zero dword
            let want: Vec<u32> = (0..64).flat_map(|t| [t, s1, t, s1]).collect();
            for (form, shader) in [("off", &off), ("on", &with)] {
                let Some(got) = run_paired(shader, [0, s1, s2, 0], 272) else { return };
                let got = &got[..256];
                if what.contains("write") {
                    // (the dword written by the elected lane lands where the threads store)
                    let lanes: Vec<u32> = (0..64).map(|t| got[4 * t]).collect();
                    assert_eq!(lanes, (0..64).collect::<Vec<u32>>(), "{what}, {form}: lane numbers");
                    continue;
                }
                assert!(!form.is_empty());
                same_as_console(got, &want);
            }
        }
    }
    eprintln!("ran on the hardware device: elections");
}

/// `VICTORY_WAVE_FORM=1`: a first-lane read under a guard (the lanes past s0) of a value the
/// guard's lanes hold alike (s1 + 5), read again only under that guard, takes the host wave's
/// own first lane in the guard: no exchange, and the console's values whether the guard's
/// lanes are in one half, both, or none.
#[test]
fn a_first_lane_read_of_what_a_guards_lanes_hold_alike_needs_no_exchange() {
    let mut w = Vec::new();
    w.extend(vop3(0x365, 7, EXEC, k(0))); // v_mbcnt_lo_u32_b32 v7, exec_lo, 0
    w.extend(vop3(0x366, 7, EXEC + 1, v(7))); // v_mbcnt_hi_u32_b32 v7, exec_hi, v7
    w.extend([
        vop1(0x01, 4, k(0)),    // v_mov_b32 v4, 0
        sop1(0x04, 24, EXEC),   // s_mov_b64 s[24:25], exec
        vopc(0xD1, 0, 0),       // v_cmpx_lt_u32 exec, s0, v0: the lanes past s0
        vop1(0x01, 3, 1),       // v_mov_b32 v3, s1
        vop2(0x25, 3, k(5), 3), // v_add_nc_u32 v3, 5, v3
        vop1(0x02, 16, v(3)),   // v_readfirstlane_b32 s16, v3
        vop2(0x25, 4, 16, 0),   // v_add_nc_u32 v4, s16, v0
        sop1(0x04, EXEC, 24),   // s_mov_b64 exec, s[24:25]
    ]);
    w.extend(stores([4, 7, 4, 7]));
    let native = native_of(&w, true, 64);
    let (off, _) = formed(&native, false);
    let (_, without_n) = elected(&native, false);
    let (with, with_n) = elected(&native, true);
    assert_eq!(count(&without_n, "barrier") - count(&with_n, "barrier"), 2);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for s0 in [0u32, 20, 31, 40, 63, 100] {
        let s1 = 0x1234_5678;
        let want: Vec<u32> = (0..64)
            .flat_map(|t| {
                let v4 = if t > s0 { s1 + 5 + t } else { 0 };
                [v4, t, v4, t]
            })
            .collect();
        for shader in [&off, &with] {
            let Some(got) = run_paired(shader, [s0, s1, 0, 0], 256) else { return };
            same_as_console(&got, &want);
        }
    }
    eprintln!("ran on the hardware device: first-lane reads under a guard");
}

/// [`program`] with a condition every lane has alike: `if (5 < s0) { ...wave OR... }`.
fn program_uniform(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281,         // v_mov_b32 v5, 1
        0x2C0C_0081,         // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06,         // v_lshlrev_b32 v7, v6, v5
        vop1(0x01, 8, k(5)), // v_mov_b32 v8, 5
        vopc(0xC4, 0, 8),    // v_cmp_gt_u32 vcc, s0, v8
        0xBE8C_246A,         // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,           // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// `VICTORY_WAVE_FORM=1`: a branch taken wave-wide on a condition every lane has alike (a
/// compare of a root constant with a constant) is decided by each host wave from its own lane,
/// with no exchange; on the card the wave OR inside is the console's either way.
#[test]
fn a_wave_wide_branch_on_a_condition_every_lane_has_alike_needs_no_exchange() {
    let native = program_uniform(0xBF88_0000); // s_cbranch_execz
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the branch");
    let wide = HashSet::from([branch]);
    let build = |form: bool, elect: bool| {
        let was = super::wave_form::TEST_FORM.replace(Some(form));
        let off = super::elect::TEST_OFF.replace(!elect);
        let shader = lowered(&native, &p, &wide).expect("lower");
        super::elect::TEST_OFF.set(off);
        super::wave_form::TEST_FORM.set(was);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let n = super::census::take(&shader.dxil).expect("counted");
        (shader, n)
    };
    let (old, _) = build(false, false);
    let (_, without) = build(true, false);
    let (new, with) = build(true, true);
    eprintln!("barriers {} -> {}", count(&without, "barrier"), count(&with, "barrier"));
    assert_eq!(count(&without, "barrier") - count(&with, "barrier"), 2);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (s0, want) in [(6u32, u32::MAX), (100, u32::MAX), (5, 0), (0, 0)] {
        for shader in [&old, &new] {
            let Some(got) = run_paired(shader, [s0, 0, 0, 0], 4) else { return };
            assert_eq!(got[0], want, "s0 = {s0}");
        }
    }
    eprintln!("ran on the hardware device: a wave-wide branch on a uniform condition");
}

/// `VICTORY_SHADER_PROVEN`: one console wave of 64 lanes on a host of 32-lane waves, in the
/// paired form and in the form of two host waves. Lanes above `s0` run a guarded stretch: `v4`
/// is read after it by every lane (its old value is needed), `v5` too, `v6` only by a store
/// under the same guard (no old value). Lanes below `s1` take a branch: `v7` is read only in
/// it (no old value), `v8` after the join (needed). With the switch the program writes what it
/// writes without it, which is what the console writes, and it has fewer selects but not none.
#[test]
fn proven_writes_keep_the_values_other_lanes_read() {
    let mut w = vec![
        vop2(0x1B, 2, k(63), 0), // v_and_b32 v2, 63, v0: the lane
        vop2(0x25, 5, k(33), 0), // v_add_nc_u32 v5, 33, v0
        vop2(0x25, 8, k(17), 0), // v_add_nc_u32 v8, 17, v0
        vop2(0x1A, 15, k(4), 0), // v_lshlrev_b32 v15, 4, v0
        sop1(0x04, 22, EXEC),    // s_mov_b64 s[22:23], exec
        vopc(0xD1, 0, 2),        // v_cmpx_lt_u32 exec, s0, v2: lanes above s0
        vop2(0x25, 4, v(2), 2),  // v_add_nc_u32 v4, v2, v2
        vop2(0x25, 5, v(4), 4),  // v_add_nc_u32 v5, v4, v4
        vop2(0x25, 6, v(5), 2),  // v_add_nc_u32 v6, v5, v2
    ];
    w.extend(store(6, 15, 4));
    w.extend([
        sop1(0x04, EXEC, 22),    // s_mov_b64 exec, s[22:23]
        vopc(0xC4, 1, 2),        // v_cmp_gt_u32 vcc, s1, v2: lanes below s1
        sop1(0x24, 24, VCC),     // s_and_saveexec_b64 s[24:25], vcc
        sopp(0x08, 2),           // s_cbranch_execz past the arm
        vop2(0x25, 7, v(2), 2),  // v_add_nc_u32 v7, v2, v2
        vop2(0x25, 8, v(7), 2),  // v_add_nc_u32 v8, v7, v2
        sop1(0x04, EXEC, 24),    // s_mov_b64 exec, s[24:25]
    ]);
    w.extend(store(5, 15, 0));
    w.extend(store(8, 15, 8));
    w.extend(store(4, 15, 12));
    let native = native_with(&w, true, 64, 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let verdicts = super::proven::analyse(&p, &st).counts;
    // Quiet: v2, v15, the first v5 and v8 (no lane misses them), v6, v7. Needed: v4 and the
    // guarded v5 (read where the guard does not hold), the arm's v8 (a join).
    assert!(verdicts[0] >= 2 && verdicts[1] >= 1 && verdicts[4] >= 2, "{verdicts:?}");
    let want = |s0: u32, s1: u32| -> Vec<u32> {
        (0..64u32)
            .flat_map(|lane| {
                let (a, b) = (s0 < lane, s1 > lane);
                [if a { 4 * lane } else { lane + 33 }, if a { 5 * lane } else { 0 }, if b { 3 * lane } else { lane + 17 }, if a { 2 * lane } else { 0 }]
            })
            .collect()
    };
    let build = |on: bool, pairs: bool| {
        let was = super::proven::TEST_ON.replace(Some(on));
        let shader = if pairs { paired(&native) } else { lowered_on(&native, &p, &HashSet::new(), 32).expect("lower") };
        super::proven::TEST_ON.set(was);
        let selects = super::census::take(&shader.dxil).map_or(0, |c| count(&c, "guard_select"));
        (shader, selects)
    };
    for pairs in [true, false] {
        let ((off, off_selects), (on, on_selects)) = (build(false, pairs), build(true, pairs));
        assert!(on_selects < off_selects && on_selects > 0, "pairs {pairs}: {off_selects} -> {on_selects} guard selects");
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        for (s0, s1) in [(0, 64), (63, 0), (10, 50), (31, 32), (40, 20), (32, 33)] {
            for (name, shader) in [("off", &off), ("on", &on)] {
                let Some(got) = run_paired(shader, [s0, s1, 0, 0], 256) else {
                    eprintln!("pairs {pairs}: no hardware device takes the program; {off_selects} -> {on_selects} guard selects, not run");
                    return;
                };
                if let Some(n) = (0..256).find(|&n| got[n] != want(s0, s1)[n]) {
                    panic!("pairs {pairs}, switch {name}, s0 {s0}, s1 {s1}: lane {}, dword {}: {:#x}, the console's {:#x}", n / 4, n % 4, got[n], want(s0, s1)[n]);
                }
            }
        }
        eprintln!("pairs {pairs}: {off_selects} -> {on_selects} guard selects; the console's values with and without the switch");
    }
}

/// Several console groups in one host group (`VICTORY_GROUP_MERGE`): a program of 32 threads
/// stores its global index + 1 at that index. Made to run four console groups in a host group,
/// it stores the same as made plainly, for counts of console groups that are and are not a
/// multiple of four, and run one console group a host group (an indirect dispatch's word).
#[test]
fn merged_groups_store_what_plain_ones_do() {
    // s5 holds the group's number along X (TGID_X_EN); copied to s6 before the prologue's
    // own use of s5.
    let body = [
        0x7E04_0206, // v_mov_b32 v2, s6
        0x3406_0485, // v_lshlrev_b32 v3, 5, v2
        0x4A06_0700, // v_add_nc_u32 v3, v0, v3
        0x3402_0682, // v_lshlrev_b32 v1, 2, v3
        0x4A08_0681, // v_add_nc_u32 v4, 1, v3
        0x38 << 26 | 0x1C << 18 | 0x1000,
        0x80 << 24 | 2 << 16 | 4 << 8 | 1, // buffer_store_dword v4, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&body, false, 32);
    let mut code = 0xBE86_0305u32.to_le_bytes().to_vec(); // s_mov_b32 s6, s5
    code.extend_from_slice(&native.code);
    native.code = code;
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 7;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let plain = lowered(&native, &p, &HashSet::new()).expect("lower");
    let merged = super::shader::with_group_merge(4, || lowered(&native, &p, &HashSet::new())).expect("lower merged");
    let word = merged
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_GROUP_MERGE))
        .copied()
        .expect("the merged program asks for its word");
    assert_eq!(word.dword, 4);
    assert!(!plain.user_data.iter().any(|u| u.root == RootType::Other(super::USER_GROUP_MERGE)));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut merged.dxil.clone()).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else { return };
    let (Ok((root_p, pso_p)), Ok((root_m, pso_m))) = (host.compute_pipeline(&plain), host.compute_pipeline(&merged)) else {
        return;
    };
    let run = |root, pso, constants: Vec<u32>, groups: u32, words: u32| {
        host.dispatch(root, pso, &Dispatch { roots: vec![(0, Root::Constants(constants))], views: &[View::RawUav(words)], samplers: &[], groups: [groups, 1, 1] })
            .expect("dispatch")
            .remove(0)
    };
    for groups in [1u32, 2, 3, 4, 5, 7, 8, 9] {
        let words = 9 * 32;
        let expected = run(&root_p, &pso_p, vec![0; plain.user_data_dwords() as usize], groups, words);
        assert!((0..groups * 32).all(|i| expected[i as usize] == i + 1), "the plain program, {groups} groups");
        // Four console groups a host group.
        let mut c = vec![0; merged.user_data_dwords() as usize];
        c[word.index as usize] = groups | 4 << 24;
        let got = run(&root_m, &pso_m, c, groups.div_ceil(4), words);
        assert_eq!(got, expected, "{groups} console groups, four a host group");
        // One a host group, no limit (an indirect dispatch's word).
        let mut c = vec![0; merged.user_data_dwords() as usize];
        c[word.index as usize] = 0x00ff_ffff | 1 << 24;
        let got = run(&root_m, &pso_m, c, groups, words);
        assert_eq!(got, expected, "{groups} console groups, one a host group");
    }
    eprintln!("ran on the hardware device: merged groups store what plain ones do");
}

/// `VICTORY_GROUP_MERGE_DIR` (a folder of `.cdxil` containers; with `VICTORY_GROUP_MERGE` set):
/// how many of its compute programs [`super::translate`] makes merged. A measurement.
#[test]
#[ignore]
fn group_merge_census() {
    let Some(dir) = std::env::var_os("VICTORY_GROUP_MERGE_DIR") else { return };
    let (mut compute, mut merged) = (0, 0);
    let (mut attempted, mut translated, mut validated) = (0, 0, 0);
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    let mut invalid = std::collections::BTreeMap::new();
    let mut why = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let bytes = std::fs::read(e.path()).unwrap();
        attempted += 1;
        let Ok(s) = super::translate(&bytes) else { continue };
        translated += 1;
        if let Some(v) = &mut validator {
            match v.validate(&mut s.dxil.clone()) {
                Ok(()) => validated += 1,
                Err(error) => *invalid.entry(error.lines().next().unwrap_or("validation error").to_owned()).or_insert(0) += 1,
            }
        }
        if s.stage != HwStage::Cs || std::env::var_os("VICTORY_GROUP_MERGE").is_none() {
            continue;
        }
        compute += 1;
        if s.user_data.iter().any(|u| u.root == RootType::Other(super::USER_GROUP_MERGE)) {
            merged += 1;
        } else {
            let g = s.group;
            *why.entry(format!("threads {:?} lds {} barrier {}", g.threads, g.lds, g.barrier)).or_insert(0) += 1;
        }
    }
    eprintln!("containers attempted {attempted}, translated {translated}, validated {validated}");
    for (error, count) in invalid { eprintln!("validation failures {count}: {error}"); }
    eprintln!("compute {compute}, merged {merged}");
    let l: Vec<u64> = super::lower::LEGACY_CENSUS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    eprintln!("legacy products: same {} | constant {} | zero {} | both bounded {} | one bounded {} | neither {}", l[0], l[1], l[2], l[3], l[4], l[5]);
    eprintln!("range products [plain, check a, check b, abs, unchanged]: {:?}", super::bitcode::range::census());
    eprintln!("plain proofs [square, nonzero, nonnegative]: {:?}", super::bitcode::range::plain_census());
    for (k, v) in why {
        eprintln!("  not merged: {v} x {k}");
    }
}
