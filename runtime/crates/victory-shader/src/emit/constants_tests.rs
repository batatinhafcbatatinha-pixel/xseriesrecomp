//! Constant buffers behind root views read two ways (`constants_raw`): as a
//! root CBV through 16-byte rows, or as a root SRV of raw dwords
//! (`VICTORY_PORT_CONSTANTS_RAW`). The same program must read the same
//! dword either way: lowered, run on the host GPU and WARP.

use windows::Win32::Graphics::Direct3D12::*;

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, TEST_CONSTANTS_RAW, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// A wave32 compute program of one thread: the table of views at s0 (its
/// raw UAV at the third entry), the root constant buffer's address at
/// s[1:2] (root slot 1). It reads `s_buffer_load_dword s8, s[4:7], <byte>`
/// through a descriptor built around that address and stores the dword.
fn program(byte: u32, in_register: bool) -> Vec<u32> {
    let mut code = vec![
        0xBE8A_0300, // s_mov_b32 s10, s0
        0xBE8B_0380, // s_mov_b32 s11, 0
        0xF408_0505, // s_load_dwordx4 s[20:23], s[10:11], 64
        0xFA00_0040,
        0xBE84_0301, // s_mov_b32 s4, s1
        0xBE85_0302, // s_mov_b32 s5, s2
        0xBE86_03C1, // s_mov_b32 s6, -1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xBE89_03FF, // s_mov_b32 s9, byte (a literal)
        byte,
    ];
    // The byte as the instruction's own offset, or in s9 (the `soffset`).
    code.extend(if in_register {
        [0xF420_0202, 9 << 25]
    } else {
        [0xF420_0202, 0xFA00_0000 | byte]
    });
    code.extend([
        0x7E08_0208, // v_mov_b32 v4, s8
        0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
        0x8005_0400,
        0xBF81_0000, // s_endpgm
    ]);
    code
}

fn build(byte: u32, in_register: bool) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 1,
                slot: 1,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 16,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 1,
                slot: 1,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [1, 1, 1],
        }),
        code: program(byte, in_register).iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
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
        root_indexed_views: Vec::new(),
        wave_pairs: false,
        wave_form: String::new(),
        group: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

/// The dword the program stored, per device that ran.
fn stored(shader: &HostShader, srv: bool, constants: &[u32]) -> Vec<(&'static str, u32)> {
    let samplers = [D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    }];
    let filler = [0u32; 4];
    let views = [
        View::Buffer { data: &filler, stride: Stride::Raw },
        View::Buffer { data: &filler, stride: Stride::Raw },
        View::RawUav(4),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let words = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![
                        (0, Root::Constants(ud)),
                        (1, Root::View { srv, data: constants.to_vec() }),
                    ],
                    views: &views,
                    samplers: &samplers,
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        out.push((label, words[0][0]));
    }
    out
}

/// `cb0[3].y` (byte 52) and a dword of a later row, a constant offset, read
/// as the console's scalar buffer load does: both ways give the dword at
/// that byte of the buffer.
#[test]
fn a_root_constant_dword_is_the_same_read_as_a_cbv_row_or_as_raw_bytes() {
    let constants: Vec<u32> = (0..64).map(|i| 0x1000 + i).collect();
    for byte in [0u32, 4, 52, 60, 64, 100, 252] {
        for (raw, in_register) in [(false, false), (true, false), (false, true), (true, true)] {
            TEST_CONSTANTS_RAW.with(|f| f.set(Some(raw)));
            let shader = build(byte, in_register);
            TEST_CONSTANTS_RAW.with(|f| f.set(None));
            assert_eq!(shader.raw_constants.is_empty(), !raw, "byte {byte} raw {raw} register {in_register}");
            assert_eq!(shader.root_srvs.is_empty(), !raw, "byte {byte} raw {raw} register {in_register}");
            assert_eq!(shader.root_cbvs.is_empty(), raw, "byte {byte} raw {raw} register {in_register}");
            for (label, got) in stored(&shader, raw, &constants) {
                assert_eq!(got, constants[(byte / 4) as usize], "{label}: byte {byte} raw {raw} register {in_register}");
            }
        }
    }
}
