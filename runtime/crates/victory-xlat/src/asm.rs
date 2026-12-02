//! Machine words of the few console instructions the tests and tools build programs from
//! (encodings as in AMD's public RDNA ISA reference), and the synthetic compute program
//! around them: four root constants in `s0..s3` (copied to `v1..v4`), the thread's number
//! in `v0`, a raw view at heap index 0 behind the table in `s4`.

use victory_shader::native::{ComputeIo, StageIo, UsedResource};
use victory_shader::{HwStage, NativeProgram, ResourceType, RootParam, RootType};

pub const S_ENDPGM: u32 = 0xBF81_0000;

/// An operand: an SGPR.
pub const fn s(n: u8) -> u16 {
    n as u16
}

/// An operand: a VGPR.
pub const fn v(n: u8) -> u16 {
    256 + n as u16
}

/// An operand: the inline integer 0..=64.
pub const fn k(n: u8) -> u16 {
    128 + n as u16
}

pub const VCC: u8 = 106;
/// The operand of a 32-bit literal in the next word.
pub const LIT: u16 = 255;

pub const fn sop1(op: u8, sdst: u8, src0: u16) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | src0 as u32
}

pub const fn sop2(op: u8, sdst: u8, src0: u16, src1: u16) -> u32 {
    0x8000_0000 | (op as u32 & 0x7F) << 23 | (sdst as u32 & 0x7F) << 16 | (src1 as u32 & 0xFF) << 8 | (src0 as u32 & 0xFF)
}

pub const fn sopc(op: u8, src0: u16, src1: u16) -> u32 {
    0xBF00_0000 | (op as u32) << 16 | (src1 as u32 & 0xFF) << 8 | (src0 as u32 & 0xFF)
}

/// A branch (`op`) over `skip` words from the next instruction.
pub const fn sopp(op: u8, skip: i16) -> u32 {
    0xBF80_0000 | (op as u32) << 16 | (skip as u16 as u32)
}

pub const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// `op vdst, src0, vsrc1`.
pub const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// `op vcc, src0, vsrc1` (the result goes to VCC, and to EXEC for the `cmpx` forms).
pub const fn vopc(op: u16, src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | (op as u32 & 0xFF) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

pub const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

pub const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
}

/// `buffer_store_dword vdata, s[srsrc:srsrc+3], offset` (no index, no offset register).
pub const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF), 0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8]
}

/// `buffer_load_dword vdata, s[srsrc:srsrc+3], offset`.
pub const fn buffer_load_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [0x38 << 26 | 0x0C << 18 | (byte_off as u32 & 0xFFF), 0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8]
}

/// The program: `body` leaves its result in `v0`, which goes to dword 0 of the view.
pub fn program(body: &[u32], threads: u32) -> NativeProgram {
    let mut words = vec![sop1(0x03, 5, k(0))];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, s(i)));
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);
    let param = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![param(RootType::Constants, 4, 0, 0), param(RootType::Table, 1, 4, 1)],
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [threads, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}
