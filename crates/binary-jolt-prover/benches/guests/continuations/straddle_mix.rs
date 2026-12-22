//! Misaligned load/store + RV64M workload for Zicclsm continuation benchmarks.
//!
//! On `riscv64` without `+unaligned-scalar-mem`, LLVM lowers `read_unaligned`
//! and `write_unaligned` to byte accesses, producing zero straddles. Inline
//! assembly emits real `ld`/`lwu`/`lhu` and `sd`/`sw`/`sh` at offsets that
//! cross an eight-byte boundary in an 8-byte-aligned 64-byte scratch buffer,
//! mixed with variable `mul` and `mulhu` instructions.

use core::hint::black_box;

#[repr(C, align(8))]
struct Scratch([u8; 64]);

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
mod raw {
    use core::arch::asm;

    #[inline(always)]
    pub(super) unsafe fn load_u64(ptr: *const u8) -> u64 {
        let value: u64;
        // SAFETY: `ptr` lies within the 64-byte scratch buffer and Zicclsm admits
        // misaligned scalar doubleword loads.
        unsafe {
            asm!(
                "ld {out}, 0({ptr})",
                ptr = in(reg) ptr,
                out = lateout(reg) value,
                options(readonly, nostack),
            );
        }
        value
    }

    #[inline(always)]
    pub(super) unsafe fn load_u32(ptr: *const u8) -> u32 {
        let value: u64;
        // SAFETY: `ptr` lies within the 64-byte scratch buffer and Zicclsm admits
        // misaligned scalar word loads.
        unsafe {
            asm!(
                "lwu {out}, 0({ptr})",
                ptr = in(reg) ptr,
                out = lateout(reg) value,
                options(readonly, nostack),
            );
        }
        value as u32
    }

    #[inline(always)]
    pub(super) unsafe fn load_u16(ptr: *const u8) -> u16 {
        let value: u64;
        // SAFETY: `ptr` lies within the 64-byte scratch buffer and Zicclsm admits
        // misaligned scalar halfword loads.
        unsafe {
            asm!(
                "lhu {out}, 0({ptr})",
                ptr = in(reg) ptr,
                out = lateout(reg) value,
                options(readonly, nostack),
            );
        }
        value as u16
    }

    #[inline(always)]
    pub(super) unsafe fn store_u64(ptr: *mut u8, value: u64) {
        // SAFETY: `ptr` lies within the 64-byte scratch buffer and Zicclsm admits
        // misaligned scalar doubleword stores.
        unsafe {
            asm!(
                "sd {val}, 0({ptr})",
                ptr = in(reg) ptr,
                val = in(reg) value,
                options(nostack),
            );
        }
    }

    #[inline(always)]
    pub(super) unsafe fn store_u32(ptr: *mut u8, value: u32) {
        // SAFETY: `ptr` lies within the 64-byte scratch buffer and Zicclsm admits
        // misaligned scalar word stores.
        unsafe {
            asm!(
                "sw {val}, 0({ptr})",
                ptr = in(reg) ptr,
                val = in(reg) u64::from(value),
                options(nostack),
            );
        }
    }

    #[inline(always)]
    pub(super) unsafe fn store_u16(ptr: *mut u8, value: u16) {
        // SAFETY: `ptr` lies within the 64-byte scratch buffer and Zicclsm admits
        // misaligned scalar halfword stores.
        unsafe {
            asm!(
                "sh {val}, 0({ptr})",
                ptr = in(reg) ptr,
                val = in(reg) u64::from(value),
                options(nostack),
            );
        }
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
mod raw {
    #[inline(always)]
    pub(super) unsafe fn load_u64(ptr: *const u8) -> u64 {
        // SAFETY: `ptr` points to 8 initialized bytes inside `Scratch`.
        u64::from_le_bytes(unsafe { ptr.cast::<[u8; 8]>().read() })
    }

    #[inline(always)]
    pub(super) unsafe fn load_u32(ptr: *const u8) -> u32 {
        // SAFETY: `ptr` points to 4 initialized bytes inside `Scratch`.
        u32::from_le_bytes(unsafe { ptr.cast::<[u8; 4]>().read() })
    }

    #[inline(always)]
    pub(super) unsafe fn load_u16(ptr: *const u8) -> u16 {
        // SAFETY: `ptr` points to 2 initialized bytes inside `Scratch`.
        u16::from_le_bytes(unsafe { ptr.cast::<[u8; 2]>().read() })
    }

    #[inline(always)]
    pub(super) unsafe fn store_u64(ptr: *mut u8, value: u64) {
        // SAFETY: `ptr` points to 8 writable bytes inside `Scratch`.
        unsafe {
            ptr.cast::<[u8; 8]>().write(value.to_le_bytes());
        }
    }

    #[inline(always)]
    pub(super) unsafe fn store_u32(ptr: *mut u8, value: u32) {
        // SAFETY: `ptr` points to 4 writable bytes inside `Scratch`.
        unsafe {
            ptr.cast::<[u8; 4]>().write(value.to_le_bytes());
        }
    }

    #[inline(always)]
    pub(super) unsafe fn store_u16(ptr: *mut u8, value: u16) {
        // SAFETY: `ptr` points to 2 writable bytes inside `Scratch`.
        unsafe {
            ptr.cast::<[u8; 2]>().write(value.to_le_bytes());
        }
    }
}

pub fn straddle_mix(count: u64, seed: u64) -> [u64; 4] {
    let seed = black_box(seed);
    let count = black_box(count);
    let mut scratch = Scratch([0u8; 64]);
    let (chunks, _) = scratch.0.as_chunks_mut::<8>();
    for (i, chunk) in chunks.iter_mut().enumerate() {
        let word = mix64(seed.wrapping_add(i as u64).wrapping_add(1));
        *chunk = word.to_le_bytes();
    }
    let base = scratch.0.as_mut_ptr();
    let mut acc = mix64(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut prod = mix64(seed.wrapping_add(0x517c_c1b7_2722_0a95)) | 1;
    let mut off8: usize = 1;
    let mut off4: usize = 5;
    for i in 0..count {
        let lane_a = ((i as usize) & 3) * 16;
        let lane_b = (((i as usize) + 1) & 3) * 16;
        let lane_c = (((i as usize) + 2) & 3) * 16;
        // SAFETY: `scratch` is 8-byte aligned and 64 bytes long; lanes are in {0, 16, 32, 48},
        // `off8` in 1..=7 (end <= 63), `off4` in 5..=7 (end <= 59), and halfword offset 7
        // ends at <= 57.
        let (a, b, c) = unsafe {
            (
                raw::load_u64(base.add(lane_a + off8)),
                raw::load_u32(base.add(lane_b + off4)),
                raw::load_u16(base.add(lane_c + 7)),
            )
        };
        acc = acc.wrapping_add(a).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        acc ^= u64::from(b).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let hi = ((u128::from(acc) * u128::from(prod)) >> 64) as u64;
        prod = prod.wrapping_mul(acc | 1).wrapping_add(hi);
        acc = acc.rotate_left(17).wrapping_add(u64::from(c) ^ hi);
        // SAFETY: same in-bounds offsets into `&mut scratch.0` as the loads above.
        unsafe {
            raw::store_u64(base.add(lane_b + off8), acc);
            raw::store_u32(base.add(lane_c + off4), prod as u32);
            raw::store_u16(base.add(lane_a + 7), (acc ^ prod) as u16);
        }
        off8 = if off8 == 7 { 1 } else { off8 + 1 };
        off4 = if off4 == 7 { 5 } else { off4 + 1 };
    }
    let tail: [u64; 4] = core::array::from_fn(|i| {
        let lo = u64::from_le_bytes(core::array::from_fn(|j| scratch.0[i * 16 + j]));
        let hi = u64::from_le_bytes(core::array::from_fn(|j| scratch.0[i * 16 + 8 + j]));
        lo ^ hi.rotate_left(13)
    });
    black_box([
        acc ^ tail[0],
        prod ^ tail[1],
        count ^ tail[2],
        seed ^ tail[3],
    ])
}
