//! Dependency-free workload algorithms shared by the bare-metal guests and native output checks.

pub const SORT_LEN: usize = 16_384;
pub const SORT_BATCH_LEN: usize = 1_024;

const SHA256_INITIAL: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];
const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(block: &mut [u32; 64]) -> [u32; 8] {
    let mut index = 16;
    while index < 64 {
        // SAFETY: index ranges over 16..64, so all four earlier schedule indices are in bounds.
        unsafe {
            let x = *block.get_unchecked(index - 15);
            let y = *block.get_unchecked(index - 2);
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            *block.get_unchecked_mut(index) = block
                .get_unchecked(index - 16)
                .wrapping_add(s0)
                .wrapping_add(*block.get_unchecked(index - 7))
                .wrapping_add(s1);
        }
        index += 1;
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = SHA256_INITIAL;
    index = 0;
    while index < 64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let choose = (e & f) ^ (!e & g);
        // SAFETY: the loop guard bounds both 64-entry tables.
        let first = unsafe {
            h.wrapping_add(s1)
                .wrapping_add(choose)
                .wrapping_add(*SHA256_K.get_unchecked(index))
                .wrapping_add(*block.get_unchecked(index))
        };
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let majority = (a & b) ^ (a & c) ^ (b & c);
        let second = s0.wrapping_add(majority);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(first);
        d = c;
        c = b;
        b = a;
        a = first.wrapping_add(second);
        index += 1;
    }
    [
        a.wrapping_add(SHA256_INITIAL[0]),
        b.wrapping_add(SHA256_INITIAL[1]),
        c.wrapping_add(SHA256_INITIAL[2]),
        d.wrapping_add(SHA256_INITIAL[3]),
        e.wrapping_add(SHA256_INITIAL[4]),
        f.wrapping_add(SHA256_INITIAL[5]),
        g.wrapping_add(SHA256_INITIAL[6]),
        h.wrapping_add(SHA256_INITIAL[7]),
    ]
}

/// SHA-256 chain over 32-byte messages. The initial message repeats seed.to_le_bytes() four times.
/// Four returned little-endian words are the digest's ordinary byte order.
#[inline(never)]
pub fn sha256_chain(iterations: u64, seed: u64) -> [u64; 4] {
    let low = (seed as u32).swap_bytes();
    let high = ((seed >> 32) as u32).swap_bytes();
    let mut message = [low, high, low, high, low, high, low, high];
    let mut iteration = 0;
    while iteration < iterations {
        let mut block = [0_u32; 64];
        let mut index = 0;
        while index < 8 {
            // SAFETY: index is bounded by the eight message words and the larger schedule.
            unsafe {
                *block.get_unchecked_mut(index) = *message.get_unchecked(index);
            }
            index += 1;
        }
        block[8] = 0x8000_0000;
        block[15] = 256;
        message = sha256_compress(&mut block);
        iteration += 1;
    }
    [
        u64::from(message[0].swap_bytes()) | (u64::from(message[1].swap_bytes()) << 32),
        u64::from(message[2].swap_bytes()) | (u64::from(message[3].swap_bytes()) << 32),
        u64::from(message[4].swap_bytes()) | (u64::from(message[5].swap_bytes()) << 32),
        u64::from(message[6].swap_bytes()) | (u64::from(message[7].swap_bytes()) << 32),
    ]
}

const KECCAK_ROUND_CONSTANTS: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];
const KECCAK_ROTATIONS: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const KECCAK_PERMUTATION: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// The 24-round Keccak-f[1600] permutation, using lane index x + 5*y.
#[inline(never)]
pub fn keccak_f1600(state: &mut [u64; 25]) {
    let mut round = 0;
    while round < 24 {
        let mut columns = [0_u64; 5];
        let mut x = 0;
        while x < 5 {
            // SAFETY: x is in 0..5; all five column offsets are below 25.
            unsafe {
                *columns.get_unchecked_mut(x) = *state.get_unchecked(x)
                    ^ *state.get_unchecked(x + 5)
                    ^ *state.get_unchecked(x + 10)
                    ^ *state.get_unchecked(x + 15)
                    ^ *state.get_unchecked(x + 20);
            }
            x += 1;
        }
        x = 0;
        while x < 5 {
            let previous = if x == 0 { 4 } else { x - 1 };
            let next = if x == 4 { 0 } else { x + 1 };
            // SAFETY: previous/next are explicitly wrapped into 0..5; x offsets stay below 25.
            unsafe {
                let delta =
                    *columns.get_unchecked(previous) ^ columns.get_unchecked(next).rotate_left(1);
                *state.get_unchecked_mut(x) ^= delta;
                *state.get_unchecked_mut(x + 5) ^= delta;
                *state.get_unchecked_mut(x + 10) ^= delta;
                *state.get_unchecked_mut(x + 15) ^= delta;
                *state.get_unchecked_mut(x + 20) ^= delta;
            }
            x += 1;
        }
        let mut carried = state[1];
        let mut index = 0;
        while index < 24 {
            // SAFETY: both 24-entry tables are bounded by index, and every permutation entry is in 0..25.
            unsafe {
                let target = *KECCAK_PERMUTATION.get_unchecked(index);
                let next = *state.get_unchecked(target);
                *state.get_unchecked_mut(target) =
                    carried.rotate_left(*KECCAK_ROTATIONS.get_unchecked(index));
                carried = next;
            }
            index += 1;
        }
        let mut base = 0;
        while base < 25 {
            let mut row = [0_u64; 5];
            x = 0;
            while x < 5 {
                // SAFETY: base is one of 0,5,10,15,20, and x is in 0..5.
                unsafe {
                    *row.get_unchecked_mut(x) = *state.get_unchecked(base + x);
                }
                x += 1;
            }
            x = 0;
            while x < 5 {
                let next = if x == 4 { 0 } else { x + 1 };
                let after = if x >= 3 { x - 3 } else { x + 2 };
                // SAFETY: next/after are in 0..5, and base+x is below 25.
                unsafe {
                    *state.get_unchecked_mut(base + x) = *row.get_unchecked(x)
                        ^ (!*row.get_unchecked(next) & *row.get_unchecked(after));
                }
                x += 1;
            }
            base += 5;
        }
        // SAFETY: round is bounded by the 24-entry round-constant table.
        state[0] ^= unsafe { *KECCAK_ROUND_CONSTANTS.get_unchecked(round) };
        round += 1;
    }
}

/// Iterated Keccak-f[1600], starting from all-zero lanes except lane zero containing seed.
#[inline(never)]
pub fn keccak_chain(iterations: u64, seed: u64) -> [u64; 4] {
    let mut state = [0_u64; 25];
    state[0] = seed;
    let mut iteration = 0;
    while iteration < iterations {
        keccak_f1600(&mut state);
        iteration += 1;
    }
    [state[0], state[1], state[2], state[3]]
}

fn merge_pass(source: &[u64], destination: &mut [u64], length: usize, width: usize) {
    let mut base = 0;
    while base < length {
        let middle = core::cmp::min(base + width, length);
        let end = core::cmp::min(middle + width, length);
        let (mut left, mut right, mut output) = (base, middle, base);
        while left < middle && right < end {
            // SAFETY: both input cursors are bounded by length; output is below end <= length.
            unsafe {
                if *source.get_unchecked(left) <= *source.get_unchecked(right) {
                    *destination.get_unchecked_mut(output) = *source.get_unchecked(left);
                    left += 1;
                } else {
                    *destination.get_unchecked_mut(output) = *source.get_unchecked(right);
                    right += 1;
                }
            }
            output += 1;
        }
        while left < middle {
            // SAFETY: the remaining left run and its output suffix stay below end <= length.
            unsafe {
                *destination.get_unchecked_mut(output) = *source.get_unchecked(left);
            }
            left += 1;
            output += 1;
        }
        while right < end {
            // SAFETY: the remaining right run and its output suffix stay below end <= length.
            unsafe {
                *destination.get_unchecked_mut(output) = *source.get_unchecked(right);
            }
            right += 1;
            output += 1;
        }
        base = end;
    }
}

/// Bottom-up merge sort over the common prefix of the two slices.
/// Returns true when the sorted result resides in scratch, false when it resides in values.
pub fn sort(values: &mut [u64], scratch: &mut [u64]) -> bool {
    let length = core::cmp::min(values.len(), scratch.len());
    let mut width = 1;
    let mut in_scratch = false;
    while width < length {
        if in_scratch {
            merge_pass(scratch, values, length, width);
        } else {
            merge_pass(values, scratch, length, width);
        }
        in_scratch = !in_scratch;
        if width > length / 2 {
            break;
        }
        width <<= 1;
    }
    in_scratch
}

/// Sorts a seeded 1024-key batch per iteration, rotating through sixteen batches in the supplied arrays.
/// Output commits to ordered values in every batch, while the working set spans 256 KiB at SORT_LEN.
#[inline(never)]
pub fn merge_sort(iterations: u64, seed: u64, values: &mut [u64], scratch: &mut [u64]) -> [u64; 4] {
    let available = core::cmp::min(values.len(), scratch.len());
    let length = core::cmp::min(available, SORT_BATCH_LEN);
    let values_pointer = values.as_mut_ptr();
    let scratch_pointer = scratch.as_mut_ptr();
    let mut result = [0_u64; 4];
    let mut iteration = 0;
    while iteration < iterations {
        let candidate = ((iteration as usize) & 15) << 10;
        let base = if candidate <= available - length {
            candidate
        } else {
            0
        };
        // SAFETY: base+length is bounded by both original slices, which are disjoint mutable inputs.
        let (values, scratch) = unsafe {
            (
                core::slice::from_raw_parts_mut(values_pointer.add(base), length),
                core::slice::from_raw_parts_mut(scratch_pointer.add(base), length),
            )
        };
        let mut state = seed ^ iteration.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut index = 0;
        while index < length {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // SAFETY: index is bounded by length, which is no greater than values.len().
            unsafe {
                *values.get_unchecked_mut(index) = state;
            }
            index += 1;
        }
        let in_scratch = sort(values, scratch);
        let ordered: &[u64] = if in_scratch { scratch } else { values };
        index = 0;
        while index < length {
            // SAFETY: both arrays cover length entries, independently of which holds the result.
            let value = unsafe { *ordered.get_unchecked(index) };
            result[0] = result[0].wrapping_add(value.rotate_left((index & 63) as u32));
            result[1] ^= value.rotate_left((iteration & 63) as u32);
            result[2] = result[2].wrapping_add(value);
            if index == 0 || index + 1 == length {
                result[3] ^= value;
            }
            index += 1;
        }
        iteration += 1;
    }
    result
}
