//! Compiled integer workloads shared with native output verification.

#[path = "../algorithms.rs"]
#[expect(
    dead_code,
    reason = "only the existing SHA-256 control is used by this guest family"
)]
mod baseline;
pub fn sha256_chain(iterations: u64, seed: u64) -> [u64; 4] {
    baseline::sha256_chain(iterations, seed)
}

/// Dispatch a named workload for host-side output verification.
pub fn run(name: &str, iterations: u64, seed: u64) -> Option<[u64; 4]> {
    Some(match name {
        "modmul256" => modmul256(iterations, seed),
        "matrix-mul" => matrix_mul(iterations, seed),
        "hash-probe" => hash_probe(iterations, seed),
        "base-convert" => base_convert(iterations, seed),
        "sha256-chain" => sha256_chain(iterations, seed),
        _ => return None,
    })
}

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Little-endian 256-bit multiplication modulo 2^256 - 189.
/// This prime is used as a representative four-limb arithmetic workload.
pub fn multiply_mod(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut product = [0_u64; 8];
    for i in 0..4 {
        let mut carry = 0_u128;
        for j in 0..4 {
            let sum = u128::from(a[i]) * u128::from(b[j]) + u128::from(product[i + j]) + carry;
            product[i + j] = sum as u64;
            carry = sum >> 64;
        }
        product[i + 4] = carry as u64;
    }
    let mut result = [0_u64; 4];
    let mut carry = 0_u128;
    for i in 0..4 {
        let sum = u128::from(product[i]) + u128::from(product[i + 4]) * 189 + carry;
        result[i] = sum as u64;
        carry = sum >> 64;
    }
    // 2^256 = 189 modulo p. The first fold leaves at most 189 above bit 255.
    while carry != 0 {
        carry *= 189;
        for word in &mut result {
            let sum = u128::from(*word) + carry;
            *word = sum as u64;
            carry = sum >> 64;
        }
    }
    let low_modulus = u64::MAX - 188;
    if result[1..].iter().all(|word| *word == u64::MAX) && result[0] >= low_modulus {
        result[0] -= low_modulus;
        result[1] = 0;
        result[2] = 0;
        result[3] = 0;
    }
    result
}

/// Repeated 256-bit modular products, feeding each result into the next product.
#[inline(never)]
pub fn modmul256(iterations: u64, seed: u64) -> [u64; 4] {
    let mut state = seed ^ 0x6a09_e667_f3bc_c909;
    let mut value = [
        next(&mut state),
        next(&mut state),
        next(&mut state),
        next(&mut state),
    ];
    for _ in 0..iterations {
        let operand = [
            next(&mut state),
            next(&mut state),
            next(&mut state),
            next(&mut state),
        ];
        value = multiply_mod(value, operand);
    }
    value
}

/// Dense 8x8 integer matrix products with signed 32-bit inputs and wrapping i64 accumulation.
/// Every result entry contributes to the four output checksums.
#[inline(never)]
pub fn matrix_mul(iterations: u64, seed: u64) -> [u64; 4] {
    let mut state = seed ^ 0xbb67_ae85_84ca_a73b;
    let mut output = [0_u64; 4];
    for _ in 0..iterations {
        let mut a = [0_i64; 64];
        let mut b = [0_i64; 64];
        for i in 0..64 {
            a[i] = next(&mut state) as i32 as i64;
            b[i] = next(&mut state) as i32 as i64;
        }
        for row in 0..8 {
            for column in 0..8 {
                let mut value = 0_i64;
                for inner in 0..8 {
                    value =
                        value.wrapping_add(a[row * 8 + inner].wrapping_mul(b[inner * 8 + column]));
                }
                let index = row * 8 + column;
                output[index & 3] =
                    output[index & 3].wrapping_add((value as u64).rotate_left(index as u32));
            }
        }
        state ^= output[0];
    }
    output
}

fn hash(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Build a half-full 128-slot linear-probing map, then look up its 64 keys each iteration.
#[inline(never)]
pub fn hash_probe(iterations: u64, seed: u64) -> [u64; 4] {
    let mut state = seed ^ 0x3c6e_f372_fe94_f82b;
    let mut output = [0_u64; 4];
    for _ in 0..iterations {
        let mut keys = [0_u64; 128];
        let mut occupied = [false; 128];
        let mut queries = [0_u64; 64];
        for query in &mut queries {
            let key = next(&mut state);
            *query = key;
            let mut slot = hash(key) as usize & 127;
            while occupied[slot] && keys[slot] != key {
                slot = (slot + 1) & 127;
                output[1] += 1;
            }
            occupied[slot] = true;
            keys[slot] = key;
        }
        for key in queries {
            let mut slot = hash(key) as usize & 127;
            while occupied[slot] && keys[slot] != key {
                slot = (slot + 1) & 127;
                output[2] += 1;
            }
            if occupied[slot] {
                output[0] ^= key.rotate_left(slot as u32);
                output[3] = output[3].wrapping_add(key);
            }
        }
    }
    output
}

/// Format sixteen signed integers per iteration in input-dependent radices from 2 through 36.
/// The checksum consumes the ordinary, most-significant-digit-first ASCII representation.
#[inline(never)]
pub fn base_convert(iterations: u64, seed: u64) -> [u64; 4] {
    let mut state = seed ^ 0xa54f_f53a_5f1d_36f1;
    let mut output = [0_u64; 4];
    for _ in 0..iterations {
        for _ in 0..16 {
            let mut value = next(&mut state) as i64;
            let radix = (next(&mut state) % 35 + 2) as i64;
            let mut digits = [0_u8; 65];
            let mut length = 0;
            let negative = value < 0;
            loop {
                // The signed remainder is at most 35 in magnitude, including for i64::MIN.
                let remainder = (value % radix).unsigned_abs() as u8;
                // SAFETY: an i64 needs at most 64 digits in any radix >= 2.
                unsafe {
                    *digits.get_unchecked_mut(length) = if remainder < 10 {
                        b'0' + remainder
                    } else {
                        b'a' + remainder - 10
                    };
                }
                length += 1;
                value /= radix;
                if value == 0 {
                    break;
                }
            }
            if negative {
                // SAFETY: at most 64 digits leave one slot for the sign.
                unsafe {
                    *digits.get_unchecked_mut(length) = b'-';
                }
                length += 1;
            }
            output[1] += length as u64;
            output[2] += u64::from(negative);
            output[3] = output[3].wrapping_add(radix as u64);
            while length != 0 {
                length -= 1;
                // SAFETY: length decreases through the initialized prefix of at most 65 bytes.
                output[0] =
                    output[0].rotate_left(5) ^ u64::from(unsafe { *digits.get_unchecked(length) });
            }
        }
    }
    output
}
