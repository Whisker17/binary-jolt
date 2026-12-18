use super::{OpeningElement, STEPS};

// Every subspace polynomial is linear over F2. Four position bits index a
// precomputed sum of their four basis images.
static COORDINATES: [[[u128; 16]; 8]; 32] = tables();

const fn multiply(mut left: OpeningElement, mut right: u128) -> u128 {
    let mut value = 0;
    while right != 0 {
        if right & 1 != 0 {
            value ^= left.to_raw();
        }
        left = left.mul_x();
        right >>= 1;
    }
    value
}

#[expect(
    clippy::indexing_slicing,
    reason = "the compile-time loops use the fixed 32-bit basis and four-bit digits"
)]
const fn tables() -> [[[u128; 16]; 8]; 32] {
    #[expect(
        clippy::large_stack_arrays,
        reason = "this array is built only during static initialization"
    )]
    let mut out = [[[0; 16]; 8]; 32];
    let mut basis = [0; 32];
    let mut bit = 0;
    while bit < 32 {
        basis[bit] = 1 << bit;
        bit += 1;
    }
    let mut level = 0;
    while level < 32 {
        let mut digit = level / 4;
        while digit < 8 {
            let mut value = 1usize;
            while value < 16 {
                let bit = value.trailing_zeros() as usize;
                out[level][digit][value] =
                    out[level][digit][value & (value - 1)] ^ basis[digit * 4 + bit];
                value += 1;
            }
            digit += 1;
        }
        if level < 31 {
            basis[level] = 0;
            basis[level + 1] = 1;
            let mut bit = level + 2;
            while bit < 32 {
                let x = OpeningElement::from_raw(basis[bit]);
                let squared = multiply(x, basis[bit]);
                basis[bit] = multiply(OpeningElement::from_raw(STEPS[level]), squared ^ basis[bit]);
                bit += 1;
            }
        }
        level += 1;
    }
    out
}

/// One novel-basis coordinate at a Boolean domain position.
pub(in crate::whir) fn domain_coordinate(level: usize, position: u32) -> Option<OpeningElement> {
    let digits = COORDINATES.get(level)?.get(level / 4..)?;
    let mut position = position >> (4 * (level / 4));
    let mut result = 0;
    for digit in digits {
        if position == 0 {
            break;
        }
        result ^= digit.get((position & 15) as usize)?;
        position >>= 4;
    }
    Some(OpeningElement::from_raw(result))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "all tested levels and positions fit the domain"
)]
mod tests {
    use super::{domain_coordinate, OpeningElement};
    use crate::whir::code::DomainTable;

    // keep: (c) optimized coordinates match the domain table at all levels
    #[test]
    fn domain_coordinates_match_the_novel_basis() {
        let table = DomainTable::<OpeningElement>::new(32, 32).unwrap();
        for level in 0..32 {
            for x in (0..32)
                .map(|bit| 1u32 << bit)
                .chain([0, u32::MAX, 0x56fd_3210, 0xc491_ea87])
            {
                assert_eq!(domain_coordinate(level, x).unwrap(), table.w_hat(level, x));
            }
        }
    }
}
