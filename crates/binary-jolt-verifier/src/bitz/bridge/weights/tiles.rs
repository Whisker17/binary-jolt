//! Multilinear extensions of public weights on aligned record tiles.

use crate::bitz::bridge::failure;
use crate::points::{eq, eq_index, equality_table, PointsError};
use binary_jolt_arith::family::dyadic_tiles::DyadicTile;
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;

/// Evaluates the extension at `rho` of `tile`'s intersection with an
/// aligned window in the tile's class. For each window offset `x` in the
/// intersection, the mapped global row `i` contributes
/// `eq(rho, i) * folded_table[x mod 2^l] * eq(high_point, x >> l)`.
/// Here `l = log2(folded_table.len())`, the table is already folded over
/// the word bits, and the window has `2^(l + high_point.len())` rows.
///
/// Both `high_point` and `rho` use low-variable-first order. Before checking
/// for overlap, this function requires tile starts aligned to the tile's
/// length, which must fit in `usize`, a nonempty `folded_table` with a
/// power-of-two length, a window start aligned to its size, and a tile that
/// fits in the global record space of `rho`. Both the window size and the
/// global record count `2^rho.len()` must fit in `usize`.
///
/// A disjoint window contributes zero. In a nonempty intersection of size
/// `2^r`, the shared high coordinates contract by the characteristic-2
/// identity `Σ_x eq(a, x) eq(b, x) = eq(a, b)` over Boolean `x`.
/// The fixed high suffix of `high_point` starts at `max(r, l) - l`.
pub fn tensor_intersection<Id>(
    tile: &DyadicTile<Id>,
    window_start: usize,
    folded_table: &[F128],
    high_point: &[F128],
    rho: &[F128],
) -> Result<F128, VerifierError> {
    let (local_start, tile_start, log_len) = tile_coordinates(tile)?;
    check_global_tile(tile_start, log_len, rho.len())?;
    if !folded_table.len().is_power_of_two() {
        return Err(failure("folded weight table length is not a power of two"));
    }
    let low_log = folded_table.len().ilog2() as usize;
    let window_log = low_log
        .checked_add(high_point.len())
        .ok_or_else(|| failure("weight window too wide"))?;
    let window_rows = row_count(window_log)?;
    check_alignment(window_start, window_rows)?;

    let start = window_start.max(local_start);
    let window_offset = start - window_start;
    let tile_offset = start - local_start;
    if window_offset >= window_rows || tile_offset >= 1 << log_len {
        return Ok(F128::zero());
    }

    // Intersecting dyadic intervals are nested. The smaller one gives all
    // the free coordinates in both the local and global row indices.
    let r = window_log.min(log_len);
    let fixed_log = r.max(low_log);
    let global_start = tile_start + tile_offset;
    let (rho_free, rho_fixed) = rho.split_at(r);
    let (rho_table, rho_shared) = rho_free.split_at(r.min(low_log));
    let (high_shared, high_fixed) = high_point.split_at(fixed_log - low_log);

    let low_start = window_offset & (folded_table.len() - 1);
    let low_end = low_start + (1 << rho_table.len());
    let low_table = folded_table
        .get(low_start..low_end)
        .ok_or_else(|| failure("tile intersection leaves the folded weight table"))?;
    let low_weights = equality_table(rho_table).map_err(points_error)?;
    let low = low_weights
        .into_iter()
        .zip(low_table)
        .map(|(weight, &value)| weight * value)
        .sum::<F128>();

    Ok(low
        * eq(rho_shared, high_shared).map_err(points_error)?
        * eq_index(high_fixed, window_offset >> fixed_log).map_err(points_error)?
        * eq_index(rho_fixed, global_start >> r).map_err(points_error)?)
}

/// Evaluates `Σ_{i < live} eq(tau, i) eq(rho, i)` in `O(m)` field
/// multiplications, where both points have `m` low-variable-first coordinates
/// and `live <= 2^m`. The record count `2^m` must fit in `usize`.
/// The empty prefix has mass zero.
///
/// For each set bit `j` of `live`, the corresponding block fixes bit `j`
/// to zero and higher bits to those of `live`. In characteristic two the free
/// low bits sum to `eq(tau[..j], rho[..j])` by
/// `Σ_x eq(a, x) eq(b, x) = eq(a, b)` over Boolean `x`. The same identity
/// gives `eq(tau, rho)` for the full cube.
pub fn weighted_prefix_mass(
    tau: &[F128],
    rho: &[F128],
    live: usize,
) -> Result<F128, VerifierError> {
    check_matching_dimensions(tau, rho)?;
    let records = row_count(rho.len())?;
    if live > records {
        return Err(failure("more live records than the record space holds"));
    }
    if live == 0 {
        return Ok(F128::zero());
    }
    if live == records {
        return eq(tau, rho).map_err(points_error);
    }

    let mut prefixes = [F128::one(); usize::BITS as usize];
    let mut prefix = F128::one();
    for ((&t, &r), entry) in tau.iter().zip(rho).zip(&mut prefixes) {
        *entry = prefix;
        prefix *= F128::one() + t + r;
    }

    let mut mass = F128::zero();
    let mut suffix = F128::one();
    let point_prefixes = tau.iter().zip(rho).zip(prefixes.iter().take(tau.len()));
    for (bit, ((&t, &r), &prefix)) in point_prefixes.enumerate().rev() {
        let zero_digit = (F128::one() + t) * (F128::one() + r);
        if (live >> bit) & 1 == 0 {
            suffix *= zero_digit;
        } else {
            mass += prefix * zero_digit * suffix;
            suffix *= t * r;
        }
    }
    Ok(mass)
}

/// Evaluates `Σ_{g <= i < g + 2^j} eq(tau, i) eq(rho, i)`, with
/// `g = global_start` aligned to `2^j` and `j = log_len`. Both points use
/// low-variable-first order and must describe the same record space, with a
/// size that fits in `usize`. The aligned interval must fit in that space.
///
/// The fixed high coordinates are the bits of `g >> j`. In characteristic
/// two, `Σ_x eq(a, x) eq(b, x) = eq(a, b)` over Boolean `x` contracts the
/// free low coordinates to `eq(tau[..j], rho[..j])`.
pub fn weighted_tile_mass(
    tau: &[F128],
    rho: &[F128],
    global_start: usize,
    log_len: usize,
) -> Result<F128, VerifierError> {
    check_matching_dimensions(tau, rho)?;
    check_alignment(global_start, row_count(log_len)?)?;
    check_global_tile(global_start, log_len, rho.len())?;
    let (tau_low, tau_high) = tau.split_at(log_len);
    let (rho_low, rho_high) = rho.split_at(log_len);
    let block = global_start >> log_len;
    Ok(eq(tau_low, rho_low).map_err(points_error)?
        * eq_index(tau_high, block).map_err(points_error)?
        * eq_index(rho_high, block).map_err(points_error)?)
}

/// The tile's class-local start, global start and log length, with both
/// starts aligned to the length.
fn tile_coordinates<Id>(tile: &DyadicTile<Id>) -> Result<(usize, usize, usize), VerifierError> {
    let narrow = |start: u64| usize::try_from(start).map_err(|_| failure("record space too wide"));
    let log_len = tile.log_size as usize;
    let rows = row_count(log_len)?;
    let (local_start, global_start) = (narrow(tile.local_start)?, narrow(tile.global_start)?);
    check_alignment(local_start, rows)?;
    check_alignment(global_start, rows)?;
    Ok((local_start, global_start, log_len))
}

fn row_count(log_len: usize) -> Result<usize, VerifierError> {
    u32::try_from(log_len)
        .ok()
        .and_then(|bits| 1_usize.checked_shl(bits))
        .ok_or_else(|| failure("record space too wide"))
}

fn check_alignment(start: usize, rows: usize) -> Result<(), VerifierError> {
    if !start.is_multiple_of(rows) {
        return Err(failure("record start is not aligned to its interval size"));
    }
    Ok(())
}

fn check_global_tile(
    start: usize,
    log_len: usize,
    log_records: usize,
) -> Result<(), VerifierError> {
    let records = row_count(log_records)?;
    if log_len > log_records || start >= records {
        return Err(failure("tile leaves the global record space"));
    }
    Ok(())
}

fn check_matching_dimensions(tau: &[F128], rho: &[F128]) -> Result<(), VerifierError> {
    if tau.len() != rho.len() {
        return Err(points_error(PointsError::Dimension {
            expected: tau.len(),
            actual: rho.len(),
        }));
    }
    Ok(())
}

fn points_error(error: PointsError) -> VerifierError {
    failure(error.to_string())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::indexing_slicing,
        clippy::unwrap_used,
        reason = "test dimensions and vertex indices are set by the test"
    )]

    use super::{tensor_intersection, weighted_prefix_mass, weighted_tile_mass, DyadicTile};
    use binary_jolt_arith::integer::MOpcode;
    use jolt_field::{One, Zero, F128};
    use shake::digest::{ExtendableOutput, Update, XofReader};
    use shake::Shake128;

    fn samples(seed: &[u8]) -> impl XofReader {
        let mut shake = Shake128::default();
        shake.update(seed);
        shake.finalize_xof()
    }

    fn sample(rng: &mut impl XofReader) -> u128 {
        let mut bytes = [0; 16];
        rng.read(&mut bytes);
        u128::from_le_bytes(bytes)
    }

    fn index(rng: &mut impl XofReader, limit: usize) -> usize {
        (sample(rng) as usize) % limit
    }

    fn point(rng: &mut impl XofReader, len: usize) -> Vec<F128> {
        (0..len).map(|_| F128::from_raw(sample(rng))).collect()
    }

    fn boolean_basis(point: &[F128], vertex: usize) -> F128 {
        point
            .iter()
            .enumerate()
            .map(|(bit, &coordinate)| {
                if vertex & (1 << bit) == 0 {
                    F128::one() + coordinate
                } else {
                    coordinate
                }
            })
            .product()
    }

    fn mul_tile(local_start: usize, global_start: usize, log_size: u32) -> DyadicTile<MOpcode> {
        DyadicTile {
            class_id: MOpcode::MUL,
            local_start: local_start as u64,
            global_start: global_start as u64,
            log_size,
        }
    }

    fn vertex_weights(point: &[F128]) -> Vec<F128> {
        (0..1 << point.len())
            .map(|vertex| boolean_basis(point, vertex))
            .collect()
    }

    // keep: (c) prefix mass equals the extension of the pointwise prefix table.
    #[test]
    fn zero_carry_prefix_mass_matches_boolean_sum() {
        let mut rng = samples(b"weighted prefix");
        for m in 0..=8 {
            for _ in 0..4 {
                let tau = point(&mut rng, m);
                let rho = point(&mut rng, m);
                let table = vertex_weights(&tau);
                let basis = vertex_weights(&rho);
                for live in 0..=1 << m {
                    let expected: F128 = table[..live]
                        .iter()
                        .zip(&basis)
                        .map(|(&value, &weight)| value * weight)
                        .sum();
                    assert_eq!(weighted_prefix_mass(&tau, &rho, live).unwrap(), expected);
                }
            }
        }
    }

    // keep: (c) tile mass equals the extension of the pointwise tile table.
    #[test]
    fn zero_carry_tile_mass_matches_boolean_sum() {
        let mut rng = samples(b"weighted tile");
        for m in 0..=8 {
            for _ in 0..4 {
                let tau = point(&mut rng, m);
                let rho = point(&mut rng, m);
                let table = vertex_weights(&tau);
                let basis = vertex_weights(&rho);
                for j in 0..=m {
                    for g in (0..1 << m).step_by(1 << j) {
                        let rows = g..g + (1 << j);
                        let expected: F128 = table[rows.clone()]
                            .iter()
                            .zip(&basis[rows])
                            .map(|(&value, &weight)| value * weight)
                            .sum();
                        assert_eq!(weighted_tile_mass(&tau, &rho, g, j).unwrap(), expected);
                    }
                }
            }
        }
    }

    // keep: (c) the intersection formula matches the mapped Boolean table.
    #[test]
    fn zero_carry_intersection_matches_boolean_sum() {
        let mut rng = samples(b"tile intersection");
        for l in 0_usize..=6 {
            for _ in 0..128 {
                for relation in 0..4 + usize::from(l > 0) {
                    let min_h = match relation {
                        0 => l.max(1),
                        1 => l + 2,
                        4 => l + 1,
                        _ => l,
                    };
                    let h = min_h + index(&mut rng, 9 - min_h);
                    let (j, t0, s) = match relation {
                        0 | 1 => {
                            // Cover r < l and l < r < h with tiles inside the window.
                            let j = if relation == 0 {
                                index(&mut rng, l.max(1))
                            } else {
                                l + 1 + index(&mut rng, h - l - 1)
                            };
                            let t0 = index(&mut rng, 1 << (9 - h)) << h;
                            let s = t0 + (index(&mut rng, 1 << (h - j)) << j);
                            (j, t0, s)
                        }
                        2 => {
                            // Window inside the tile, including equality.
                            let j = h + index(&mut rng, 9 - h);
                            let s = index(&mut rng, 1 << (9 - j)) << j;
                            let t0 = s + (index(&mut rng, 1 << (j - h)) << h);
                            (j, t0, s)
                        }
                        4 => {
                            // Cover r = l < h with the full folded table at high vertex one.
                            let t0 = 1 << h;
                            (l, t0, t0 + (1 << l))
                        }
                        _ => {
                            // Tile and window in opposite halves of the local domain.
                            let j = index(&mut rng, 9);
                            let half = index(&mut rng, 2);
                            let t0 = (half << 8) | (index(&mut rng, 1 << (8 - h)) << h);
                            let s = ((1 - half) << 8) | (index(&mut rng, 1 << (8 - j)) << j);
                            (j, t0, s)
                        }
                    };
                    let m = j + index(&mut rng, 9 - j);
                    let g = index(&mut rng, 1 << (m - j)) << j;
                    let rho = point(&mut rng, m);
                    let p = point(&mut rng, h - l);
                    let table = point(&mut rng, 1 << l);
                    let tile = mul_tile(s, g, j as u32);

                    let mut expected = F128::zero();
                    for offset in 0..1 << j {
                        let local = s + offset;
                        if (t0..t0 + (1 << h)).contains(&local) {
                            let x = local - t0;
                            let value = table[x % table.len()] * boolean_basis(&p, x >> l);
                            expected += value * boolean_basis(&rho, g + offset);
                        }
                    }
                    assert_eq!(
                        tensor_intersection(&tile, t0, &table, &p, &rho).unwrap(),
                        expected,
                        "{tile:?}, window_start={t0}, window_log={h}, low_log={l}"
                    );
                }
            }
        }
    }

    // keep: (a) a class-local interval can include the maximum row index.
    #[test]
    fn zero_carry_intersection_at_max_local_index() {
        let tile = mul_tile(usize::MAX, 0, 0);
        assert_eq!(
            tensor_intersection(&tile, usize::MAX, &[F128::one()], &[], &[]).unwrap(),
            F128::one()
        );
    }

    // keep: (a) the checked APIs reject malformed points, starts, and sizes.
    #[test]
    fn zero_carry_rejects_malformed_inputs() {
        let p = [F128::one(); 2];
        let too_wide = [F128::one(); usize::BITS as usize];
        assert!(weighted_prefix_mass(&p, &[], 0).is_err());
        assert!(weighted_prefix_mass(&p, &p, 5).is_err());
        assert!(weighted_prefix_mass(&too_wide, &too_wide, 0).is_err());

        assert!(weighted_tile_mass(&p, &[], 0, 0).is_err());
        assert!(weighted_tile_mass(&p, &p, 1, 1).is_err());
        assert!(weighted_tile_mass(&p, &p, 4, 0).is_err());
        assert!(weighted_tile_mass(&p, &p, 0, 3).is_err());

        for tile in [
            mul_tile(1, 0, 1),
            mul_tile(0, 1, 1),
            mul_tile(0, 0, u32::MAX),
        ] {
            assert!(tensor_intersection(&tile, 0, &p, &[], &p).is_err());
        }

        let tile = mul_tile(0, 4, 1);
        assert!(tensor_intersection(&tile, 4, &p, &[], &p).is_err());

        let tile = mul_tile(0, 0, 1);
        assert!(tensor_intersection(&tile, 0, &p, &[], &[]).is_err());
        assert!(tensor_intersection(&tile, 1, &p, &[], &p).is_err());
        assert!(tensor_intersection(&tile, 0, &[], &[], &p).is_err());
        assert!(tensor_intersection(&tile, 0, &[F128::one(); 3], &[], &p).is_err());
        assert!(tensor_intersection(&tile, 0, &p, &too_wide, &p).is_err());
    }
}
