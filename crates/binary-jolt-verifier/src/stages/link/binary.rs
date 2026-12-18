//! Binary-field instruction record relations and their committed tensor reads.

use super::pointer::{MirrorCertificate, MirrorCoefficients, PointerFactor};
pub mod descriptor;
pub mod gf;
use crate::stages::reduce::cycles::family::{RecordPieces, TensorClaim, Window};
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::family::segments::Rect;
pub use descriptor::BinaryRecordShape;
use jolt_field::{Zero, F128};
use jolt_verifier::VerifierError;

pub const STAGE: &str = "memory.bytecode:RecordCheck";

fn error(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    }
}

/// A linear functional on one family's group. Constants are public and are
/// removed before the corresponding tensor claim reaches `reduce.cycles`.
#[derive(Clone, Debug)]
pub struct BinaryRead {
    pub group: usize,
    pub weights: Vec<F128>,
    pub constant: F128,
}

impl BinaryRead {
    pub fn evaluate(&self, values: &[F128]) -> Result<F128, VerifierError> {
        if values.len() != self.weights.len() {
            return Err(error("binary group width does not match its read"));
        }
        Ok(self.constant
            + self
                .weights
                .iter()
                .zip(values)
                .map(|(&a, &b)| a * b)
                .sum::<F128>())
    }
}

impl BinaryRecordShape {
    pub fn degrees(&self) -> Result<Vec<Vec<usize>>, VerifierError> {
        Ok(vec![vec![self.gf_degree()?; self.records]])
    }

    /// Recover the shared physical record count from the first group's rank spans.
    pub fn physical_capacity(&self, rects: &[Rect]) -> Result<u64, VerifierError> {
        let groups = self
            .physical_tiles()
            .map_or(Self::AUX_GROUP + 1, <[_]>::len);
        let width = self
            .physical_tiles()
            .map_or(64, |tiles| tiles.first().map_or(0, Vec::len));
        let invalid = || error("binary segment dimensions");
        if groups == 0 || !rects.len().is_multiple_of(groups) {
            return Err(invalid());
        }
        RecordPieces::height(
            rects.get(..rects.len() / groups).ok_or_else(invalid)?,
            width.checked_ilog2().ok_or_else(invalid)? as usize,
            self.rounds(),
        )
        .ok_or_else(invalid)
    }

    fn read_claims(
        &self,
        rects: &[Rect],
        endpoint: &[F128],
        reads: Vec<BinaryRead>,
        outputs: &[F128],
        fused: bool,
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        if endpoint.len() != self.rounds() || outputs.len() != reads.len() {
            return Err(error("binary read dimensions"));
        }
        let capacity = self.physical_capacity(rects)?;
        let invalid = || error("binary segment dimensions");
        let records = RecordPieces::new(capacity, endpoint.to_vec(), rects).ok_or_else(invalid)?;
        let suffix = records.suffix_mass();
        reads
            .into_iter()
            .zip(outputs)
            .map(|(read, &value)| {
                let mut value = value + read.constant;
                if records.len() > 1 && read.group == Self::AUX_GROUP && !self.pointer.is_affine() {
                    let mut dead = F128::zero();
                    for column in self.pointer.encoded_columns(0).map_err(error)? {
                        dead += *read.weights.get(column).ok_or_else(invalid)?;
                    }
                    value += suffix * dead;
                }
                let mut pieces = Vec::with_capacity(if fused { 1 } else { records.len() });
                if let Some(tiles) = self.physical_tiles() {
                    for (segment, tile) in tiles.iter().enumerate() {
                        let variables = tile.len().ilog2() as usize;
                        // A compact tile may exceed one Table window. Restrict its
                        // high logical column bits while keeping each Table at 12 bits.
                        for (high, sources) in tile.chunks(4096).enumerate() {
                            if !sources
                                .iter()
                                .flatten()
                                .any(|&(group, _)| group == read.group)
                            {
                                continue;
                            }
                            let low = variables.min(12);
                            let table = sources
                                .iter()
                                .map(|source| {
                                    source
                                        .filter(|(group, _)| *group == read.group)
                                        .and_then(|(_, column)| read.weights.get(column))
                                        .copied()
                                        .unwrap_or_default()
                                })
                                .collect();
                            let mut windows = Vec::with_capacity(3);
                            windows.push(Window::Table(table));
                            if variables > low {
                                windows.push(Window::Eq(
                                    (0..variables - low)
                                        .map(|bit| F128::from_raw(((high >> bit) & 1) as u128))
                                        .collect(),
                                ));
                            }
                            records
                                .append_with(&mut pieces, segment, windows, 0, fused)
                                .ok_or_else(invalid)?;
                        }
                    }
                    if pieces.is_empty() {
                        return Err(error("binary planned read has no tile"));
                    }
                } else {
                    let windows = vec![Window::Table(read.weights)];
                    records
                        .append_with(&mut pieces, read.group, windows, 0, fused)
                        .ok_or_else(invalid)?;
                }
                Ok(TensorClaim {
                    reads: pieces,
                    value,
                })
            })
            .collect()
    }
}

pub fn shapes(descriptor: &FamilyDescriptor) -> Result<Vec<BinaryRecordShape>, VerifierError> {
    descriptor
        .binary()
        .iter()
        .map(|family| {
            BinaryRecordShape::new(
                family.kind,
                family.n as usize,
                descriptor
                    .binary_pointer()
                    .ok_or_else(|| error("binary descriptor has no pointer"))?
                    .clone(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "fixed record geometry in assertions"
    )]

    use super::{gf, BinaryRecordShape};
    use crate::points;
    use crate::stages::link::pointer::{MirrorCoefficients, PointerLayout};
    use jolt_field::{One, Zero, F128};

    // keep: (c) full-domain binary reads include the encoded-zero pointer in every public slot
    #[test]
    fn binary_claims_match_the_dense_dead_suffix() {
        use binary_jolt_arith::family::capacity::spans;
        use binary_jolt_arith::family::segments::Placement;
        use binary_jolt_arith::Layout;

        let layout = Layout::new(8, 12, 0).unwrap();
        let p = [F128::from_raw(11); 6];
        for capacity in [13u64, 28, 511] {
            let log = (capacity - 1).bit_width() as usize;
            let point = (0..log)
                .map(|i| F128::from_raw(7 + i as u128))
                .collect::<Vec<_>>();
            let weights = points::equality_table(&point).unwrap();
            for kind in [1, 4] {
                let pointer = PointerLayout::balanced(6, 2).unwrap();
                let shape = BinaryRecordShape::new(kind, log, pointer).unwrap();
                let exponents = shape
                    .group_widths()
                    .into_iter()
                    .flat_map(|width| spans(capacity).map(move |bits| bits + width.ilog2()))
                    .collect::<Vec<_>>();
                let place = Placement::new(&layout, 12, &exponents).unwrap();
                let mut outputs = vec![F128::zero(); shape.record_outputs()];
                let (reads, _) = gf::reads(
                    &shape,
                    (&p, &p, &p),
                    MirrorCoefficients::zero(shape.pointer()),
                )
                .unwrap();
                let mut cells = Vec::new();
                for (g, &weight) in weights.iter().enumerate() {
                    let mut groups = shape
                        .group_widths()
                        .into_iter()
                        .map(|w| vec![F128::zero(); w])
                        .collect::<Vec<_>>();
                    let live = (g as u64) < capacity;
                    let words = [if live { 7 } else { 0 }];
                    shape
                        .encode_record_into(
                            if live { (g % 64) as u64 } else { 0 },
                            &words,
                            |group, column| {
                                groups[group][column] = F128::one();
                                if live {
                                    let mut local = g;
                                    for (index, bits) in spans(capacity).enumerate() {
                                        if local < 1 << bits {
                                            let rect = place.rects()
                                                [group * capacity.count_ones() as usize + index];
                                            cells.push(rect.cell(
                                                (local * groups[group].len() + column) as u64,
                                            ));
                                            break;
                                        }
                                        local -= 1 << bits;
                                    }
                                }
                                Ok(())
                            },
                        )
                        .unwrap();
                    for (read, out) in reads.iter().zip(&mut outputs) {
                        *out += weight * read.evaluate(&groups[read.group]).unwrap();
                    }
                }
                let claims = shape
                    .read_claims(place.rects(), &point, reads, &outputs, false)
                    .unwrap();
                assert_eq!(claims.len(), outputs.len());
                for claim in claims {
                    claim.check(place.log_rows()).unwrap();
                    assert_eq!(
                        claim.value,
                        cells
                            .iter()
                            .map(|&(x, y)| claim.lifted_at_cell(x, y))
                            .sum::<F128>()
                    );
                }
            }
        }
    }

    // keep: (d) standalone GF and CL wire counts and degrees are part of the record grammar
    #[test]
    fn binary_record_reference_wire_counts_and_degrees() {
        for (bits, chunks, gf, cl) in [(22, 5, 18, 12), (31, 7, 24, 16), (22, 8, 27, 18)] {
            for (kind, outputs) in [(1, gf), (4, cl)] {
                let pointer = PointerLayout::balanced(bits, chunks).unwrap();
                let shape = BinaryRecordShape::new(kind, 17, pointer).unwrap();
                assert_eq!(shape.output_count(), outputs);
                let degrees = shape.degrees().unwrap();
                assert_eq!(degrees.len(), 1);
                let rounds = shape.rounds();
                let merged = (0..rounds)
                    .map(|round| {
                        degrees
                            .iter()
                            .map(|degree| {
                                round
                                    .checked_sub(rounds - degree.len())
                                    .and_then(|r| degree.get(r))
                                    .copied()
                                    .unwrap_or(1)
                            })
                            .max()
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                let expected = vec![chunks + 1; 17];
                assert_eq!(merged, expected);
            }
        }
    }

    // keep: (c) The stored complement and virtual destination reconstruct polynomial convolution.
    #[test]
    fn zbc_output_windows() {
        use binary_jolt_arith::family::capacity::RecordType;
        for a in [0_u64, 1, u64::MAX, 1 << 63, 0x0123_4567_89ab_cdef] {
            for b in [0_u64, 1, u64::MAX, 1 << 63, 0x0fed_cba9_8765_4321] {
                let mut product = 0_u128;
                for bit in 0..64 {
                    if b & (1 << bit) != 0 {
                        product ^= u128::from(a) << bit;
                    }
                }
                for (class, shift, h) in [(0, 0, product >> 64), (1, 64, product), (2, 63, product)]
                {
                    let output = (product >> shift) as u64;
                    let virtual_part = F128::from_raw(u128::from(output) << shift);
                    let complement =
                        |word| gf::pack_h(RecordType::CarrylessMultiply(class), word).unwrap();
                    let expected = F128::from_raw(product);
                    assert_eq!(virtual_part + complement(h as u64), expected);
                    for bit in 0..64 {
                        let changed = virtual_part + complement(h as u64 ^ (1 << bit));
                        assert_eq!(changed == expected, class == 2 && bit == 63);
                        assert_ne!(
                            virtual_part
                                + F128::from_raw(1 << (shift + bit))
                                + complement(h as u64),
                            expected
                        );
                    }
                }
            }
        }
    }

    // keep: (e) A tile selects exactly its H bits in every capacity span, excluding the dead suffix.
    #[test]
    fn cl_identity_and_members_reject_distinct_record_tampering() {
        use binary_jolt_arith::family::capacity::{ranges, RecordEntries, RecordEntry, RecordType};
        use binary_jolt_arith::family::segments::Placement;
        use binary_jolt_arith::{FamilyKind, Layout};
        let capacity = 13;
        let records =
            RecordEntries::new([(0, 4, 3), (1, 4, 4), (2, 5, 4)].map(|(class, cap, live)| {
                RecordEntry::new(RecordType::CarrylessMultiply(class), cap, Some(live)).unwrap()
            }))
            .unwrap();
        let shape = BinaryRecordShape::new(4, 4, PointerLayout::new(6).unwrap()).unwrap();
        let exponents = shape
            .group_widths()
            .into_iter()
            .flat_map(|width| ranges(capacity).map(move |(_, bits)| bits + width.ilog2()))
            .collect::<Vec<_>>();
        let placement = Placement::new(&Layout::new(8, 12, 0).unwrap(), 12, &exponents).unwrap();
        let point = [3, 5, 7, 11].map(F128::from_raw);
        let claim =
            gf::packed_claim(&shape, placement.rects(), &point, F128::zero(), &records).unwrap();
        claim.check(placement.log_rows()).unwrap();
        let tiles = records.class_tiles(FamilyKind::CarrylessMultiply).unwrap();
        let classes = tiles
            .tiles()
            .iter()
            .flat_map(|tile| std::iter::repeat_n(tile.class_id, 1 << tile.log_size))
            .collect::<Vec<_>>();
        for ((start, log), rect) in ranges(capacity).zip(placement.rects()) {
            for i in 0..1 << log {
                let rank = (start + i) as usize;
                for bit in 0..64 {
                    let (column, row) = rect.cell(i * 64 + bit);
                    let expected = classes.get(rank).map_or(F128::zero(), |&class| {
                        points::eq_index(&point, rank).unwrap()
                            * gf::pack_h(class, 1 << bit).unwrap()
                    });
                    assert_eq!(claim.lifted_at_cell(column, row), expected);
                }
            }
        }
    }

    // keep: (e) Moving H into the virtual term preserves the product but fails reduction on its own.
    #[test]
    fn balanced_zbc_split_fails_the_committed_reduction() {
        use crate::stages::hosted::{gf::ProductCheck, verify_merged};
        use crate::stages::reduce::cycles::family::FamilyMember;
        use crate::transcript::recorded_fixture;
        use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
        use binary_jolt_arith::family::segments::Rect;
        use binary_jolt_arith::SHEET_COLUMNS;
        use jolt_sumcheck::CompressedSumcheckProof;

        // A single row leaves no sum-check messages between each claim and its terminal.
        let shape = BinaryRecordShape::new(4, 0, PointerLayout::new(1).unwrap()).unwrap();
        let rects = [(0, 6), (64, 1)].map(|(column, log_columns)| Rect {
            column,
            row: 0,
            log_columns,
            log_rows: 0,
        });
        let mut columns = [F128::zero(); SHEET_COLUMNS];
        columns[0] = F128::one();
        columns[64] = F128::one();
        let proof = CompressedSumcheckProof::default();
        for (class, a, b) in [(0, 1 << 63, 2), (1, 1, 1), (2, 1, 1)] {
            let class = RecordType::CarrylessMultiply(class);
            let records =
                RecordEntries::new([RecordEntry::new(class, 1, Some(1)).unwrap()]).unwrap();
            let a = F128::from_raw(a);
            let b = F128::from_raw(b);
            for high in [a * b, F128::zero()] {
                let mut transcript = recorded_fixture(b"zbc-split");
                let product = ProductCheck {
                    tau: vec![],
                    degrees: vec![],
                    values: [a, b, a * b + high, high],
                };
                let _ =
                    verify_merged("spartan.outer", &[&product], &proof, &mut transcript).unwrap();
                let claim = gf::packed_claim(&shape, &rects, &[], high, &records).unwrap();
                let member = FamilyMember::draw(vec![claim], 0, 0, 0, &mut transcript).unwrap();
                let result = verify_merged(
                    "reduce.cycles",
                    &[&member.hosted(&columns)],
                    &proof,
                    &mut transcript,
                );
                assert_eq!(result.is_ok(), high == a * b, "{class:?} {high:?}");
            }
        }
    }

    // keep: (e) Every packed bit of the Xgf128 increment affects the endpoint identity.
    #[test]
    fn gf_identity_reads_all_128_bits_and_rejects_wrong_product() {
        let a = F128::from_raw(0x8123_4567_89ab_cdef_0123_4567_89ab_cdef);
        let b = F128::from_raw(0xfedc_ba98_7654_3210_ffe1_ddc2_bba3_9984);
        let p = a * b;
        let mut high = (64..128)
            .map(|bit| F128::from_raw((p.to_raw() >> bit) & 1))
            .collect::<Vec<_>>();
        let identity = |bits: &[F128]| {
            a * b
                + F128::from_raw(u128::from(p.to_raw() as u64))
                + gf::packed_read().evaluate(bits).unwrap()
        };
        assert_eq!(identity(&high), F128::zero());
        high[63] += F128::one();
        assert_ne!(identity(&high), F128::zero());
    }
}
