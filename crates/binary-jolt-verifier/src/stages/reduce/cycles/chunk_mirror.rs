//! Concrete mirror one-hot test of certified trace chunks at the terminal cycle point.
use crate::claims::chunk_mirror::ChunkMirrorSymbolic;
pub use crate::claims::chunk_mirror::{
    ChunkMirrorChallenges, ChunkMirrorInputClaims, ChunkMirrorOutputClaims,
};
use crate::ids::{ChunkMirrorDerived, DerivedId, OpeningId, Router, FAMILY};
use crate::points::{self, ChunkWeights, PointsError};
use crate::proof::DimensionedRelation;
use crate::public::routes::{factor_slots, Factor};
use binary_jolt_arith::{Chunk, Layout};
use jolt_field::JoltField;
use jolt_protocol_traits::claims::SumcheckChallenges;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::{ConcreteSumcheck, ConcreteSumcheckChallenges};
use jolt_verifier::VerifierError;
use std::collections::BTreeSet;
use std::sync::Arc;

/// The mirror test `Chunk_c(a_c, j)·Chunk_c(1 + a_c, j)` of certified chunks in
/// `Layout::certified_chunks()` order, weighted by `eq(r_3, j)` and the coefficients `μ_c`.
/// Each chunk's mirror point is the digit point the protocol already holds for it:
/// bytecode chunks slice `a_bc`, RAM chunks slice `a_ram`, and the two `Pos`
/// chunks read the shift router's position slots of `x`.
#[derive(Clone)]
pub struct ChunkMirror<F: JoltField> {
    symbolic: ChunkMirrorSymbolic,
    chunks: Vec<(Chunk, Vec<F>)>,
    r_3: Arc<Vec<F>>,
}

/// `1 + p`, coordinatewise.
pub fn flip<F: JoltField>(point: &[F]) -> Vec<F> {
    point.iter().map(|&x| F::one() + x).collect()
}

impl<F: JoltField> ChunkMirror<F> {
    /// Checks the bytecode and RAM address widths against the layout and the
    /// short point against the shift router's position slots.
    pub fn new(
        layout: &Layout,
        a_bc: &[F],
        a_ram: &[F],
        x: &[F],
        r_3: Vec<F>,
    ) -> Result<Self, PointsError> {
        Self::new_shared(layout, a_bc, a_ram, x, Arc::new(r_3))
    }

    pub(crate) fn new_shared(
        layout: &Layout,
        a_bc: &[F],
        a_ram: &[F],
        x: &[F],
        r_3: Arc<Vec<F>>,
    ) -> Result<Self, PointsError> {
        for (point, expected) in [(a_bc, layout.log_K_bytecode()), (a_ram, layout.log_K_ram())] {
            if point.len() != expected {
                return Err(PointsError::Dimension {
                    expected,
                    actual: point.len(),
                });
            }
        }
        let address = a_bc.len() + a_ram.len();
        let mut chunks = Vec::with_capacity(layout.bytecode_ra().len() + layout.ram_ra().len() + 2);
        for (offset, chunk) in layout.certified_chunks() {
            let width = usize::from(chunk.bits());
            let (source, slots) = if offset < a_bc.len() {
                (a_bc, offset..offset + width)
            } else if offset < address {
                let start = offset - a_bc.len();
                (a_ram, start..start + width)
            } else {
                let digit = ((offset - address) / width) as u8;
                (x, factor_slots(Router::Shift, Factor::Pos(digit))?)
            };
            let point = source.get(slots.clone()).ok_or(PointsError::Dimension {
                expected: slots.end,
                actual: source.len(),
            })?;
            if point.len() != width {
                return Err(PointsError::Dimension {
                    expected: width,
                    actual: point.len(),
                });
            }
            chunks.push((chunk, point.to_vec()));
        }
        Ok(Self {
            symbolic: ChunkMirrorSymbolic::new((r_3.len(), chunks.len())),
            chunks,
            r_3,
        })
    }

    /// The certified chunks paired with their mirror points `a_c`, in chunk order.
    pub fn chunks(&self) -> &[(Chunk, Vec<F>)] {
        &self.chunks
    }
    /// The verified low-variable-first batch `router.cycles` cycle point.
    pub fn r_3(&self) -> &[F] {
        &self.r_3
    }
    /// The consumed points: none.
    pub fn input_points(&self) -> ChunkMirrorInputClaims<Vec<F>> {
        ChunkMirrorInputClaims::default()
    }
    /// `D.MirrorInput = Σ_c μ_c Π_h a_{c,h}(1 + a_{c,h})`.
    pub fn mirror_input(&self, mu: &[F]) -> Result<F, PointsError> {
        if mu.len() != self.chunks.len() {
            return Err(PointsError::Dimension {
                expected: self.chunks.len(),
                actual: mu.len(),
            });
        }
        Ok(self
            .chunks
            .iter()
            .zip(mu)
            .map(|((_, point), &weight)| {
                point
                    .iter()
                    .fold(weight, |product, &a| product * a * (F::one() + a))
            })
            .sum())
    }
    /// Projects transmitted columns in `0..Layout::columns()` onto `A_c = chunk(ch_c, a_c; C)`
    /// and `Ā_c = chunk(ch_c, 1 + a_c; C)` for every certified chunk.
    pub fn project(&self, columns: &[F]) -> Result<ChunkMirrorOutputClaims<F>, PointsError> {
        self.project_with(columns, [])
    }
    /// As [`Self::project`], but takes `A_c` for the leading chunks from `known`:
    /// the batch passes its `BytecodeRaChunk` and `RamRaChunk` projections, which
    /// read the same chunks at the same points, and only the `Pos` chunks'
    /// `A_c` and every `Ā_c` are computed here. Each chunk prepares one table at
    /// `a_c`; `Ā_c` reads it at complemented digits instead of a second table.
    pub fn project_with(
        &self,
        columns: &[F],
        known: impl IntoIterator<Item = F>,
    ) -> Result<ChunkMirrorOutputClaims<F>, PointsError> {
        let mut chunks = Vec::with_capacity(self.chunks.len());
        chunks.extend(known);
        if chunks.len() > self.chunks.len() {
            return Err(PointsError::Dimension {
                expected: self.chunks.len(),
                actual: chunks.len(),
            });
        }
        let known = chunks.len();
        let mut flips = Vec::with_capacity(self.chunks.len());
        for (index, (chunk, point)) in self.chunks.iter().enumerate() {
            let weights = ChunkWeights::new(*chunk, point)?;
            if index >= known {
                chunks.push(weights.evaluate(columns)?);
            }
            flips.push(weights.evaluate_complement(columns)?);
        }
        Ok(ChunkMirrorOutputClaims { chunks, flips })
    }
    /// Preserves a point failure as a typed rejection of the mirror relation.
    pub fn term_error(error: PointsError) -> VerifierError {
        VerifierError::StageClaimSumcheckFailed {
            stage: "ChunkMirror".to_owned(),
            reason: error.to_string(),
        }
    }
    fn weight(
        id: &DerivedId,
        challenges: &ChunkMirrorChallenges<F>,
        chunk: usize,
    ) -> Result<F, VerifierError> {
        challenges
            .mu
            .get(chunk)
            .copied()
            .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for ChunkMirror<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    type Symbolic = ChunkMirrorSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    /// Draws exactly `N_ch` coefficients `μ_c`, in chunk order.
    fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<ConcreteSumcheckChallenges<F, Self>, VerifierError> {
        let values = (0..self.chunks.len())
            .map(|_| transcript.challenge())
            .collect::<Result<Vec<F>, _>>()
            .map_err(|_| VerifierError::TranscriptRejected)?;
        ChunkMirrorChallenges::from_transcript_values(values.into_iter())
            .map_err(VerifierError::from)
    }
    fn wire_output_openings(&self) -> BTreeSet<OpeningId> {
        BTreeSet::new()
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &ChunkMirrorInputClaims<Vec<F>>,
    ) -> Result<ChunkMirrorOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(Self::term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        let at = |digit: Vec<F>| digit.into_iter().chain(point.iter().copied()).collect();
        Ok(ChunkMirrorOutputClaims {
            chunks: self.chunks.iter().map(|(_, p)| at(p.clone())).collect(),
            flips: self.chunks.iter().map(|(_, p)| at(flip(p))).collect(),
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_input_term(
        &self,
        id: &DerivedId,
        challenges: &ChunkMirrorChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::ChunkMirror(ChunkMirrorDerived::MirrorInput) => {
                self.mirror_input(&challenges.mu).map_err(Self::term_error)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &ChunkMirrorInputClaims<Vec<F>>,
        outputs: &ChunkMirrorOutputClaims<Vec<F>>,
        challenges: &ChunkMirrorChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::ChunkMirror(ChunkMirrorDerived::EqCycle) => {
                let point = outputs
                    .chunks
                    .first()
                    .and_then(|p| p.get(self.chunks.first().map_or(0, |(_, p)| p.len())..))
                    .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
                points::eq(&self.r_3, point).map_err(Self::term_error)
            }
            DerivedId::ChunkMirror(ChunkMirrorDerived::MirrorWeight(chunk)) => {
                Self::weight(id, challenges, *chunk)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
}

impl<F: JoltField> DimensionedRelation<F> for ChunkMirror<F> {
    type Dimensions = (usize, usize);

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        ChunkMirrorSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, layout: &Layout) -> Self::Dimensions {
        (log_T, layout.certified_chunks().count())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect valid constructed relations"
)]
mod tests {
    use super::*;
    use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
    use jolt_field::{One, Zero, F128};
    use jolt_verifier::stages::relations::ConcreteSumcheck;

    /// Seeded field elements, so every failure reproduces.
    struct Stream(u64);
    impl Stream {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn field(&mut self) -> F128 {
            F128::from_raw(u128::from(self.next_u64()) << 64 | u128::from(self.next_u64()))
        }
        fn point(&mut self, length: usize) -> Vec<F128> {
            (0..length).map(|_| self.field()).collect()
        }
    }

    fn layout() -> Layout {
        Layout::new(20, 23, 0).unwrap()
    }

    fn mirror(layout: &Layout, stream: &mut Stream, log_t: usize) -> ChunkMirror<F128> {
        ChunkMirror::new(
            layout,
            &stream.point(layout.log_K_bytecode()),
            &stream.point(layout.log_K_ram()),
            &stream.point(17),
            stream.point(log_t),
        )
        .unwrap()
    }

    /// One row per sheet; chunk `c` holds `digits[c]`. A bad chunk `c` holds
    /// stored indicators 1 and 2 instead: weight two, so with digit zero's
    /// implicit indicator its full table has weight three.
    fn rows(layout: &Layout, digits: &[u8], bad: Option<usize>) -> Vec<BitsRow> {
        let mut rows = vec![[0_u64; 4]; layout.columns() / SHEET_COLUMNS];
        let mut set = |column: usize| {
            rows[column / SHEET_COLUMNS][(column % SHEET_COLUMNS) / 64] |= 1 << (column % 64);
        };
        for (index, (chunk, &digit)) in layout.chunks().zip(digits).enumerate() {
            let start = usize::from(chunk.start());
            if bad == Some(index) {
                set(start);
                set(start + 1);
            } else if digit != 0 {
                set(start + usize::from(digit) - 1);
            }
        }
        rows
    }

    fn columns(layout: &Layout, rows: &[BitsRow]) -> Vec<F128> {
        (0..layout.columns())
            .map(|column| {
                let row = &rows[column / SHEET_COLUMNS];
                F128::from_raw(u128::from(
                    (row[(column % SHEET_COLUMNS) / 64] >> (column % 64)) & 1,
                ))
            })
            .collect()
    }

    fn digits(layout: &Layout, stream: &mut Stream) -> Vec<u8> {
        layout
            .chunks()
            .map(|chunk| (stream.next_u64() % (1 << chunk.bits())) as u8)
            .collect()
    }

    /// `Σ_c μ_c·A_c·Ā_c` of one cycle's columns.
    fn cycle_sum(relation: &ChunkMirror<F128>, mu: &[F128], columns: &[F128]) -> F128 {
        let claims = relation.project(columns).unwrap();
        claims
            .chunks
            .iter()
            .zip(&claims.flips)
            .zip(mu)
            .map(|((&a, &b), &weight)| weight * a * b)
            .sum()
    }

    // keep: (c) bytecode, RAM and shift points follow their chunk order
    #[test]
    fn mirror_points_are_the_held_digit_points_in_chunk_order() {
        let layout = layout();
        let mut stream = Stream(1);
        let a_bc = stream.point(layout.log_K_bytecode());
        let a_ram = stream.point(layout.log_K_ram());
        let x = stream.point(17);
        let relation = ChunkMirror::new(&layout, &a_bc, &a_ram, &x, stream.point(5)).unwrap();
        let chunks: Vec<_> = layout.chunks().collect();
        assert_eq!(relation.chunks().len(), chunks.len());
        assert_eq!(
            relation.chunks().len(),
            layout.bytecode_ra().len() + layout.ram_ra().len() + 2
        );
        let mut held = a_bc.clone();
        held.extend(&a_ram);
        held.extend(&x[6..12]);
        let mut offset = 0;
        for ((chunk, point), expected) in relation.chunks().iter().zip(&chunks) {
            assert_eq!(chunk, expected);
            let end = offset + usize::from(chunk.bits());
            assert_eq!(point.as_slice(), &held[offset..end]);
            offset = end;
        }
        assert_eq!(offset, held.len());
        assert_eq!(relation.rounds(), 5);
        assert_eq!(relation.degree(), 3);

        let short = Layout::new(1, a_ram.len(), 0).unwrap();
        let filtered = ChunkMirror::new(&short, &a_bc[..1], &a_ram, &x, stream.point(5)).unwrap();
        let expected = short.ram_ra().iter().copied().chain(short.pos_ra());
        assert!(filtered
            .chunks()
            .iter()
            .map(|(chunk, _)| *chunk)
            .eq(expected));
        assert!(filtered
            .chunks()
            .iter()
            .flat_map(|(_, point)| point)
            .eq(a_ram.iter().chain(&x[6..12])));
    }

    // keep: (e) the mirror rejects mismatched points and dimensions
    #[test]
    fn mismatched_points_are_rejected() {
        let layout = layout();
        let zero = |n| vec![F128::zero(); n];
        for (a_bc, a_ram, x) in [(19, 23, 17), (20, 22, 17), (20, 23, 11)] {
            assert!(
                ChunkMirror::new(&layout, &zero(a_bc), &zero(a_ram), &zero(x), zero(4)).is_err()
            );
        }
        let relation = ChunkMirror::new(&layout, &zero(20), &zero(23), &zero(17), zero(4)).unwrap();
        assert!(relation.mirror_input(&zero(3)).is_err());
        assert!(relation.project(&zero(64)).is_err());
        let known = zero(relation.chunks().len() + 1);
        assert!(relation
            .project_with(&zero(layout.columns()), known)
            .is_err());
    }

    /// The mirror identity on every chunk of one row: a one-hot chunk meets
    /// `Π a(1 + a)` exactly, and a stored weight of two misses it.
    // keep: (e) the mirror identity detects non-one-hot chunks in one row
    #[test]
    fn one_row_meets_the_target_exactly_when_every_chunk_is_one_hot() {
        let layout = layout();
        let mut stream = Stream(2);
        let relation = mirror(&layout, &mut stream, 3);
        let target = |point: &[F128]| {
            point
                .iter()
                .fold(F128::one(), |product, &a| product * a * (F128::one() + a))
        };
        for _ in 0..8 {
            let digits = digits(&layout, &mut stream);
            let honest = relation
                .project(&columns(&layout, &rows(&layout, &digits, None)))
                .unwrap();
            for (c, (_, point)) in relation.chunks().iter().enumerate() {
                assert_eq!(
                    honest.chunks[c] * honest.flips[c],
                    target(point),
                    "chunk {c}"
                );
            }
            for (c, (chunk, point)) in relation.chunks().iter().enumerate() {
                assert!(chunk.indicators() >= 2);
                let row = rows(&layout, &digits, Some(c));
                let bad = relation.project(&columns(&layout, &row)).unwrap();
                assert_ne!(bad.chunks[c] * bad.flips[c], target(point), "chunk {c}");
                let sheet = usize::from(chunk.start()) / SHEET_COLUMNS;
                assert_eq!(
                    bad.chunks[c] * bad.flips[c] + target(point),
                    chunk.mirror_residual(&row[sheet], point).unwrap(),
                    "chunk {c}"
                );
            }
        }
    }

    /// The summand summed over a one-hot trace is `D.MirrorInput`, and one bad
    /// chunk on one cycle moves it, for every chunk kind.
    // keep: (e) the batched mirror identity detects non-one-hot traces
    #[test]
    fn dense_sum_is_the_mirror_input_exactly_on_one_hot_traces() {
        let layout = layout();
        let mut stream = Stream(3);
        let log_t = 3;
        let relation = mirror(&layout, &mut stream, log_t);
        let mu = stream.point(relation.chunks().len());
        let weights = points::equality_table(relation.r_3()).unwrap();
        let trace: Vec<Vec<u8>> = (0..1 << log_t)
            .map(|_| digits(&layout, &mut stream))
            .collect();
        let sum = |bad: Option<(usize, usize)>| {
            trace
                .iter()
                .enumerate()
                .map(|(j, digits)| {
                    let extra = bad.filter(|&(cycle, _)| cycle == j).map(|(_, c)| c);
                    weights[j]
                        * cycle_sum(
                            &relation,
                            &mu,
                            &columns(&layout, &rows(&layout, digits, extra)),
                        )
                })
                .sum::<F128>()
        };
        let input = relation.mirror_input(&mu).unwrap();
        assert_eq!(sum(None), input);
        let d_bc = layout.bytecode_ra().len();
        let d_ram = layout.ram_ra().len();
        for (kind, c) in [
            ("bytecode", 0),
            ("bytecode", d_bc - 1),
            ("RAM", d_bc),
            ("RAM", d_bc + d_ram - 1),
            ("low Pos", d_bc + d_ram),
            ("high Pos", d_bc + d_ram + 1),
        ] {
            assert!(relation.chunks()[c].0.indicators() >= 2, "{kind} chunk {c}");
            assert_ne!(sum(Some((5, c))), input, "{kind} chunk {c}");
        }
    }

    // keep: (e) complement evaluation rejects truncated columns
    #[test]
    fn batch_projection_reuses_the_members_chunk_reads() {
        let layout = layout();
        let mut stream = Stream(4);
        let relation = mirror(&layout, &mut stream, 3);
        let columns = stream.point(layout.columns());
        let direct = relation.project(&columns).unwrap();
        let d = layout.bytecode_ra().len() + layout.ram_ra().len();
        assert_eq!(
            relation
                .project_with(&columns, direct.chunks.iter().take(d).copied())
                .unwrap(),
            direct
        );
        let mut wrong = direct.chunks[..d].to_vec();
        wrong[0] += F128::one();
        let reused = relation
            .project_with(&columns, wrong.iter().copied())
            .unwrap();
        assert_eq!(reused.chunks[..d], wrong[..]);
        assert_eq!(reused.chunks[d..], direct.chunks[d..]);
        assert_eq!(reused.flips, direct.flips);
        // The complemented reads equal fresh tables at `a_c` and `1 + a_c`, on
        // arbitrary column values, so rows with several indicators included.
        for (c, (chunk, point)) in relation.chunks().iter().enumerate() {
            assert_eq!(
                direct.chunks[c],
                points::chunk(*chunk, point, &columns).unwrap()
            );
            assert_eq!(
                direct.flips[c],
                points::chunk(*chunk, &flip(point), &columns).unwrap()
            );
        }
        for bits in 1..=6 {
            let chunk = Chunk::new(3, bits).unwrap();
            let point = stream.point(usize::from(bits));
            let weights = ChunkWeights::new(chunk, &point).unwrap();
            assert_eq!(
                weights.evaluate_complement(&columns).unwrap(),
                points::chunk(chunk, &flip(&point), &columns).unwrap()
            );
            assert!(weights.evaluate_complement(&columns[..3]).is_err());
        }
    }

    // keep: (e) terminal checking rejects short openings and claims
    #[test]
    fn output_expression_is_the_terminal_term() {
        let layout = layout();
        let mut stream = Stream(5);
        let log_t = 4;
        let relation = mirror(&layout, &mut stream, log_t);
        let challenges = ChunkMirrorChallenges {
            mu: stream.point(relation.chunks().len()),
        };
        let r_6 = stream.point(log_t);
        let inputs = relation.input_points();
        let points = relation.derive_opening_points(&r_6, &inputs).unwrap();
        for (c, (_, a)) in relation.chunks().iter().enumerate() {
            let mut expected = a.clone();
            expected.extend(&r_6);
            assert_eq!(points.chunks[c], expected);
            let mut expected = flip(a);
            expected.extend(&r_6);
            assert_eq!(points.flips[c], expected);
        }
        assert!(relation.derive_opening_points(&r_6[1..], &inputs).is_err());
        let values = relation.project(&stream.point(layout.columns())).unwrap();
        let sum: F128 = values
            .chunks
            .iter()
            .zip(&values.flips)
            .zip(&challenges.mu)
            .map(|((&a, &b), &weight)| weight * a * b)
            .sum();
        assert_eq!(
            relation
                .expected_output(&inputs, &values, &points, &challenges)
                .unwrap(),
            points::eq(relation.r_3(), &r_6).unwrap() * sum
        );
        assert_eq!(
            relation
                .input_claim(&ChunkMirrorInputClaims::default(), &challenges)
                .unwrap(),
            relation.mirror_input(&challenges.mu).unwrap()
        );
        let short = ChunkMirrorChallenges {
            mu: challenges.mu[1..].to_vec(),
        };
        assert!(relation
            .input_claim(&ChunkMirrorInputClaims::default(), &short)
            .is_err());
        assert!(relation
            .expected_output(&inputs, &values, &points, &short)
            .is_err());
    }
}
