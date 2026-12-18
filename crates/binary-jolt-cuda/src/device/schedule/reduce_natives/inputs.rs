use binary_jolt_verifier::stages::reduce::cycles::chunk_mirror::flip;
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReductionChallenges, ChunkMirrorChallenges, RamRaProductChallenges,
};
use jolt_field::Field;

use super::super::outer::equality;
use super::{
    split, BitsReduction, BitsReductionInputClaims, BytecodeReadCycle, Chunk, ChunkMirror, Failure,
    NativesLayout, RamRaProduct, ScheduleError, CHUNK_TABLE, F128, NIBBLES, NIBBLE_TABLE,
    SHEET_COLUMNS,
};

/// The four native relations and the challenges each member drew.
#[derive(Clone, Copy)]
pub struct NativesInputs<'a> {
    pub bytecode: &'a BytecodeReadCycle<F128>,
    pub ram: &'a RamRaProduct<F128>,
    pub ram_challenges: &'a RamRaProductChallenges<F128>,
    pub bits: &'a BitsReduction<F128>,
    pub bits_claims: &'a BitsReductionInputClaims<F128>,
    pub bits_challenges: &'a BitsReductionChallenges<F128>,
    pub mirror: &'a ChunkMirror<F128>,
    pub mirror_challenges: &'a ChunkMirrorChallenges<F128>,
}

impl NativesInputs<'_> {
    /// The cycle points `[r_3, r_4, r_5]`, which every member must share.
    pub fn points(&self) -> Option<[&[F128]; 3]> {
        let (r_3, r_4, r_5) = (self.bits.r_3(), self.ram.r_4(), self.bits.r_5());
        let shared = self.bytecode.r_3() == r_3
            && self.mirror.r_3() == r_3
            && self.bytecode.r_4() == r_4
            && self.bytecode.r_5() == r_5
            && self.ram.r_5() == r_5
            && r_4.len() == r_3.len()
            && r_5.len() == r_3.len();
        shared.then_some([r_3, r_4, r_5])
    }

    /// Whether the increment link and the bridge are each present in the
    /// relation, its challenges and its input claims alike, or absent from
    /// all three.
    fn optional_terms_agree(&self) -> bool {
        let (c, claims) = (self.bits_challenges, self.bits_claims);
        let linked = self.bits.is_linked();
        let bridged = self.bits.is_bridged();
        c.inc_link.is_some() == linked
            && claims.inc_link.is_some() == linked
            && c.bridge.is_some() == bridged
            && claims.bridge.is_some() == bridged
    }

    /// The combined column weights of the `r_3` and `r_5` functionals, as the
    /// Bits kernel folds them: the four `r_3` functionals at their
    /// coefficients, then the increment link, the bridge, and any already-scaled
    /// straddle Address support at `r_3`.
    /// `None` when an optional term is present in only some of the relation,
    /// its challenges and its claims, which would drop a required weight.
    pub fn column_weights(&self) -> Option<[Vec<F128>; 2]> {
        if !self.optional_terms_agree() {
            return None;
        }
        let c = self.bits_challenges;
        let supports = self.bits.weights();
        let coefficients = [
            c.variant_bits,
            c.pos_ra_0,
            c.pos_ra_1,
            c.should_branch,
            c.inc,
        ];
        let mut weights = [
            vec![F128::default(); SHEET_COLUMNS],
            vec![F128::default(); SHEET_COLUMNS],
        ];
        for (functional, (support, coefficient)) in supports.iter().zip(coefficients).enumerate() {
            let leg = &mut weights[usize::from(functional == 4)];
            for &(column, weight) in support {
                *leg.get_mut(column)? += coefficient * weight;
            }
        }
        let [.., inc] = supports;
        let inc_link = c.inc_link.map(|k| (inc.as_slice(), k));
        let bridge = c.bridge.map(|k| (self.bits.bridge_support(), k));
        for (support, coefficient) in inc_link.into_iter().chain(bridge) {
            for &(column, weight) in support {
                *weights[0].get_mut(column)? += coefficient * weight;
            }
        }
        if let Some(straddle) = &c.straddle {
            for &(column, weight) in &straddle.support {
                *weights[0].get_mut(column)? += weight;
            }
        }
        Some(weights)
    }

    /// Full address products followed by the two certified Pos factors.
    pub(super) fn direct_chunks(&self) -> impl Iterator<Item = &(Chunk, Vec<F128>)> {
        let mirror = self.mirror.chunks();
        self.bytecode
            .chunks()
            .iter()
            .chain(self.ram.chunks())
            .chain(mirror.iter().skip(mirror.len().saturating_sub(2)))
    }

    pub(super) fn chunks_agree(&self, layout: &NativesLayout) -> bool {
        self.bytecode.chunks().len() == layout.bytecode
            && self.ram.chunks().len() == layout.ram
            && self.direct_chunks().map(|(c, _)| c).eq(&layout.chunks)
            && self
                .direct_chunks()
                .filter(|(c, _)| c.needs_mirror())
                .eq(self.mirror.chunks())
    }

    pub(super) fn checked_points(&self, layout: &NativesLayout) -> Option<[&[F128]; 3]> {
        if self.bytecode.capture_terms().ok()?.is_some()
            || self.mirror_challenges.mu.len() != layout.certified.count_ones() as usize
            || !self.chunks_agree(layout)
        {
            return None;
        }
        self.points()
            .filter(|points| points[0].len() == layout.log_t)
    }
}

/// The constant table of one run: the split equality tables, the member
/// coefficients, the nibble weight tables and the chunk tables, at the
/// [`NativesLayout::offsets`]. Refuses relations at other cycle points or
/// over other chunks than `layout`'s, a capture term, and an increment link
/// or bridge that the relation, its challenges and its claims do not all
/// carry.
pub(crate) fn constants(
    layout: &NativesLayout,
    inputs: &NativesInputs<'_>,
) -> Result<Vec<F128>, ScheduleError> {
    let refuse = || ScheduleError::at(0, Failure::TableShape);
    let points = inputs.checked_points(layout).ok_or_else(refuse)?;
    let weights = inputs.column_weights().ok_or_else(refuse)?;
    let one = F128::from_raw(1);
    // Normalize a nonzero digit-zero value to one. Its scale moves to the
    // product weight and to the flipped factor, preserving both products.
    let scales: Vec<_> = inputs
        .direct_chunks()
        .map(|(_, point)| {
            let zero_digit: F128 = point.iter().map(|&x| one + x).product();
            zero_digit
                .inverse()
                .map_or((one, one), |inv| (zero_digit, inv))
        })
        .collect();
    let bytecode_scale: F128 = scales[..layout.bytecode].iter().map(|&(s, _)| s).product();
    let ram_scale: F128 = scales[layout.bytecode..layout.bytecode + layout.ram]
        .iter()
        .map(|&(s, _)| s)
        .product();
    let mut table = Vec::with_capacity(layout.fields);
    let (lo, _) = split(layout.log_t);
    for point in points {
        let (low, high) = point.split_at(lo);
        table.extend(equality(low));
        table.extend(equality(high));
    }
    table.extend(&inputs.mirror_challenges.mu);
    table.extend(inputs.bytecode.folds().iter().map(|&v| bytecode_scale * v));
    table.extend([inputs.ram_challenges.read, inputs.ram_challenges.val].map(|v| ram_scale * v));
    for leg in &weights {
        table.extend(nibble_table(leg));
    }
    for ((chunk, point), &(_, inverse)) in inputs.direct_chunks().zip(&scales) {
        table.extend(chunk_table(*chunk, point, inverse));
    }
    for ((chunk, point), &(scale, _)) in inputs.direct_chunks().zip(&scales) {
        if chunk.needs_mirror() {
            table.extend(chunk_table(*chunk, &flip(point), scale));
        }
    }
    for point in points {
        table.extend_from_slice(point);
    }
    (table.len() == layout.fields)
        .then_some(table)
        .ok_or_else(refuse)
}

/// `table[16 k + v] = Σ_{i < 4, bit i of v} weights[4 k + i]`.
fn nibble_table(weights: &[F128]) -> Vec<F128> {
    let mut table = vec![F128::default(); NIBBLE_TABLE];
    for (k, group) in weights.chunks(4).enumerate().take(NIBBLES) {
        for v in 1..16usize {
            let low = v & (v - 1);
            let bit = (v ^ low).trailing_zeros() as usize;
            table[16 * k + v] = table[16 * k + low] + group.get(bit).copied().unwrap_or_default();
        }
    }
    table
}

/// `[eq(a, 0), eq(a, 1) - eq(a, 0), ..]`, padded to [`CHUNK_TABLE`] entries:
/// the chunk value of a row is the first entry plus the differences of its
/// set indicators, as `points::ChunkWeights::evaluate_packed`.
fn chunk_table(chunk: Chunk, point: &[F128], scale: F128) -> Vec<F128> {
    let mut table = equality(point);
    table.truncate(chunk.indicators() + 1);
    if let Some((zero, rest)) = table.split_first_mut() {
        for entry in rest {
            *entry = (*entry + *zero) * scale;
        }
        *zero *= scale;
    }
    table.resize(CHUNK_TABLE, F128::default());
    table
}
