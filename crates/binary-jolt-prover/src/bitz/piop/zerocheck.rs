//! The zerocheck `0 = sum_i eq(tau, i) sum_e eta_e (A_e B_e - C_e)(i)`,
//! binding the slot variables low to high.
//!
//! Round `j`'s polynomial is `eq(tau_j, X) h(X)` (Gruen),
//! with normalized degree-2 `h` weighted only by `eq(tau_>j, .)`.
//!
//! Only the present classes' blocks carry terms, each over its own class's
//! equations: a slot outside every block, or an equation slot past
//! a class's last equation, has `A_e = B_e = C_e = 0` and no entry. While a
//! block has an unbound slot variable it keeps its own tables and its slice
//! of `eq(tau_>j, .)`. Once its last one binds it is one point
//! `(index, [A_e, B_e, C_e] per equation)`, and later rounds pair the points
//! by index, an absent point or equation counting as zero.
//!
//! Round 0 of an M block runs on exact integers: an honest witness has `A_e B_e = C_e` on
//! every slot, so the blocks give `q(0) = q(1) = 0` and only `q`'s leading
//! coefficient is computed. A dishonest witness then fails the verifier's
//! terminal check. Later rounds compute `q(0)` and the leading coefficient
//! and recover `h(1)` from the running claim, or compute `q(1)` when
//! `tau_j = 0`; the round sends `h`'s coefficients in the eq-factored format.

use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_integer::field::recipe::affine;
use binary_jolt_integer::{
    LazyOps, LazyResidue, ProductSum, ProofPrime, Reduction, Residue, ResidueSum,
};
use binary_jolt_kernels::round::recipe::{
    self, Additive, Arithmetic, Constants, Endpoint, EqEndpoint,
};
use binary_jolt_verifier::bitz::piop::{block_weight, eq_at_index, OuterChallenges};
use rayon::prelude::*;

use super::ops::{fold_prefix, SplitEq};
use super::witness::{BlockWitness, OutputForms, MAX_VIEWS};
use super::{pairs, ProverError, QuadraticRounds};

#[path = "zerocheck_bigint.rs"]
mod bigint;
mod kernels;
#[cfg(test)]
mod tests;

use kernels::{FoldAndSum, MaterializeAndSum};
pub(super) use kernels::{Materialize, RoundSums};

/// Canonical Fq interpretation, keeping the modulus outside the recipe crate.
pub(super) struct PrimeRecipe<'a, 'q>(pub &'a ProofPrime<'q>);

impl<'q> Additive for PrimeRecipe<'_, 'q> {
    type Value = Residue<'q>;
    #[inline]
    fn add(&self, left: Self::Value, right: Self::Value) -> Self::Value {
        self.0.add(left, right)
    }
    #[inline]
    fn sub(&self, left: Self::Value, right: Self::Value) -> Self::Value {
        self.0.sub(left, right)
    }
}

impl Constants for PrimeRecipe<'_, '_> {
    #[inline]
    fn one(&self) -> Self::Value {
        self.0.one()
    }
}

impl Arithmetic for PrimeRecipe<'_, '_> {
    #[inline]
    fn mul(&self, left: Self::Value, right: Self::Value) -> Self::Value {
        self.0.mul(left, right)
    }
}

struct LazyRecipe<'q, K>(LazyOps<'q, K>);

impl<'q, K: Reduction> Additive for LazyRecipe<'q, K> {
    type Value = LazyResidue<'q>;
    #[inline]
    fn add(&self, left: Self::Value, right: Self::Value) -> Self::Value {
        self.0.add(left, right)
    }
    #[inline]
    fn sub(&self, left: Self::Value, right: Self::Value) -> Self::Value {
        self.0.sub(left, right)
    }
}

impl<K: Reduction> Arithmetic for LazyRecipe<'_, K> {
    #[inline]
    fn mul(&self, left: Self::Value, right: Self::Value) -> Self::Value {
        self.0.mul(left, right)
    }
}

struct IntegerDifferences;

impl Additive for IntegerDifferences {
    type Value = i128;
    #[inline]
    fn add(&self, left: i128, right: i128) -> i128 {
        left + right
    }
    #[inline]
    fn sub(&self, left: i128, right: i128) -> i128 {
        left - right
    }
}

/// One column with an explicit live `prefix` and constant dummy `tail` over
/// `prefix.len()..len`. Swaps its backing buffer directly with scratch during
/// folds to avoid per-round reallocation.
pub(super) struct TailColumn<'q> {
    prefix: Vec<Residue<'q>>,
    len: usize,
    tail: Residue<'q>,
}

impl<'q> TailColumn<'q> {
    pub(super) fn new(
        prefix: Vec<Residue<'q>>,
        len: usize,
        tail: Residue<'q>,
    ) -> Result<Self, ProverError> {
        if !len.is_power_of_two() || prefix.len() > len {
            return Err(ProverError::Shape);
        }
        Ok(Self { prefix, len, tail })
    }

    pub(super) fn prefix(&self) -> &[Residue<'q>] {
        &self.prefix
    }

    pub(super) fn tail(&self) -> Residue<'q> {
        self.tail
    }

    pub(super) fn get(&self, index: usize) -> Result<Residue<'q>, ProverError> {
        if index >= self.len {
            return Err(ProverError::Shape);
        }
        Ok(self.prefix.get(index).copied().unwrap_or(self.tail))
    }

    fn fold(
        &mut self,
        fq: &ProofPrime<'q>,
        scratch: &mut Vec<Residue<'q>>,
        r: Residue<'q>,
    ) -> Result<(), ProverError> {
        if self.len < 2 {
            return Err(ProverError::Shape);
        }
        fold_prefix(fq, &mut self.prefix, scratch, self.tail, r);
        self.len /= 2;
        Ok(())
    }
}

/// `[A_e, B_e, C_e]` over a block's unbound slots, per class equation `e`.
pub(super) struct Tables<'q>(Vec<[TailColumn<'q>; 3]>);

impl<'q> Tables<'q> {
    fn first_point(&self) -> Result<Vec<[Residue<'q>; 3]>, ProverError> {
        self.0
            .iter()
            .map(|[a, b, c]| Ok([a.get(0)?, b.get(0)?, c.get(0)?]))
            .collect()
    }

    /// Only this constructor introduces suffixes. BlockWitness derives its
    /// immutable dummy and forms from the block opcode's catalog class.
    /// Consequently each omitted pair has zero residual, including after folds.
    fn new(
        fq: &ProofPrime<'q>,
        witness: &BlockWitness<'q, '_>,
        prefix: Vec<[Vec<Residue<'q>>; 3]>,
        length: usize,
    ) -> Result<Self, ProverError> {
        if prefix.len() != witness.equations() {
            return Err(ProverError::Shape);
        }
        let computed = prefix.first().map_or(0, |columns| columns[0].len());
        if prefix
            .iter()
            .flatten()
            .any(|column| column.len() != computed)
        {
            return Err(ProverError::Shape);
        }
        let tails = witness_tails(fq, witness);
        let columns = prefix
            .into_iter()
            .zip(tails)
            .map(|([a, b, c], tail)| {
                Ok([
                    TailColumn::new(a, length, tail[0])?,
                    TailColumn::new(b, length, tail[1])?,
                    TailColumn::new(c, length, tail[2])?,
                ])
            })
            .collect::<Result<_, ProverError>>()?;
        Ok(Self(columns))
    }
}

fn witness_tails<'q>(fq: &ProofPrime<'q>, witness: &BlockWitness<'q, '_>) -> Vec<[Residue<'q>; 3]> {
    let views = witness.dummy_views();
    (0..witness.equations())
        .map(|e| {
            let (left, right) = witness.left_right(views, e);
            [
                signed(fq, left),
                signed(fq, right),
                witness.output_value(fq, views, e),
            ]
        })
        .collect()
}

/// A bound part of the slot range: its index at the current level and
/// `[A_e, B_e, C_e]` per equation, those past the end being zero.
type Point<'q> = (u64, Vec<[Residue<'q>; 3]>);

/// A block with an unbound slot variable.
struct Block<'w, 'q> {
    log_capacity: usize,
    offset: u64,
    paired_offset: Option<u64>,
    /// `eq(tau_>j, p)` over the block's slot pairs `p` of round `j`, held as
    /// an L1d-resident Gruen split equality table.
    weights: SplitEq<'q>,
    values: BlockValues<'w, 'q>,
}

enum BlockValues<'w, 'q> {
    Integers(&'w BlockWitness<'q, 'w>),
    Linear {
        witness: &'w BlockWitness<'q, 'w>,
        first: usize,
        fixed: usize,
    },
    Residues(Tables<'q>),
    Dummy(Vec<[Residue<'q>; 3]>),
}

pub(super) struct Zerocheck<'w, 'q> {
    fq: ProofPrime<'q>,
    challenges: &'w OuterChallenges<'q>,
    blocks: Vec<Block<'w, 'q>>,
    /// Sorted by index.
    points: Vec<Point<'q>>,
    /// The buffer the points fold into.
    next_points: Vec<Point<'q>>,
    /// Scratch buffers swapped into `[a, b, c]` columns during folds.
    scratch: [Vec<Residue<'q>>; 3],
    bound: Vec<Residue<'q>>,
}

impl<'w, 'q> Zerocheck<'w, 'q> {
    pub fn new(
        fq: ProofPrime<'q>,
        witnesses: &'w [BlockWitness<'q, 'w>],
        challenges: &'w OuterChallenges<'q>,
    ) -> Self {
        let tau = &challenges.tau;
        let mut blocks: Vec<Block<'_, '_>> = Vec::with_capacity(witnesses.len());
        let mut points = Vec::new();
        for witness in witnesses {
            let block = witness.block();
            if block.log_capacity == 0 {
                points.push((block.offset, integer_point(&fq, witness)));
            } else if let Some(fixed) = witness.constant_operand() {
                // Direct products pad with (0, 0, 0). Promote each aligned live
                // span separately so point_sums handles every padding boundary.
                for (first, log) in ranges(block.records) {
                    let offset = block.offset + first;
                    let first = first as usize;
                    if log == 0 {
                        points.push((offset, vec![linear_point(&fq, witness, first, fixed, &[])]));
                    } else {
                        blocks.push(Block {
                            log_capacity: log as usize,
                            offset,
                            paired_offset: None,
                            weights: SplitEq::empty(),
                            values: BlockValues::Linear {
                                witness,
                                first,
                                fixed,
                            },
                        });
                    }
                }
            } else {
                let low = tau.get(1..block.log_capacity).unwrap_or_default();
                let scale = block_weight(&fq, tau, &block);
                // Equal columns fold identically until the block boundary. Sum
                // their high-coordinate weights, then restore both slot indices.
                if let Some((prior, other)) = blocks.iter_mut().find_map(|prior| {
                    let BlockValues::Integers(other) = prior.values else {
                        return None;
                    };
                    (prior.paired_offset.is_none() && witness.same_product_columns(other))
                        .then_some((prior, other))
                }) {
                    let combined = fq.add(scale, block_weight(&fq, tau, &other.block()));
                    prior.weights = SplitEq::new(&fq, combined, low);
                    prior.paired_offset = Some(block.offset);
                    continue;
                }
                blocks.push(Block {
                    log_capacity: block.log_capacity,
                    offset: block.offset,
                    paired_offset: None,
                    weights: SplitEq::new(&fq, scale, low),
                    values: BlockValues::Integers(witness),
                });
            }
        }
        points.sort_unstable_by_key(|&(index, _)| index);
        Self {
            fq,
            challenges,
            blocks,
            points,
            next_points: Vec::new(),
            scratch: [Vec::new(), Vec::new(), Vec::new()],
            bound: Vec::with_capacity(tau.len()),
        }
    }

    /// The `3E` terminal claims `A_e(rho), B_e(rho), C_e(rho)` in claim order,
    /// once every variable is bound and one point is left.
    pub fn claims(&self) -> Vec<Residue<'q>> {
        let zero = [self.fq.zero(); 3];
        let values = self
            .points
            .first()
            .map(|(_, values)| values.as_slice())
            .unwrap_or_default();
        (0..self.challenges.eta.len())
            .flat_map(|e| values.get(e).copied().unwrap_or(zero))
            .collect()
    }

    /// `sum_e eta_e S_e`, `S_e = sum_p w(p) dA_e(p) dB_e(p)` over the block's
    /// pairs, with the differences across round 0's variable taken in `i128`
    /// and weights factored through [`SplitEq`].
    fn integer_lead(&self, witness: &BlockWitness<'q, '_>, weights: &SplitEq<'q>) -> Residue<'q> {
        let fq = &self.fq;
        let computed = witness.computed_slots();
        let live_pairs = computed.div_ceil(2);
        if live_pairs == 0 {
            return fq.zero();
        }
        let equations = witness.equations();
        let e_in = weights.e_in();
        let e_out = weights.e_out();
        let in_len = e_in.len();
        let add_pair = |sums: &mut [[ResidueSum<'q>; 2]],
                        (even, odd): ([u64; MAX_VIEWS], [u64; MAX_VIEWS]),
                        weight| {
            for (e, signs) in sums.iter_mut().enumerate() {
                let (a0, b0) = witness.left_right(&even, e);
                let (a1, b1) = witness.left_right(&odd, e);
                let product = recipe::rank_one_leading(&IntegerDifferences, [a0, a1], [b0, b1]);
                let (da, db) = (product.left, product.right);
                let sum = &mut signs[usize::from((da < 0) != (db < 0))];
                let (da, db) = (da.unsigned_abs(), db.unsigned_abs());
                match da.checked_mul(db) {
                    Some(product) => match u64::try_from(product) {
                        Ok(product) => sum.fmadd_u64(weight, product),
                        Err(_) => sum.fmadd_u128(weight, product),
                    },
                    None => sum.fmadd_u128(fq.mul(weight, fq.reduce_u128(da)), db),
                }
            }
        };
        if e_out.len() == 1 {
            let empty = || vec![[ResidueSum::default(), ResidueSum::default()]; equations];
            let mut sums = if computed < 1024 {
                let mut sums = empty();
                for (pair, &weight) in e_in.iter().enumerate().take(computed / 2) {
                    add_pair(
                        &mut sums,
                        (witness.views(2 * pair), witness.views(2 * pair + 1)),
                        weight,
                    );
                }
                sums
            } else {
                witness
                    .view_pairs()
                    .zip(e_in)
                    .fold(empty, |mut sums, (pair, &weight)| {
                        add_pair(&mut sums, pair, weight);
                        sums
                    })
                    .reduce(empty, |mut left, right| {
                        for (left, right) in left.iter_mut().zip(right) {
                            for (left, right) in left.iter_mut().zip(right) {
                                left.merge(right);
                            }
                        }
                        left
                    })
            };
            if let Some(pair) = witness.boundary_pair() {
                add_pair(&mut sums, pair, e_in[computed / 2]);
            }
            let [lead] = self
                .combine(sums.into_iter().map(|[positive, negative]| {
                    [fq.sub(positive.reduce(fq), negative.reduce(fq))]
                }));
            if e_out[0] == fq.one() {
                lead
            } else {
                fq.mul(e_out[0], lead)
            }
        } else {
            let live_outer = live_pairs.div_ceil(in_len);
            let dummy = witness.dummy_array();
            let empty_state = || {
                (
                    vec![ProductSum::default(); equations],
                    vec![[ResidueSum::default(); 2]; equations],
                )
            };
            let run_outer = |mut state: (Vec<ProductSum<'q>>, Vec<[ResidueSum<'q>; 2]>),
                             o: usize| {
                let (outer, inner) = &mut state;
                inner.fill([ResidueSum::default(); 2]);
                let base = o * in_len;
                let count = (live_pairs - base).min(in_len);
                for (i, &w_in) in e_in.iter().enumerate().take(count) {
                    let pair = base + i;
                    let even = witness.views(2 * pair);
                    let odd = if 2 * pair + 1 < computed {
                        witness.views(2 * pair + 1)
                    } else {
                        dummy
                    };
                    add_pair(inner, (even, odd), w_in);
                }
                let w_out = e_out[o];
                for (dst, [pos, neg]) in outer.iter_mut().zip(inner.iter().copied()) {
                    dst.add(w_out, fq.sub(pos.reduce(fq), neg.reduce(fq)));
                }
                state
            };
            let (outer, _) = if live_pairs < 512 {
                (0..live_outer).fold(empty_state(), run_outer)
            } else {
                (0..live_outer)
                    .into_par_iter()
                    .fold(empty_state, run_outer)
                    .reduce(empty_state, |mut left, right| {
                        for (left, right) in left.0.iter_mut().zip(right.0) {
                            left.merge(right);
                        }
                        left
                    })
            };
            let [lead] = self.combine(outer.into_iter().map(|sum| [sum.reduce(fq)]));
            lead
        }
    }

    /// `sum_e eta_e` of the [`Terms`] sums over every block and point pair:
    /// the selected endpoint and leading coefficient. Integer blocks use zero
    /// at either endpoint, preserving terminal rejection of invalid witnesses.
    fn sums(&self, terms: Terms) -> [Residue<'q>; 2] {
        let fq = &self.fq;
        let mut total = self.point_sums(terms);
        for block in &self.blocks {
            let sums = match &block.values {
                BlockValues::Dummy(_) | BlockValues::Linear { .. } => continue,
                BlockValues::Integers(witness) => {
                    [fq.zero(), self.integer_lead(witness, &block.weights)]
                }
                BlockValues::Residues(tables) => {
                    let sums = fq.run_lazy(RoundSums {
                        fq: *fq,
                        weights: &block.weights,
                        tables,
                        terms,
                    });
                    self.combine(sums.iter().map(|sum| sum.map(|sum| sum.reduce(fq))))
                }
            };
            total = [0, 1].map(|k| fq.add(total[k], sums[k]));
        }
        total
    }

    /// The [`Terms`] sums over the point pairs, each pair `p` weighted by
    /// `eq(tau_>j, p)`.
    fn point_sums(&self, terms: Terms) -> [Residue<'q>; 2] {
        let fq = &self.fq;
        let rest = self
            .challenges
            .tau
            .get(self.bound.len() + 1..)
            .unwrap_or_default();
        let mut total = [fq.zero(); 2];
        for (pair, even, odd) in pairs(&self.points) {
            let (even, odd) = (values(even), values(odd));
            let zero = [fq.zero(); 3];
            let at = |side: &[[Residue<'q>; 3]], e: usize| side.get(e).copied().unwrap_or(zero);
            let sums = (0..even.len().max(odd.len())).map(|e| {
                let ([a0, b0, c0], [a1, b1, c1]) = (at(even, e), at(odd, e));
                let ops = PrimeRecipe(fq);
                [
                    recipe::rank_one_endpoint(&ops, [a0, a1], [b0, b1], [c0, c1], terms.endpoint()),
                    recipe::rank_one_leading(&ops, [a0, a1], [b0, b1]).evaluate(&ops),
                ]
            });
            let weight = eq_at_index(fq, rest, pair);
            let sum = self.combine(sums);
            total = [0, 1].map(|k| fq.add(total[k], fq.mul(weight, sum[k])));
        }
        total
    }

    /// `sum_e eta_e s_e` per component over the equations `sums` covers.
    fn combine<const K: usize>(
        &self,
        sums: impl Iterator<Item = [Residue<'q>; K]>,
    ) -> [Residue<'q>; K] {
        let fq = &self.fq;
        self.challenges
            .eta
            .iter()
            .zip(sums)
            .fold([fq.zero(); K], |total, (&eta, sum)| {
                std::array::from_fn(|k| fq.add(total[k], fq.mul(eta, sum[k])))
            })
    }
    fn fold_points_and_promote(&mut self, r: Residue<'q>) -> Result<(), ProverError> {
        let fq = self.fq;
        self.next_points.clear();
        let mut points = self.points.drain(..).peekable();
        while let Some((index, point)) = points.next() {
            let (even, odd) = if index & 1 == 1 {
                (None, point)
            } else {
                match points.next_if(|(next, _)| *next == index + 1) {
                    Some((_, odd)) => (Some(point), odd),
                    None => (Some(point), Vec::new()),
                }
            };
            self.next_points.push((
                index >> 1,
                fold_point(&fq, even.unwrap_or_default(), odd, r),
            ));
        }
        drop(points);
        std::mem::swap(&mut self.points, &mut self.next_points);

        let bound = self.bound.len();
        let done = self
            .blocks
            .extract_if(.., |block| block.log_capacity == bound);
        let mut joined = false;
        for block in done {
            let values = match block.values {
                BlockValues::Residues(tables) => tables.first_point()?,
                BlockValues::Dummy(point) => point,
                BlockValues::Linear {
                    witness,
                    first,
                    fixed,
                } => {
                    vec![linear_point(&fq, witness, first, fixed, &self.bound)]
                }
                BlockValues::Integers(_) => return Err(ProverError::Shape),
            };
            if let Some(offset) = block.paired_offset {
                self.points.push((offset >> bound, values.clone()));
            }
            self.points.push((block.offset >> bound, values));
            joined = true;
        }
        if joined {
            self.points.sort_unstable_by_key(|&(index, _)| index);
        }
        Ok(())
    }
}

impl<'q> QuadraticRounds<'q> for Zerocheck<'_, 'q> {
    fn coefficients(
        &mut self,
        round: usize,
        claim: Residue<'q>,
    ) -> Result<[Residue<'q>; 3], ProverError> {
        let fq = self.fq;
        let tau = self.challenges.tau[round];
        let (endpoint, lead) = if let Ok(inverse_coordinate) = fq.inverse(tau) {
            let [value, lead] = self.sums(Terms::Nodes);
            (
                EqEndpoint::Zero {
                    value,
                    inverse_coordinate,
                },
                lead,
            )
        } else {
            let [value, lead] = self.sums(Terms::Endpoint);
            (EqEndpoint::One { value }, lead)
        };
        Ok(recipe::fq_zerocheck(
            &PrimeRecipe(&fq),
            tau,
            claim,
            endpoint,
            lead,
        ))
    }

    fn bind(&mut self, r: Residue<'q>) -> Result<(), ProverError> {
        let fq = self.fq;
        self.bound.push(r);
        for block in &mut self.blocks {
            match &mut block.values {
                BlockValues::Dummy(_) | BlockValues::Linear { .. } => continue,
                BlockValues::Integers(witness) => {
                    let pairs = block.weights.len();
                    block.values = BlockValues::Residues(
                        fq.run_lazy(Materialize::new(&fq, witness, pairs, r))?,
                    );
                }
                BlockValues::Residues(tables) => {
                    for column in tables.0.iter_mut().flatten() {
                        column.fold(&fq, &mut self.scratch[0], r)?;
                    }
                }
            }
            block.weights.halve(&fq)?;
        }
        self.fold_points_and_promote(r)
    }

    /// Fuses binding `r` into every active block with accumulating the next
    /// round's zerocheck sums directly from registers using [`SplitEq`].
    fn bind_and_coefficients(
        &mut self,
        r: Residue<'q>,
        round: usize,
        claim: Residue<'q>,
    ) -> Result<[Residue<'q>; 3], ProverError> {
        let fq = self.fq;
        let tau = self.challenges.tau[round];
        let inverse = fq.inverse(tau);
        let terms = if inverse.is_ok() {
            Terms::Nodes
        } else {
            Terms::Endpoint
        };
        self.bound.push(r);
        let bound = self.bound.len();
        let eta = &self.challenges.eta;
        let mut total = [fq.zero(); 2];
        for block in &mut self.blocks {
            if matches!(
                block.values,
                BlockValues::Dummy(_) | BlockValues::Linear { .. }
            ) {
                continue;
            }
            if block.log_capacity == bound {
                match &mut block.values {
                    BlockValues::Integers(witness) => {
                        let pairs = block.weights.len();
                        block.values = BlockValues::Residues(
                            fq.run_lazy(Materialize::new(&fq, witness, pairs, r))?,
                        );
                    }
                    BlockValues::Residues(tables) => {
                        for column in tables.0.iter_mut().flatten() {
                            column.fold(&fq, &mut self.scratch[0], r)?;
                        }
                    }
                    BlockValues::Dummy(_) | BlockValues::Linear { .. } => {}
                }
                block.weights.halve(&fq)?;
                continue;
            }
            let pairs = block.weights.len();
            block.weights.halve(&fq)?;
            let sums = match &mut block.values {
                BlockValues::Integers(witness) => {
                    let (tables, sums) = fq.run_lazy(MaterializeAndSum::new(
                        &fq,
                        witness,
                        pairs,
                        r,
                        &block.weights,
                        terms,
                    ))?;
                    block.values = BlockValues::Residues(tables);
                    sums
                }
                BlockValues::Residues(tables) => fq.run_lazy(FoldAndSum {
                    fq,
                    tables,
                    scratch: &mut self.scratch,
                    weights: &block.weights,
                    r,
                    terms,
                })?,
                BlockValues::Dummy(_) | BlockValues::Linear { .. } => continue,
            };
            let block_sum = eta
                .iter()
                .zip(sums.iter().map(|s| s.map(|sum| sum.reduce(&fq))))
                .fold([fq.zero(); 2], |acc, (&e, s)| {
                    [
                        fq.add(acc[0], fq.mul(e, s[0])),
                        fq.add(acc[1], fq.mul(e, s[1])),
                    ]
                });
            total = [
                fq.add(total[0], block_sum[0]),
                fq.add(total[1], block_sum[1]),
            ];
        }
        self.fold_points_and_promote(r)?;
        let point_sum = self.point_sums(terms);
        total = [
            fq.add(total[0], point_sum[0]),
            fq.add(total[1], point_sum[1]),
        ];
        let [value, lead] = total;
        let endpoint = match inverse {
            Ok(inverse_coordinate) => EqEndpoint::Zero {
                value,
                inverse_coordinate,
            },
            Err(_) => EqEndpoint::One { value },
        };
        Ok(recipe::fq_zerocheck(
            &PrimeRecipe(&fq),
            tau,
            claim,
            endpoint,
            lead,
        ))
    }
}

/// A point's values, none for an absent point.
fn values<'a, 'q>(values: Option<&'a Vec<[Residue<'q>; 3]>>) -> &'a [[Residue<'q>; 3]] {
    values.map(Vec::as_slice).unwrap_or_default()
}

/// The values of two neighbouring points, bound at `r`, in the longer
/// point's buffer, so folding allocates nothing.
fn fold_point<'q>(
    fq: &ProofPrime<'q>,
    even: Vec<[Residue<'q>; 3]>,
    odd: Vec<[Residue<'q>; 3]>,
    r: Residue<'q>,
) -> Vec<[Residue<'q>; 3]> {
    let zero = [fq.zero(); 3];
    let bind = |low: [Residue<'q>; 3], high: [Residue<'q>; 3]| {
        [0, 1, 2].map(|k| {
            affine(
                low[k],
                high[k],
                r,
                |a, b| fq.add(a, b),
                |a, b| fq.sub(a, b),
                |a, b| fq.mul(a, b),
            )
        })
    };
    if even.len() >= odd.len() {
        let mut out = even;
        for (e, low) in out.iter_mut().enumerate() {
            *low = bind(*low, odd.get(e).copied().unwrap_or(zero));
        }
        out
    } else {
        let mut out = odd;
        for (e, high) in out.iter_mut().enumerate() {
            *high = bind(even.get(e).copied().unwrap_or(zero), *high);
        }
        out
    }
}

/// With one constant factor and C = AB on the cube, every partial binding
/// preserves C = AB. Only the other factor needs a multilinear evaluation.
fn linear_point<'q>(
    fq: &ProofPrime<'q>,
    witness: &BlockWitness<'q, '_>,
    first: usize,
    fixed: usize,
    point: &[Residue<'q>],
) -> [Residue<'q>; 3] {
    let weights = SplitEq::new(fq, fq.one(), point);
    let inner = weights.e_in();
    let rows = witness.product_rows();
    let varying = weights
        .e_out()
        .par_iter()
        .enumerate()
        .map(|(tile, &scale)| {
            let mut sum = ResidueSum::default();
            let start = first + tile * inner.len();
            if let Some(rows) = rows {
                for (&weight, row) in inner.iter().zip(&rows[start..start + inner.len()]) {
                    sum.fmadd_u64(weight, row[1 - fixed]);
                }
            } else {
                for (i, &weight) in inner.iter().enumerate() {
                    sum.fmadd_u64(weight, witness.views(start + i)[1 - fixed]);
                }
            }
            fq.mul(scale, sum.reduce(fq))
        })
        .reduce(|| fq.zero(), |a, b| fq.add(a, b));
    let constant = fq.from_u64(witness.first_views()[fixed]);
    let mut result = [varying, varying, fq.mul(varying, constant)];
    result[fixed] = constant;
    result
}

/// A one-slot block's `[A_e, B_e, C_e]`.
fn integer_point<'q>(fq: &ProofPrime<'q>, witness: &BlockWitness<'q, '_>) -> Vec<[Residue<'q>; 3]> {
    (0..witness.equations())
        .map(|e| {
            let views = witness.first_views();
            let (a, b) = witness.left_right(&views, e);
            [
                signed(fq, a),
                signed(fq, b),
                witness.output_value(fq, &views, e),
            ]
        })
        .collect()
}

/// The residue of an integer.
fn signed<'q>(fq: &ProofPrime<'q>, value: i128) -> Residue<'q> {
    let magnitude = fq.reduce_u128(value.unsigned_abs());
    if value < 0 {
        fq.neg(magnitude)
    } else {
        magnitude
    }
}

/// The terms a round sums, per slot pair `(2p, 2p + 1)`.
#[derive(Clone, Copy)]
pub(super) enum Terms {
    /// `(A B - C)(2p)` and `dA dB`, for `q(0)` and the leading coefficient.
    Nodes,
    /// `(A B - C)(2p + 1)` and `dA dB`, for `q(1)` and the leading coefficient.
    Endpoint,
}

impl Terms {
    fn endpoint(self) -> Endpoint {
        match self {
            Self::Nodes => Endpoint::Zero,
            Self::Endpoint => Endpoint::One,
        }
    }
}
