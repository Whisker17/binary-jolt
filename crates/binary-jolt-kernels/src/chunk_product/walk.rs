//! The cycle reduction's bytecode product, RAM product and mirror test as one
//! walk: one lazily folded family over their chunks reads the source groups'
//! digits, and each round makes one pass over the cycle pairs that serves all
//! three lanes.

mod digits;
mod first;
mod lanes;
#[cfg(test)]
mod tests;
mod weight;

use super::host_dense::DenseSums;
use super::interpolation::coefficients_from_address_nodes;
use super::validation::check_address_points;
use super::{sum_messages, BytecodeWeightPlan, ChunkProductError, EqTerm, EqTermState, ZERO};
use crate::chunk_mirror::materialize::{bind_lazy_row_major, GroupedBranchTables, RowMajorSource};
use crate::chunk_mirror::{boolean_endpoint, FirstRound, MirrorRound, MAX_MIRROR_CHUNKS};
use crate::par::{piece_len, CycleChunks};
use crate::round::eq::{bind_eq, eq_table, split_eq};
use crate::round::RoundError;
use crate::source::PresentGroup;
use binary_jolt_arith::MAX_CHUNKS;
use digits::{ChunkDigits, ChunkGroupedTables};
use jolt_field::{Accumulator, F128Accumulator, Field, F128};
use jolt_kernel_algorithms::lazy_ra::{
    ChunkIndexSource, LazyFoldedRa, LazyRaBranches, LazyRaError, RetainedMemoryPolicy, RoundReader,
};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::SumcheckError;
use lanes::{bytecode_tile, mirror_tile, ram_tile, BlockSums, ChunkSums, Pair, RAM_TERMS};
use rayon::prelude::*;
use std::ops::Range;
use weight::{BytecodeWeightState, RoundWeights};

const MAX_COLUMNS: usize = 2 * MAX_MIRROR_CHUNKS;
/// Rows gathered before the lanes read them.
const TILE: usize = 8;

/// The bytecode read product `sum_j W(j) prod_c Ra_c(j)`.
pub struct BytecodeLane {
    pub group: PresentGroup,
    pub points: Vec<Vec<F128>>,
    pub weight: BytecodeWeightPlan,
}

/// The RAM read product under its read and value equality terms.
pub struct RamLane {
    pub group: PresentGroup,
    pub points: Vec<Vec<F128>>,
    pub terms: Vec<EqTerm>,
}

/// The mirror test over the bytecode chunks, the RAM chunks and the position
/// chunks, in that order. The product lanes' points serve their chunks.
pub struct MirrorLane {
    pub pos: PresentGroup,
    /// The position chunks' points.
    pub points: Vec<Vec<F128>>,
    /// One coefficient per certified chunk of the three groups.
    pub mu: Vec<F128>,
    pub r_3: Vec<F128>,
}

/// Each lane's evaluations at the final challenge point.
pub struct WalkValues {
    /// `(W(r'), [Ra_c(r')])` over the bytecode chunks.
    pub bytecode: (F128, Vec<F128>),
    /// The coefficient-weighted equality sum and `[Ra_c(r')]` over the RAM chunks.
    pub ram: (F128, Vec<F128>),
    /// `(eq(r_3, r'), [A_c(a_c, r')], [A_c(1 + a_c, r')])` over certified chunks.
    pub mirror: (F128, Vec<F128>, Vec<F128>),
}

/// One round message per lane: bytecode, RAM, mirror.
pub type WalkMessages = [UnivariatePoly<F128>; 3];

struct Mirror {
    /// The chunks with a nonzero coefficient, whose flipped columns carry it.
    chunks: Vec<(usize, usize)>,
    /// Each chunk's coefficient inverse, to unscale its flipped column.
    inverses: Vec<(usize, Option<F128>)>,
    eq: GruenSplitEqPolynomial<F128>,
    boolean_endpoint: F128,
}

enum State {
    Round(usize),
    LastBind,
    Failed,
}

/// Bytecode, RAM and mirror cycle sum-checks over shared chunk columns:
/// direct columns serve the address products and the certified subset pairs
/// with coefficient-scaled flips. One gather per row serves all three lanes.
/// Rows past the groups' common constant suffix enter each lane in closed
/// form.
pub struct ChunkCycleWalk {
    columns: LazyFoldedRa<F128, ChunkDigits>,
    first: Option<FirstRound>,
    weight: BytecodeWeightState,
    bytecode: (usize, F128),
    ram: (usize, F128),
    terms: Vec<EqTermState>,
    mirror: Mirror,
    prefix_cycles: usize,
    memory_policy: RetainedMemoryPolicy,
    log_t: usize,
    state: State,
}

fn walk(reason: &'static str) -> ChunkProductError {
    ChunkProductError::Walk { reason }
}

impl ChunkCycleWalk {
    /// Checks every lane's geometry against the shared cycles before building
    /// the chunk tables and split-eq bytecode weight state.
    pub fn new(
        bytecode: BytecodeLane,
        ram: RamLane,
        mirror: MirrorLane,
    ) -> Result<Self, ChunkProductError> {
        let d_bc = check_address_points(bytecode.group.widths(), &bytecode.points)?;
        let d_ram = check_address_points(ram.group.widths(), &ram.points)?;
        let pos = mirror.pos.widths().len();
        if mirror.points.len() != pos {
            return Err(ChunkProductError::PointCount {
                expected: pos,
                actual: mirror.points.len(),
            });
        }
        let chunks = d_bc + d_ram + pos;
        if chunks > MAX_MIRROR_CHUNKS {
            return Err(walk("too many shared chunks"));
        }
        let cycles = bytecode.group.cycles();
        if cycles < 2 || !cycles.is_power_of_two() {
            return Err(ChunkProductError::Cycles { cycles });
        }
        if ram.group.cycles() != cycles || mirror.pos.cycles() != cycles {
            return Err(walk("groups must share their cycles"));
        }
        let actual = bytecode.weight.parts().cycles();
        if actual != cycles {
            return Err(ChunkProductError::BytecodeCycles {
                expected: cycles,
                actual,
            });
        }
        if ram.terms.len() != RAM_TERMS {
            return Err(walk("the RAM lane takes a read and a value term"));
        }
        let log_t = cycles.ilog2() as usize;
        if mirror.r_3.len() != log_t {
            return Err(walk("the mirror cycle point must have log_t coordinates"));
        }
        let terms = ram
            .terms
            .into_iter()
            .enumerate()
            .map(|(term, input)| EqTermState::new(term, input, log_t))
            .collect::<Result<Vec<_>, _>>()?;
        for (column, (point, &width)) in mirror.points.iter().zip(mirror.pos.widths()).enumerate() {
            if point.len() != width {
                return Err(ChunkProductError::PointLength {
                    column: d_bc + d_ram + column,
                    expected: width,
                    actual: point.len(),
                });
            }
        }
        let digits = ChunkDigits::new(vec![bytecode.group, ram.group, mirror.pos], cycles);
        if mirror.mu.len() != digits.certified.len() {
            return Err(walk("mirror coefficients must match the certified chunks"));
        }
        let mut tables = Vec::with_capacity(chunks + mirror.mu.len());
        tables.extend(
            bytecode
                .points
                .iter()
                .chain(&ram.points)
                .chain(&mirror.points)
                .map(|point| eq_table(point, None)),
        );
        let tail = digits.tail();
        let product = |chunks: Range<usize>| -> F128 {
            chunks.map(|chunk| tables[chunk][tail[chunk]]).product()
        };
        let bytecode_product = product(0..d_bc);
        let ram_product = product(d_bc..d_bc + d_ram);
        let certified = digits.certified.iter().map(|&column| &tables[column]);
        let boolean_endpoint = boolean_endpoint(certified.clone(), &mirror.mu);
        let first = FirstRound::new(certified, &mirror.mu, cycles);
        let mut active = Vec::with_capacity(mirror.mu.len());
        let mut inverses = Vec::with_capacity(mirror.mu.len());
        for (&column, &mu) in digits.certified.iter().zip(&mirror.mu) {
            let inverse = mu.inverse();
            let flip = if inverse.is_some() {
                active.push((column, tables.len()));
                tables[column].iter().map(|&value| value * mu).collect()
            } else {
                tables[column].clone()
            };
            tables.push(flip);
            inverses.push((column, inverse));
        }
        let prefix_cycles = digits.constant_suffix_start();
        let weight = BytecodeWeightState::new(&bytecode.weight)?;
        Ok(Self {
            columns: LazyFoldedRa::try_new(tables, digits)?,
            first,
            weight,
            bytecode: (d_bc, bytecode_product),
            ram: (d_ram, ram_product),
            terms,
            mirror: Mirror {
                chunks: active,
                inverses,
                eq: split_eq(&mirror.r_3, None)?,
                boolean_endpoint,
            },
            prefix_cycles,
            memory_policy: RetainedMemoryPolicy::Purge,
            log_t,
            state: State::Round(0),
        })
    }

    /// Choose the allocator policy at the family's lazy-to-dense transition.
    pub fn with_memory_policy(mut self, policy: RetainedMemoryPolicy) -> Self {
        self.memory_policy = policy;
        self
    }

    pub fn num_rounds(&self) -> usize {
        self.log_t
    }

    /// Binds the previous challenge and returns each lane's message for
    /// `round`. `bytecode_claim` and `mirror_claim` are those lanes' running
    /// claims; the RAM terms carry their own.
    pub fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        bytecode_claim: F128,
        mirror_claim: F128,
    ) -> Result<WalkMessages, SumcheckError<F128>> {
        let State::Round(expected) = self.state else {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.log_t,
                got: round,
            });
        };
        if expected != round {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "walk previous challenge",
            });
        }
        self.state = State::Failed;
        if let Some(r) = bind {
            bind_lazy_row_major(&mut self.columns, r, self.memory_policy)
                .map_err(ChunkProductError::from)
                .map_err(SumcheckError::backend)?;
            self.weight.bind(r, round - 1)?;
            for term in &mut self.terms {
                term.bind(r)?;
            }
            bind_eq(&mut self.mirror.eq, r)?;
        }
        let first = self.first.take();
        let first = first.as_ref().zip(match &self.columns {
            LazyFoldedRa::Lazy(branches) => Some(branches),
            _ => None,
        });
        let mode = MirrorRound::of(&self.mirror.eq, first.is_some())?;
        let mut at_one = [false; RAM_TERMS];
        if self.ram.0 > 1 {
            for (at_one, term) in at_one.iter_mut().zip(&self.terms) {
                *at_one = term.reads_q_one()?;
            }
        }
        let block = self.mirror.eq.e_in_current_len();
        if self
            .terms
            .iter()
            .any(|term| term.eq.e_in_current_len() != block)
        {
            return Err(SumcheckError::backend(walk("equality blocks must agree")));
        }
        let round_weights = self
            .weight
            .round(round, block)
            .map_err(SumcheckError::backend)?;
        let geometry = CycleChunks::new(self.log_t, round + 1).map_err(SumcheckError::backend)?;
        let pairs = geometry.len();
        let prefix = self.prefix_cycles.div_ceil(1 << (round + 1));
        let polys = self.columns.num_polys();
        let grouped = if first.is_none() {
            match &self.columns {
                LazyFoldedRa::Lazy(branches) if branches.width() >= 2 => {
                    let source = branches.source();
                    let tables = GroupedBranchTables::build(
                        branches.tables(),
                        branches.width(),
                        2 * prefix,
                        None,
                        false,
                        |col| source.packed_complement_mask(col),
                    );
                    tables
                        .any_paired()
                        .then(|| (source, ChunkGroupedTables::from_grouped(source, tables)))
                }
                _ => None,
            }
        } else {
            None
        };
        let columns = self
            .columns
            .round_reader(2 * pairs, polys)
            .map_err(ChunkProductError::from)
            .map_err(SumcheckError::backend)?;
        let rows = Rows {
            columns,
            first,
            grouped: grouped.as_ref().map(|(source, tables)| (*source, tables)),
            d_bc: self.bytecode.0,
            d_ram: self.ram.0,
            chunks: &self.mirror.chunks,
            polys,
            ram_eq: [&self.terms[0].eq, &self.terms[1].eq],
            mirror_eq: &self.mirror.eq,
            mode,
            at_one,
            block,
        };
        let sums = rows.pass(&round_weights, geometry, prefix);
        let tail = round_weights.suffix_sums(prefix, pairs);
        let mut mirror = sums.mirror.map(Accumulator::reduce);
        if matches!(mode, MirrorRound::Linear(_) | MirrorRound::Singular) && prefix < pairs {
            let endpoint = self.mirror.eq.suffix_weight(prefix) * self.mirror.boolean_endpoint;
            mirror[0] += endpoint;
            mirror[2] += endpoint;
        }
        let mirror = mode.message(
            &self.mirror.eq,
            mirror,
            self.mirror.boolean_endpoint,
            mirror_claim,
            round,
        )?;
        let bytecode = self.bytecode_message(sums.bytecode, tail, bytecode_claim)?;
        let ram = self.ram_message(&sums.ram, &sums.at_one, prefix, round)?;
        self.state = if round + 1 == self.log_t {
            State::LastBind
        } else {
            State::Round(round + 1)
        };
        Ok([bytecode, ram, mirror])
    }

    /// Binds the last challenge and returns every lane's final evaluations.
    pub fn finish_rounds(&mut self, bind: F128) -> Result<WalkValues, SumcheckError<F128>> {
        if !matches!(self.state, State::LastBind) {
            self.state = State::Failed;
            return Err(SumcheckError::MissingEvaluationSource {
                kind: "walk final challenge",
            });
        }
        self.state = State::Failed;
        self.columns
            .bind_with_memory_policy(bind, self.memory_policy)
            .map_err(ChunkProductError::from)
            .map_err(SumcheckError::backend)?;
        self.weight.bind(bind, self.log_t - 1)?;
        let weight = self.weight.final_value();
        let ram_weight = self
            .terms
            .iter_mut()
            .map(|term| {
                bind_eq(&mut term.eq, bind)?;
                Ok(term.eq.current_scalar())
            })
            .sum::<Result<F128, RoundError>>()?;
        self.terms.clear();
        bind_eq(&mut self.mirror.eq, bind)?;
        let values = self
            .columns
            .final_values()
            .map_err(LazyRaError::from)
            .map_err(ChunkProductError::from)
            .map_err(SumcheckError::backend)?;
        let (direct, flipped) = values.split_at(values.len() - self.mirror.inverses.len());
        let (chunks, flips) = self
            .mirror
            .inverses
            .iter()
            .zip(flipped)
            .map(|(&(column, inverse), &flip)| {
                (direct[column], inverse.map_or(flip, |scale| flip * scale))
            })
            .unzip();
        let (d_bc, d_ram) = (self.bytecode.0, self.ram.0);
        Ok(WalkValues {
            bytecode: (weight, direct[..d_bc].to_vec()),
            ram: (ram_weight, direct[d_bc..d_bc + d_ram].to_vec()),
            mirror: (self.mirror.eq.current_scalar(), chunks, flips),
        })
    }

    fn bytecode_message(
        &self,
        sums: DenseSums,
        tail: [F128; 2],
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let (d, product) = self.bytecode;
        macro_rules! finish {
            ($($d:literal => $n:literal),*) => {
                match d {
                    $($d => sums.with_suffix::<$n>(product, tail).finish::<$d, $n>(),)*
                    _ => sums.with_suffix::<11>(product, tail).finish::<12, 11>(),
                }
            };
        }
        let s = finish!(
            1 => 0, 2 => 1, 3 => 2, 4 => 3, 5 => 4, 6 => 5, 7 => 6, 8 => 7, 9 => 8, 10 => 9, 11 => 10
        );
        let coefficients =
            coefficients_from_address_nodes(d + 1, s[0], s[1], claim + s[0], &s[2..=d])?;
        Ok(UnivariatePoly::new(coefficients))
    }

    /// `at_one` holds `q(1)` over the prefix for the terms whose recovery
    /// reads it, which the pass accumulated.
    fn ram_message(
        &mut self,
        sums: &[[F128Accumulator; MAX_CHUNKS]; RAM_TERMS],
        at_one: &[F128Accumulator; RAM_TERMS],
        prefix: usize,
        round: usize,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let (d, product) = self.ram;
        let nodes = d.saturating_sub(2);
        for ((term, sums), at_one) in self.terms.iter_mut().zip(sums).zip(at_one) {
            let mut sums = sums.map(Accumulator::reduce);
            let constant = product * term.eq.suffix_weight(prefix);
            // The suffix adds to every value of q and not to its leading coefficient.
            sums[0] += constant;
            for node in &mut sums[2..2 + nodes] {
                *node += constant;
            }
            let at_one = at_one.reduce() + constant;
            let _ = term.recover(d, &sums[..2 + nodes], round, |_| at_one)?;
        }
        Ok(sum_messages(
            d,
            self.terms.iter().filter_map(|term| term.message.as_ref()),
        ))
    }
}

/// What a pass reads per row.
struct Rows<'a> {
    columns: RoundReader<'a, F128, ChunkDigits>,
    /// The first round's pair tables and the unbound columns.
    first: Option<(&'a FirstRound, &'a LazyRaBranches<F128, ChunkDigits>)>,
    /// Grouped paired/direct tables for lazy rounds at width 2, 4, and 8.
    grouped: Option<(&'a ChunkDigits, &'a ChunkGroupedTables)>,
    d_bc: usize,
    d_ram: usize,
    chunks: &'a [(usize, usize)],
    polys: usize,
    ram_eq: [&'a GruenSplitEqPolynomial<F128>; RAM_TERMS],
    mirror_eq: &'a GruenSplitEqPolynomial<F128>,
    mode: MirrorRound<'a>,
    /// The RAM terms whose recovery reads `q(1)` this round.
    at_one: [bool; RAM_TERMS],
    block: usize,
}

impl Rows<'_> {
    /// Sums every lane over the active prefix `0..prefix` grouped by equality block.
    fn pass(&self, weights: &RoundWeights<'_>, geometry: CycleChunks, prefix: usize) -> ChunkSums {
        if prefix == 0 {
            return ChunkSums::default();
        }
        let pairs = geometry.len();
        let chunk_pairs = if pairs <= 1 << 16 {
            pairs.min(1024)
        } else {
            geometry.chunk_len()
        };
        let blocks_per_task = chunk_pairs
            .div_ceil(self.block)
            .max(piece_len(prefix.div_ceil(self.block)))
            .max(1);
        let prefix_blocks = prefix.div_ceil(self.block);
        let tasks = prefix_blocks.div_ceil(blocks_per_task);
        // A split of this reduction keeps its partial sums on the worker stack,
        // and a worker waiting for a stolen half runs other tasks above them,
        // so splits pile up. Boxed sums and an out-of-line leaf keep each split
        // to a few words.
        (0..tasks)
            .into_par_iter()
            .map(|task| {
                let first_block = task * blocks_per_task;
                let last_block = (first_block + blocks_per_task).min(prefix_blocks);
                self.task(weights, first_block..last_block, prefix)
            })
            .reduce_with(|mut left, right| {
                left.merge(&right);
                left
            })
            .map_or_else(ChunkSums::default, |sums| *sums)
    }

    #[inline(never)]
    fn task(
        &self,
        weights: &RoundWeights<'_>,
        blocks: Range<usize>,
        prefix: usize,
    ) -> Box<ChunkSums> {
        let mut sums = Box::<ChunkSums>::default();
        self.blocks(&mut sums, weights, blocks, prefix);
        sums
    }

    fn blocks(
        &self,
        sums: &mut ChunkSums,
        weights: &RoundWeights<'_>,
        blocks: Range<usize>,
        prefix: usize,
    ) {
        if let Some((first_round, branches)) = self.first {
            if (2..=12).contains(&self.d_bc)
                && (2..=12).contains(&self.d_ram)
                && branches.source().group_count() == 3
            {
                first::run_blocks(
                    sums,
                    first_round,
                    branches,
                    weights,
                    blocks,
                    prefix,
                    self.block,
                    self.d_bc,
                    self.d_ram,
                    self.ram_eq,
                    self.mirror_eq,
                    self.mode,
                    self.at_one,
                );
                return;
            }
        }
        let mut tile = [[(ZERO, ZERO); MAX_COLUMNS]; TILE];
        let mut tile_weights = [[ZERO; 2]; TILE];
        let polys = self.polys;
        let mirror_singular = matches!(self.mode, MirrorRound::Singular);
        for block in blocks {
            let block_start = block * self.block;
            let block_end = (block_start + self.block).min(prefix);
            let block_weights = weights.block(block);
            let mut block_sums = BlockSums::default();
            let mut row = block_start;
            while row < block_end {
                let len = (block_end - row).min(TILE);
                let tile = &mut tile[..len];
                let weights = &mut tile_weights[..len];
                let offset = row - block_start;
                block_weights.fill_tile(offset, weights);
                let mut leading = [ZERO; TILE];
                match (self.first, self.grouped) {
                    (Some((first, columns)), _) => {
                        for (offset, (values, leading)) in
                            tile.iter_mut().zip(&mut leading).enumerate()
                        {
                            *leading = columns.source().first_row(
                                row + offset,
                                self.d_bc + self.d_ram,
                                columns.tables(),
                                first.tables(),
                                &mut values[..],
                            );
                        }
                    }
                    (None, Some((source, grouped))) => {
                        source.gather_grouped_tile(grouped, row, polys, tile);
                    }
                    (None, None) => {
                        for (offset, values) in tile.iter_mut().enumerate() {
                            self.columns.lo_hi_all(row + offset, &mut values[..polys]);
                        }
                    }
                }
                self.lanes(
                    sums,
                    &mut block_sums,
                    tile,
                    &leading[..len],
                    weights,
                    offset,
                );
                row += len;
            }
            let outer = self.ram_eq.map(|eq| eq.e_out_current()[block]);
            sums.flush(
                block_sums,
                outer,
                self.mirror_eq.e_out_current()[block],
                self.d_ram.saturating_sub(2),
                self.at_one,
                mirror_singular,
            );
        }
        sums.run1.flush(&mut sums.bytecode);
        sums.run.flush(&mut sums.bytecode, self.bytecode_nodes());
    }

    /// The bytecode product's interior nodes.
    fn bytecode_nodes(&self) -> usize {
        self.d_bc - 1
    }

    fn lanes(
        &self,
        sums: &mut ChunkSums,
        block: &mut BlockSums,
        tile: &[[Pair; MAX_COLUMNS]],
        leading: &[F128],
        weights: &[[F128; 2]],
        offset: usize,
    ) {
        let inner = offset..offset + tile.len();
        let (bytecode, run1, run) = (&mut sums.bytecode, &mut sums.run1, &mut sums.run);
        // Up to eight columns the products fit the narrow slot arrays.
        match self.d_bc {
            1 => bytecode_tile::<1, 0, 9>(bytecode, run1, run, tile, weights),
            2 => bytecode_tile::<2, 1, 9>(bytecode, run1, run, tile, weights),
            3 => bytecode_tile::<3, 2, 9>(bytecode, run1, run, tile, weights),
            4 => bytecode_tile::<4, 3, 9>(bytecode, run1, run, tile, weights),
            5 => bytecode_tile::<5, 4, 9>(bytecode, run1, run, tile, weights),
            6 => bytecode_tile::<6, 5, 9>(bytecode, run1, run, tile, weights),
            7 => bytecode_tile::<7, 6, 9>(bytecode, run1, run, tile, weights),
            8 => bytecode_tile::<8, 7, 9>(bytecode, run1, run, tile, weights),
            9 => bytecode_tile::<9, 8, 13>(bytecode, run1, run, tile, weights),
            10 => bytecode_tile::<10, 9, 13>(bytecode, run1, run, tile, weights),
            11 => bytecode_tile::<11, 10, 13>(bytecode, run1, run, tile, weights),
            _ => bytecode_tile::<12, 11, 13>(bytecode, run1, run, tile, weights),
        }
        let (columns, at_one) = (self.d_bc, self.at_one);
        let ram = self.ram_eq.map(|eq| &eq.e_in_current()[inner.clone()]);
        let ram_high = &mut sums.ram_high;
        match self.d_ram {
            1 => ram_tile::<1, 0, 8>(block, ram_high, tile, columns, ram, at_one),
            2 => ram_tile::<2, 0, 8>(block, ram_high, tile, columns, ram, at_one),
            3 => ram_tile::<3, 1, 8>(block, ram_high, tile, columns, ram, at_one),
            4 => ram_tile::<4, 2, 8>(block, ram_high, tile, columns, ram, at_one),
            5 => ram_tile::<5, 3, 8>(block, ram_high, tile, columns, ram, at_one),
            6 => ram_tile::<6, 4, 8>(block, ram_high, tile, columns, ram, at_one),
            7 => ram_tile::<7, 5, 8>(block, ram_high, tile, columns, ram, at_one),
            8 => ram_tile::<8, 6, 8>(block, ram_high, tile, columns, ram, at_one),
            9 => ram_tile::<9, 7, 12>(block, ram_high, tile, columns, ram, at_one),
            10 => ram_tile::<10, 8, 12>(block, ram_high, tile, columns, ram, at_one),
            11 => ram_tile::<11, 9, 12>(block, ram_high, tile, columns, ram, at_one),
            _ => ram_tile::<12, 10, 12>(block, ram_high, tile, columns, ram, at_one),
        }
        let mirror = &self.mirror_eq.e_in_current()[inner];
        match self.mode {
            MirrorRound::Zero => {}
            MirrorRound::First => {
                for (&value, &weight) in leading.iter().zip(mirror) {
                    if value != ZERO {
                        block.mirror[1].fmadd(value, weight);
                    }
                }
            }
            MirrorRound::Linear(_) => {
                mirror_tile::<2>(block, &mut sums.mirror_cache, tile, self.chunks, mirror);
            }
            MirrorRound::Singular => {
                mirror_tile::<3>(block, &mut sums.mirror_cache, tile, self.chunks, mirror);
            }
        }
    }
}
