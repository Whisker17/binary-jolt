//! The dense host model of the native batch: every factor at full length from
//! the verifier's own tables (`points::equality_table` and
//! `points::ChunkWeights`), each member's round polynomial on its own, and
//! the 256 columns at `r_6`. It shares no table with the device path but the
//! combined column weights, which follow the CPU Bits kernel.

use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use binary_jolt_transcript::schedule::{Failure, OpSink, ProducerInputs, RoundMessage};
use binary_jolt_verifier::points::{equality_table, ChunkWeights};
use binary_jolt_verifier::stages::reduce::cycles::chunk_mirror::flip;
use jolt_field::F128;

use super::{NativesInputs, NativesLayout, ScheduleError, MEMBERS};

/// The members' factors over the unbound cycles, and what each round produced.
pub struct NativesHost {
    log_t: usize,
    degree: usize,
    rows: Vec<BitsRow>,
    /// `E3`, `E4` and `E5`.
    eq: [Vec<F128>; 3],
    /// `A3` and `A5`: the combined column weights at each row.
    bits: [Vec<F128>; 2],
    /// The bytecode and RAM cycle weights `Wb` and `Wr`.
    weights: [Vec<F128>; 2],
    chunks: Vec<Vec<F128>>,
    flips: Vec<(usize, Vec<F128>)>,
    mu: Vec<F128>,
    sides: (usize, usize),
    rounds: Vec<[Vec<F128>; MEMBERS]>,
    columns: Vec<F128>,
}

impl NativesHost {
    /// Evaluates every factor at each of the `2^log_t` rows.
    pub fn new(
        layout: &NativesLayout,
        inputs: &NativesInputs<'_>,
        rows: &[BitsRow],
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        let log_t = layout.log_t();
        let points = inputs.points().filter(|p| p[0].len() == log_t);
        let points = points.ok_or_else(refuse)?;
        if rows.len() != 1 << log_t
            || !inputs.chunks_agree(layout)
            || inputs.mirror_challenges.mu.len() != inputs.mirror.chunks().len()
        {
            return Err(refuse());
        }
        let eq = points.map(|point| equality_table(point).map_err(|_| refuse()));
        let [e3, e4, e5] = eq;
        let eq = [e3?, e4?, e5?];
        let column_weights = inputs.column_weights().ok_or_else(refuse)?;
        let bits = column_weights.map(|weights| {
            rows.iter()
                .map(|row| {
                    (weights.iter().enumerate())
                        .filter(|(y, _)| (row[y / 64] >> (y % 64)) & 1 != 0)
                        .map(|(_, weight)| *weight)
                        .sum()
                })
                .collect()
        });
        let [router, read, val, entry, next] = inputs.bytecode.folds();
        let bytecode = (0..rows.len())
            .map(|t| {
                let last = match t.checked_sub(1) {
                    None => entry,
                    Some(previous) => next * eq[0][previous],
                };
                router * eq[0][t] + read * eq[1][t] + val * eq[2][t] + last
            })
            .collect();
        let (c_read, c_val) = (inputs.ram_challenges.read, inputs.ram_challenges.val);
        let ram = (0..rows.len())
            .map(|t| c_read * eq[1][t] + c_val * eq[2][t])
            .collect();
        let mut chunks = Vec::new();
        let mut flips = Vec::new();
        for (i, (chunk, point)) in inputs.direct_chunks().enumerate() {
            let at = |point: &[F128]| {
                let weights = ChunkWeights::new(*chunk, point).map_err(|_| refuse())?;
                Ok::<_, ScheduleError>(
                    rows.iter()
                        .map(|row| weights.evaluate_packed(row))
                        .collect(),
                )
            };
            chunks.push(at(point)?);
            if chunk.needs_mirror() {
                flips.push((i, at(&flip(point))?));
            }
        }
        Ok(Self {
            log_t,
            degree: layout.degree(),
            rows: rows.to_vec(),
            eq,
            bits,
            weights: [bytecode, ram],
            chunks,
            flips,
            mu: inputs.mirror_challenges.mu.clone(),
            sides: layout.sides(),
            rounds: Vec::new(),
            columns: Vec::new(),
        })
    }

    /// Each member's sum over the unbound cycles, in member order: the input
    /// claims of an honest batch.
    pub fn claims(&self) -> [F128; MEMBERS] {
        self.members().map(|poly| {
            let at_zero = poly.first().copied().unwrap_or_default();
            at_zero + poly.iter().copied().sum::<F128>()
        })
    }

    /// Each round's member polynomials, unscaled, in member order.
    pub fn rounds(&self) -> &[[Vec<F128>; MEMBERS]] {
        &self.rounds
    }

    /// The columns at `r_6`, once the first output is computed.
    pub fn columns(&self) -> &[F128] {
        &self.columns
    }

    fn bind(&mut self, r: F128) {
        let bind = |values: &mut Vec<F128>| {
            *values = values
                .chunks(2)
                .map(|pair| pair[0] + r * (pair[0] + pair[1]))
                .collect();
        };
        let leading = self
            .eq
            .iter_mut()
            .chain(&mut self.bits)
            .chain(&mut self.weights);
        leading.for_each(bind);
        self.chunks
            .iter_mut()
            .chain(self.flips.iter_mut().map(|(_, v)| v))
            .for_each(bind);
    }

    /// The four member polynomials over the current cycle pairs.
    fn members(&self) -> [Vec<F128>; MEMBERS] {
        let linear = |values: &[F128], i: usize| [values[2 * i], values[2 * i] + values[2 * i + 1]];
        let (bytecode, ram) = self.sides;
        let mut polys = [(); MEMBERS].map(|()| vec![F128::default(); self.degree + 1]);
        for i in 0..self.eq[0].len() / 2 {
            let e3 = linear(&self.eq[0], i);
            add_product(&mut polys[2], &e3, &linear(&self.bits[0], i));
            add_product(
                &mut polys[2],
                &linear(&self.eq[2], i),
                &linear(&self.bits[1], i),
            );
            for (member, range) in [(0, 0..bytecode), (1, bytecode..bytecode + ram)] {
                let mut product = linear(&self.weights[member], i).to_vec();
                for c in &self.chunks[range] {
                    product = multiply(&product, &linear(c, i));
                }
                add_product(&mut polys[member], &product, &[F128::from_raw(1)]);
            }
            let mut mirror = vec![F128::default(); 3];
            for ((chunk, f), mu) in self.flips.iter().zip(&self.mu) {
                let [c0, dc] = linear(&self.chunks[*chunk], i);
                add_product(&mut mirror, &[*mu * c0, *mu * dc], &linear(f, i));
            }
            add_product(&mut polys[3], &e3, &mirror);
        }
        polys
    }
}

impl OpSink for NativesHost {
    fn round_message(
        &mut self,
        round: u32,
        inputs: ProducerInputs<'_>,
    ) -> Result<RoundMessage, Failure> {
        let squeezed = inputs.recorded.squeezed;
        let round = round as usize;
        if round > 0 {
            let r = squeezed
                .get(MEMBERS + round - 1)
                .ok_or(Failure::UnsetValue)?;
            self.bind(*r);
        }
        let betas = squeezed.get(..MEMBERS).ok_or(Failure::UnsetValue)?;
        let members = self.members();
        let mut batched = vec![F128::default(); self.degree + 1];
        for (poly, beta) in members.iter().zip(betas) {
            add_product(&mut batched, poly, &[*beta]);
        }
        self.rounds.push(members);
        let mut compressed = vec![batched[0]];
        compressed.extend(&batched[2..]);
        Ok(RoundMessage {
            compressed,
            omitted: batched[1],
        })
    }

    fn computed_field(&mut self, _: u32, inputs: ProducerInputs<'_>) -> Result<F128, Failure> {
        let (squeezed, k) = (inputs.recorded.squeezed, inputs.recorded.computed.len());
        if k == 0 {
            let point = squeezed
                .get(MEMBERS..MEMBERS + self.log_t)
                .ok_or(Failure::UnsetValue)?;
            let eq = equality_table(point).map_err(|_| Failure::TableShape)?;
            self.columns = (0..SHEET_COLUMNS)
                .map(|y| {
                    (self.rows.iter().zip(&eq))
                        .filter(|(row, _)| (row[y / 64] >> (y % 64)) & 1 != 0)
                        .map(|(_, e)| *e)
                        .sum()
                })
                .collect();
        }
        self.columns.get(k).copied().ok_or(Failure::Sink)
    }
}

/// `a b` as coefficient vectors.
fn multiply(a: &[F128], b: &[F128]) -> Vec<F128> {
    let mut product = vec![F128::default(); a.len() + b.len() - 1];
    add_product(&mut product, a, b);
    product
}

/// `acc += a b` at the product's coefficients.
fn add_product(acc: &mut [F128], a: &[F128], b: &[F128]) {
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            acc[i + j] += x * y;
        }
    }
}
