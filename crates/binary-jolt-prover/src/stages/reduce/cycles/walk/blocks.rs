//! A repeated block contributes once per distinct digit sequence while the low
//! variables bind. Its weight is the sum across occurrences. Once the block
//! has collapsed, restore the original order and each occurrence's own weight.

use binary_jolt_arith::{DigitZero, MAX_CHUNKS};
use binary_jolt_kernels::chunk_product::{
    BytecodeLane, MirrorLane, RamLane, WalkMessages, WalkValues,
};
use binary_jolt_kernels::round::{eq::eq_table, DenseProducts, ProductTerm};
use jolt_field::F128;
use jolt_kernel_algorithms::mem::purge_retained_memory;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use std::collections::BTreeMap;

const LOG_BLOCK: usize = 7;
const BLOCK: usize = 1 << LOG_BLOCK;
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
type Products = DenseProducts<{ MAX_CHUNKS + 2 }>;

pub(super) struct Dictionary {
    ids: Vec<usize>,
    examples: Vec<usize>,
}

impl Dictionary {
    pub(super) fn new(bc: &BytecodeLane, ram: &RamLane, mirror: &MirrorLane) -> Option<Self> {
        let groups = [&bc.group, &ram.group, &mirror.pos];
        let cycles = bc.group.cycles();
        let rounds = cycles.checked_ilog2()? as usize;
        let parts = bc.weight.parts();
        let points = [&bc.points, &ram.points, &mirror.points];
        if !cycles.is_power_of_two()
            || [bc.points.len(), ram.points.len()]
                .into_iter()
                .any(|n| !(1..=MAX_CHUNKS).contains(&n))
            || parts.cycles() != cycles
            || parts.capture()
            || ram.terms.len() != 2
            || ram.terms.iter().any(|term| term.point.len() != rounds)
            || mirror.r_3.len() != rounds
            || mirror.mu.is_empty()
            || groups.iter().zip(points).any(|(group, points)| {
                group.cycles() != cycles
                    || group
                        .widths()
                        .iter()
                        .copied()
                        .ne(points.iter().map(Vec::len))
            })
        {
            return None;
        }
        let columns = bc.points.len() + ram.points.len() + 2 * mirror.mu.len() + 3;
        let blocks = cycles / BLOCK;
        // The compressed bank may retain its capacity during expansion. Charge
        // both banks, up to nine weight vectors and the block IDs against the
        // retired input bytes plus 192 MiB. Avoid large banks even on long traces.
        let input: usize = groups.iter().map(|g| g.bytes().len()).sum();
        let budget = (input + (192 << 20)) / size_of::<F128>();
        let rows = budget.checked_sub(blocks * (columns + 10))? / columns;
        let limit = (blocks / 32).min((1 << rows.checked_ilog2()?) / BLOCK);
        if blocks < 256 || blocks * columns > (256 << 20) / size_of::<F128>() || limit == 0 {
            return None;
        }
        let key = |index: usize| {
            groups.map(|group| {
                let stride = group.widths().len() * BLOCK;
                &group.bytes()[index * stride..(index + 1) * stride]
            })
        };
        // Most distinct blocks differ in the first few digits. Ordered slice
        // comparisons stop there, while hashing reads all three groups.
        let mut known = BTreeMap::new();
        let mut examples = Vec::new();
        let mut ids = Vec::with_capacity(blocks);
        let mut insert = |index, known: &mut BTreeMap<_, _>| {
            let id = *known.entry(key(index)).or_insert_with(|| {
                examples.push(index);
                examples.len() - 1
            });
            (examples.len() <= limit).then_some(id)
        };
        for index in 0..2 * limit {
            ids.push(insert(index, &mut known)?);
        }
        let rest = (ids.len()..blocks)
            .into_par_iter()
            .map(|index| known.get(&key(index)).copied())
            .collect::<Vec<_>>();
        for found in rest {
            ids.push(match found {
                Some(id) => id,
                None => insert(ids.len(), &mut known)?,
            });
        }
        Some(Self { ids, examples })
    }
}

/// A separable contribution low[offset] * high[block] to a lane's weight.
struct Term {
    low: Vec<F128>,
    high: Vec<F128>,
}

impl Term {
    fn eq(point: &[F128], coefficient: F128) -> Self {
        let (low, high) = point.split_at(LOG_BLOCK);
        Self {
            low: eq_table(low, None),
            high: eq_table(high, Some(coefficient)),
        }
    }
}

struct Lane {
    products: Products,
    weights: Vec<Term>,
}

impl Lane {
    fn new(
        dictionary: &Dictionary,
        weights: Vec<Term>,
        digits: Vec<Vec<F128>>,
        mu: &[F128],
    ) -> Option<Self> {
        let mut weight = vec![ZERO; digits.first()?.len()];
        for term in &weights {
            let mut sums = vec![ZERO; dictionary.examples.len()];
            for (&id, &value) in dictionary.ids.iter().zip(&term.high) {
                sums[id] += value;
            }
            weight
                .par_chunks_exact_mut(BLOCK)
                .zip(sums)
                .for_each(|(row, sum)| {
                    for (value, &low) in row.iter_mut().zip(&term.low) {
                        *value += sum * low;
                    }
                });
        }
        let tables = std::iter::once(weight).chain(digits).collect();
        Some(Self {
            products: Self::products(tables, mu)?,
            weights,
        })
    }

    fn products(tables: Vec<Vec<F128>>, mu: &[F128]) -> Option<Products> {
        let terms = if mu.is_empty() {
            vec![ProductTerm {
                coefficient: ONE,
                factors: (0..tables.len()).collect(),
            }]
        } else {
            mu.iter()
                .enumerate()
                .map(|(index, &coefficient)| ProductTerm {
                    coefficient,
                    factors: vec![0, 1 + index, 1 + index + mu.len()],
                })
                .collect()
        };
        let rounds = tables[0].len().ilog2() as usize;
        Products::new(tables, terms, rounds).ok()
    }

    fn expand(
        &mut self,
        ids: &[usize],
        low_eq: &[F128],
        mu: &[F128],
    ) -> Result<(), SumcheckError<F128>> {
        let mut weight = vec![ZERO; ids.len()];
        for term in self.weights.drain(..) {
            let scale = low_eq
                .iter()
                .zip(term.low)
                .map(|(&eq, value)| eq * value)
                .sum::<F128>();
            weight
                .par_iter_mut()
                .zip(term.high)
                .for_each(|(w, value)| *w += scale * value);
        }
        let digits = self.products.device_view().0[1..]
            .par_iter()
            .map(|table| ids.iter().map(|&id| table[id]).collect())
            .collect::<Vec<_>>();
        self.products = Self::products(std::iter::once(weight).chain(digits).collect(), mu).ok_or(
            SumcheckError::MissingEvaluationSource {
                kind: "expanded cycle blocks",
            },
        )?;
        Ok(())
    }
}

pub(super) struct Repeated {
    lanes: [Lane; 3],
    ids: Vec<usize>,
    low: Vec<F128>,
    mu: Vec<F128>,
}

impl Repeated {
    pub(super) fn new(
        dictionary: Dictionary,
        bc: BytecodeLane,
        ram: RamLane,
        mirror: MirrorLane,
    ) -> Option<Self> {
        // Retain just one copy of each digit block before allocating field tables.
        let parts = bc.weight.parts();
        let points = [&bc.points, &ram.points, &mirror.points];
        let groups = [bc.group, ram.group, mirror.pos].map(|group| {
            let stride = group.widths().len() * BLOCK;
            let mut bytes = Vec::with_capacity(dictionary.examples.len() * stride);
            for &index in &dictionary.examples {
                bytes.extend_from_slice(&group.bytes()[index * stride..(index + 1) * stride]);
            }
            bytes
        });
        let length = dictionary.examples.len().next_power_of_two() * BLOCK;
        // A large dictionary can require new allocation sizes. Release the
        // retired groups before populating a bank larger than the expanded one.
        if length > dictionary.ids.len() {
            purge_retained_memory(parts.cycles().ilog2() as usize);
        }
        let mut direct = Vec::new();
        let mut flipped = Vec::new();
        let mut products = [Vec::new(), Vec::new()];
        for (lane, (group, points)) in groups.into_iter().zip(points).enumerate() {
            let stride = points.len();
            for (column, point) in points.iter().enumerate() {
                let table = eq_table(point, None);
                let gather = |flip: usize| {
                    let mut values = vec![ZERO; length];
                    values
                        .par_chunks_exact_mut(BLOCK)
                        .zip(group.par_chunks_exact(BLOCK * stride))
                        .for_each(|(dst, block)| {
                            for (value, &byte) in
                                dst.iter_mut().zip(block[column..].iter().step_by(stride))
                            {
                                *value = table[usize::from(byte) ^ flip];
                            }
                        });
                    values
                };
                let values = gather(0);
                if DigitZero::Affine.needs_mirror(point.len() as u8) {
                    direct.push(values.clone());
                    flipped.push(gather(table.len() - 1));
                }
                if let Some(product) = products.get_mut(lane) {
                    product.push(values);
                }
            }
        }
        if direct.len() != mirror.mu.len() {
            return None;
        }
        direct.extend(flipped);
        let mut bytecode = Vec::new();
        for item in parts.points() {
            let mut term = Term::eq(item.point, item.coefficient);
            if item.next {
                // The non-wrapping successor carries only the last low index
                // into the next block's first position.
                term.low.rotate_right(1);
                let mut carry = Term {
                    low: vec![ZERO; BLOCK],
                    high: term.high.clone(),
                };
                carry.low[0] = std::mem::replace(&mut term.low[0], ZERO);
                carry.high.rotate_right(1);
                carry.high[0] = ZERO;
                bytecode.push(carry);
            }
            bytecode.push(term);
        }
        for &(cycle, value) in parts.singletons() {
            let mut term = Term {
                low: vec![ZERO; BLOCK],
                high: vec![ZERO; dictionary.ids.len()],
            };
            term.low[cycle % BLOCK] = ONE;
            term.high[cycle / BLOCK] = value;
            bytecode.push(term);
        }
        let terms = ram
            .terms
            .iter()
            .map(|term| Term::eq(&term.point, term.coefficient))
            .collect();
        let [bc_digits, ram_digits] = products;
        let lanes = [
            Lane::new(&dictionary, bytecode, bc_digits, &[])?,
            Lane::new(&dictionary, terms, ram_digits, &[])?,
            Lane::new(
                &dictionary,
                vec![Term::eq(&mirror.r_3, ONE)],
                direct,
                &mirror.mu,
            )?,
        ];
        Some(Self {
            lanes,
            ids: dictionary.ids,
            low: Vec::new(),
            mu: mirror.mu.clone(),
        })
    }

    fn bind(&mut self, r: F128) -> Result<(), SumcheckError<F128>> {
        self.lanes
            .par_iter_mut()
            .try_for_each(|lane| lane.products.bind(r))
            .map_err(SumcheckError::backend)?;
        if self.low.len() < LOG_BLOCK {
            self.low.push(r);
            if self.low.len() == LOG_BLOCK {
                let low_eq = eq_table(&self.low, None);
                for (lane, mu) in self.lanes.iter_mut().zip([&[][..], &[], &self.mu]) {
                    lane.expand(&self.ids, &low_eq, mu)?;
                }
                self.ids = Vec::new();
            }
        }
        Ok(())
    }

    pub(super) fn prove_round(
        &mut self,
        bind: Option<F128>,
    ) -> Result<WalkMessages, SumcheckError<F128>> {
        if let Some(r) = bind {
            self.bind(r)?;
        }
        Ok(self
            .lanes
            .each_ref()
            .map(|lane| UnivariatePoly::new(lane.products.message())))
    }

    pub(super) fn finish_rounds(&mut self, bind: F128) -> Result<WalkValues, SumcheckError<F128>> {
        self.bind(bind)?;
        let [bc, ram, mirror] = self.lanes.each_ref().map(|lane| lane.products.values());
        let (direct, flips) = mirror[1..].split_at(self.mu.len());
        Ok(WalkValues {
            bytecode: (bc[0], bc[1..].to_vec()),
            ram: (ram[0], ram[1..].to_vec()),
            mirror: (mirror[0], direct.to_vec(), flips.to_vec()),
        })
    }
}
