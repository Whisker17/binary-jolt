use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::Equation;
use binary_jolt_integer::{ProofPrime, Residue, ResidueSum};
use binary_jolt_isa::BigintOperation;
use binary_jolt_verifier::bitz::piop::{
    block_weight, equation_form, InField, OuterChallenges, Rectangle, Side,
};
use rayon::prelude::*;
use std::ops::Range;

use super::{
    Block, BlockValues, BlockWitness, ProverError, SplitEq, Tables, TailColumn, Zerocheck,
};
use crate::bitz::witness::{PackedLogical, ViewFragment};

struct Form<'q> {
    terms: Vec<(Residue<'q>, Range<usize>)>,
    reads: Vec<ViewFragment>,
    constant: Residue<'q>,
}

impl<'q> Form<'q> {
    fn compile(
        fq: &ProofPrime<'q>,
        class: &BigintClass,
        equation: &Equation,
        rectangles: &[Rectangle],
    ) -> Result<[Self; 3], ProverError> {
        let [left, right, output] = Side::ALL.map(|side| {
            let form = equation_form(equation, side).ok_or(ProverError::Shape)?;
            let lowered = form.lower_wide(&InField(fq));
            let mut reads = Vec::with_capacity(lowered.slices.len());
            let terms = lowered.slices.into_iter().map(|(coefficient, slice)| {
                let span = InField::bigint_slice_span(class, slice).ok_or(ProverError::Shape)?;
                let first = reads.len();
                reads.extend(ViewFragment::cover(
                    rectangles,
                    span.start as usize,
                    span.len(),
                ));
                Ok::<_, ProverError>((coefficient, first..reads.len()))
            });
            Ok::<_, ProverError>(Self {
                terms: terms.collect::<Result<_, _>>()?,
                reads,
                constant: lowered.constant,
            })
        });
        Ok([left?, right?, output?])
    }

    fn evaluate(&self, fq: &ProofPrime<'q>, logical: &PackedLogical, row: usize) -> Residue<'q> {
        let mut sum = ResidueSum::default();
        sum.add(self.constant);
        for (coefficient, range) in &self.terms {
            sum.fmadd_u64(
                *coefficient,
                logical.read_view(row, &self.reads[range.clone()]),
            );
        }
        sum.reduce(fq)
    }
}

impl<'q> Tables<'q> {
    fn bigint(
        fq: &ProofPrime<'q>,
        logical: &PackedLogical,
        index: usize,
    ) -> Result<Self, ProverError> {
        let block = logical
            .layout()
            .blocks()
            .get(index)
            .ok_or(ProverError::Shape)?;
        let class = block.bigint().ok_or(ProverError::Shape)?;
        let [main, guard] = class.equations();
        let rectangles: Vec<_> = logical
            .layout()
            .rectangles()
            .iter()
            .filter(|rectangle| rectangle.block == index)
            .copied()
            .collect();
        let main = Form::compile(fq, class, main, &rectangles)?;
        let guard = Form::compile(fq, class, guard, &rectangles)?;
        let capacity = 1 << block.log_capacity;
        let mut columns = [(); 6].map(|()| vec![fq.zero(); block.records as usize]);
        let [a, b, c, d, e, f] = &mut columns;
        (a, b, c, d, e, f)
            .into_par_iter()
            .enumerate()
            .for_each(|(slot, (a, b, c, d, e, f))| {
                for (out, form) in [a, b, c]
                    .into_iter()
                    .zip(&main)
                    .chain([d, e, f].into_iter().zip(&guard))
                {
                    *out = form.evaluate(fq, logical, slot);
                }
            });
        let [a, b, c, d, e, f] = columns;
        let tables =
            [[a, b, c], [d, e, f]]
                .into_iter()
                .zip([main, guard])
                .map(|(columns, forms)| {
                    let [a, b, c] = columns;
                    let [left, right, output] = forms;
                    let table = |prefix, form: Form<'q>| {
                        let live = block.records as usize;
                        let tail = if live < capacity {
                            form.evaluate(fq, logical, live)
                        } else {
                            fq.zero()
                        };
                        TailColumn::new(prefix, capacity, tail)
                    };
                    Ok([table(a, left)?, table(b, right)?, table(c, output)?])
                });
        Ok(Self(tables.collect::<Result<_, ProverError>>()?))
    }
}

impl<'w, 'q> Zerocheck<'w, 'q> {
    pub(in crate::bitz::piop) fn new_bigint(
        fq: ProofPrime<'q>,
        m: &'w [BlockWitness<'q, 'w>],
        logical: &PackedLogical,
        challenges: &'w OuterChallenges<'q>,
    ) -> Result<Self, ProverError> {
        let mut kernel = Self::new(fq, m, challenges);
        let layout = logical.layout();
        for (index, block) in layout.blocks().iter().enumerate() {
            let Some(class) = block.bigint() else {
                continue;
            };
            if block.records == 0 {
                // BigintClass::dummy satisfies 0 * 0 = 0 or 1 * 1 = 1 and the
                // same canonicality guard. Its constant span only contributes at the join.
                let value = match class.flavour().operation() {
                    BigintOperation::MulMod => fq.zero(),
                    BigintOperation::InvMod => fq.one(),
                };
                let dummy = vec![[value; 3], [fq.zero(), fq.one(), fq.zero()]];
                if block.log_capacity == 0 {
                    kernel.points.push((block.offset, dummy));
                } else {
                    kernel.blocks.push(Block {
                        log_capacity: block.log_capacity,
                        offset: block.offset,
                        paired_offset: None,
                        weights: SplitEq::empty(),
                        values: BlockValues::Dummy(dummy),
                    });
                }
                continue;
            }
            let tables = Tables::bigint(&fq, logical, index)?;
            if block.log_capacity == 0 {
                kernel.points.push((block.offset, tables.first_point()?));
            } else {
                let low = challenges
                    .tau
                    .get(1..block.log_capacity)
                    .unwrap_or_default();
                let scale = block_weight(&fq, &challenges.tau, block);
                kernel.blocks.push(Block {
                    log_capacity: block.log_capacity,
                    offset: block.offset,
                    paired_offset: None,
                    weights: SplitEq::new(&fq, scale, low),
                    values: BlockValues::Residues(tables),
                });
            }
        }
        kernel.points.sort_unstable_by_key(|&(index, _)| index);
        Ok(kernel)
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "the fixture selects a valid class and a prime"
    )]

    use super::{PackedLogical, Tables};
    use crate::bitz::piop::{BigintRows, Witness};
    use binary_jolt_arith::integer::bigint::{BigintInput, WideViewKind};
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::bitz::piop::IntegerLayout;
    use binary_jolt_verifier::bitz::plan::{BitzVersion, PrimeSource};
    use binary_jolt_verifier::bitz::prime;
    use jolt_transcript::prover_transcript;
    use num_bigint::BigUint;

    #[test]
    fn bigint_factors_match_integer_oracle_at_sampled_prime() {
        let layout = IntegerLayout::new_bigint(2).unwrap();
        let (class, _) = layout.bigint().unwrap();
        let high = BigUint::from(1u32) << class.width() as usize;
        let max = &high - 1u32;
        let record = class
            .encode(BigintInput::MulMod { a: &max, b: &max })
            .unwrap();
        let mut changed = record.logical_words().to_vec();
        let quotient_high = changed.last_mut().unwrap();
        assert_eq!(*quotient_high, 1);
        *quotient_high = 0;
        let slack = class
            .views()
            .iter()
            .find(|view| view.kind == WideViewKind::Slack)
            .unwrap();
        let slack_word = &mut changed[(slack.offset / u64::BITS) as usize];
        assert_eq!(*slack_word & 1, 0);
        *slack_word |= 1;
        let mut rows = BigintRows::fixture_classes();
        rows[0].push(record.logical_words()).unwrap();
        rows[0].push(&changed).unwrap();
        let logical = PackedLogical::new_bigint(&layout, &Witness::default(), &rows).unwrap();
        let source = PrimeSource::Sampled {
            r_max: 10,
            eighths: 2,
            low: 1 << 116,
            high: 1 << 118,
            projection_grind: 0,
        };
        let mut transcript = prover_transcript::<LaneKeccak>(&[1; 32], &7u64);
        let sampled = prime::prove(&mut transcript, source, &BitzVersion::DEFAULT.sampler).unwrap();
        let q = BigUint::from(sampled.modulus.value());
        let product = &max * &max;
        let products = [product.clone(), product - class.modulus() * high];
        sampled
            .modulus
            .with_lease(|fq| {
                let tables = Tables::bigint(&fq, &logical, 0).unwrap();
                for (slot, rhs) in products.iter().enumerate() {
                    let expected = [
                        &max % &q,
                        &max % &q,
                        rhs % &q,
                        BigUint::ZERO,
                        BigUint::from(1u32),
                        BigUint::from(slot),
                    ];
                    for (actual, expected) in tables.0.iter().flatten().zip(expected) {
                        assert_eq!(
                            BigUint::from(fq.to_canonical(actual.get(slot).unwrap())),
                            expected
                        );
                    }
                }
            })
            .unwrap();
    }
}
