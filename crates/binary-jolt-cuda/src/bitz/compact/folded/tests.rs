#![expect(clippy::unwrap_used, reason = "invalid test vectors must fail")]

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, ProofPrime, Residue as Fq};
use binary_jolt_kernels::round::recipe::{self, Additive, Arithmetic, Constants, EqEndpoint};
use binary_jolt_verifier::bitz::piop::{
    eq_at_index, equation_form, BigintCounts, InField, IntegerLayout, OuterChallenges,
    RecordCounts, Side,
};
use binary_jolt_verifier::bitz::plan::{plan_bigint_records, Part, Rectangle};

use super::{CompactArgs, FoldedZerocheckLayout, RecordMetadata};
use crate::bitz::compact::{CompactClassInput, CompactSource, PackedBigintClassInput as WideInput};
use crate::device::Shape;
#[cfg(feature = "cuda")]
use jolt_field::F128;

mod descriptor;
#[cfg(feature = "cuda")]
mod native;
mod portable;
#[cfg(feature = "cuda")]
pub(crate) use native::{execute, Runner};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Single,
    First,
    Second,
    Replay,
}

#[derive(Clone, Copy)]
pub(crate) struct Case<'a, 'q> {
    pub(crate) fq: &'a ProofPrime<'q>,
    pub(crate) records: &'a RecordMetadata,
    pub(crate) m: &'a [CompactClassInput<'a>],
    pub(crate) x: &'a [WideInput<'a>],
    #[cfg(feature = "cuda")]
    step: Step,
}

pub(crate) const SOURCE: CompactSource = CompactSource {
    epoch: 1,
    source_id: 7,
    trace_rows: 1 << 16,
};

impl<'a> Case<'a, '_> {
    pub(crate) fn rows(self, ordinal: usize) -> &'a [&'a [u64]] {
        self.x.iter().find(|x| x.ordinal == ordinal).unwrap().rows
    }
}

impl Step {
    #[cfg(feature = "cuda")]
    fn source(self) -> CompactSource {
        let epoch = match self {
            Self::Single | Self::First => 1,
            Self::Second => 2,
            Self::Replay => 4, // The empty generation uses epoch 3.
        };
        CompactSource { epoch, ..SOURCE }
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn raw(v: Vec<F128>) -> Vec<u128> {
    v.into_iter().map(|x| x.to_raw()).collect()
}

pub(crate) const A: BigintCounts = [7, 0, 0, 0, 0, 0, 0, 0, 0, 0];
pub(crate) const B: BigintCounts = [5, 0, 0, 0, 0, 0, 0, 0, 0, 0];

pub(crate) fn layout_for(counts: &BigintCounts, mul_rows: u64) -> IntegerLayout {
    let mut m = RecordCounts::default();
    m[MOpcode::MUL as usize] = mul_rows;
    let mut plan = plan_bigint_records(&m, counts, 16).unwrap().unwrap().layout;
    if counts[8] == 1 {
        plan.log_N = 11;
        plan.rectangles = [(10, 0), (8, 1024), (0, 1280)]
            .map(|(bit, offset)| Rectangle {
                class: plan.rectangles[0].class,
                part: Part::Bit(bit),
                size: 1 << bit,
                offset,
            })
            .to_vec();
    }
    IntegerLayout::from_bigint_plan(&m, counts, &plan).unwrap()
}

pub(crate) fn cases(mut run: impl FnMut(Case<'_, '_>)) {
    let bytes: Vec<_> = (3..=5u64)
        .flat_map(|a| [a, 5, 5 * a, 0])
        .flat_map(u64::to_le_bytes)
        .collect();
    let mul = [CompactClassInput {
        opcode: MOpcode::MUL,
        logical: &bytes,
        cycles: &[0, 1, 2],
    }];
    let cycles: Vec<_> = (4..261).collect();
    let single = |i| std::array::from_fn(|j| u64::from(i == j));
    let singles = (0..10).map(|i| (single(i), false, Step::Single));
    for (counts, mixed, step) in singles.chain([
        ([3, 0, 0, 0, 0, 0, 0, 0, 0, 0], false, Step::Single),
        ([0, 0, 0, 0, 0, 0, 0, 0, 3, 2], false, Step::Single),
        ([31, 32, 33, 0, 0, 0, 1, 3, 5, 7], true, Step::Single),
        ([0, 0, 0, 255, 256, 257, 0, 0, 0, 0], true, Step::Single),
        (A, true, Step::First),
        (B, true, Step::Second),
        (A, true, Step::Replay),
    ]) {
        let m = &mul[..usize::from(mixed)];
        let layout = layout_for(&counts, 3 * u64::from(mixed));
        let mut encoded = Vec::new();
        for (class, block) in layout.bigint_blocks() {
            let mut rows = Vec::new();
            for i in 0..block.records {
                let mut a = [u64::MAX; 4];
                a[0] -= i + if step == Step::Second { 17 } else { 0 };
                if counts[0] == 3 {
                    a = [0; 4];
                }
                let record = if class.flavour().is_inverse() {
                    class.encode_invmod_words(&[2 + i, 0, 0, 0])
                } else {
                    class.encode_mulmod_words(&a, &a)
                };
                rows.push(record.unwrap());
            }
            encoded.push(rows);
        }
        let words: Vec<Vec<_>> = encoded
            .iter()
            .map(|rows| rows.iter().map(|r| r.logical_words()).collect())
            .collect();
        let mut x = Vec::new();
        for ((class, _), rows) in layout.bigint_blocks().zip(&words) {
            let ordinal = class.ordinal();
            let cycles = &cycles[..rows.len()];
            x.push(WideInput {
                ordinal,
                rows,
                cycles,
            });
        }
        let q = match step {
            Step::Replay => (1 << 127) - 1,
            Step::Second | Step::Single if mixed => u128::MAX - 158,
            _ => (1 << 118) - 5,
        };
        let modulus = Modulus::new(q).unwrap();
        modulus
            .with_lease(|fq| {
                let records = RecordMetadata::new(&fq, &layout).unwrap();
                run(Case {
                    fq: &fq,
                    records: &records,
                    m,
                    x: &x,
                    #[cfg(feature = "cuda")]
                    step,
                });
            })
            .unwrap();
    }
}

unsafe extern "C" {
    fn binary_jolt_bitz_compact_host(args: *const CompactArgs);
}

pub(crate) fn lowered(fq: &ProofPrime<'_>, meta: &RecordMetadata) -> [Vec<u64>; 4] {
    let mut tables = meta.descriptors().map(<[u64]>::to_vec);
    let (recipes, jobs) = meta.recipe();
    let mut pointers = tables.each_mut().map(|v| v.as_mut_ptr() as u64);
    pointers[3] = recipes.as_ptr() as u64;
    let args = super::recipe_request(fq, jobs, pointers);
    // SAFETY: the recipe addresses writable copies of its own descriptor tables.
    unsafe { binary_jolt_bitz_compact_host(&raw const args) };
    tables
}

pub(crate) fn bind<'q, const N: usize>(a: [Fq<'q>; N], b: [Fq<'q>; N], r: Fq<'q>) -> [Fq<'q>; N] {
    std::array::from_fn(|i| a[i] + r * (b[i] - a[i]))
}

pub(crate) fn evaluate<'q>([a, b, c]: [Fq<'q>; 3], r: Fq<'q>) -> Fq<'q> {
    a + r * (b + r * c)
}

#[derive(Default)]
struct Receipt {
    initial: Vec<u128>,
    first: Vec<u128>,
    second: Vec<u128>,
    statistics: Vec<u128>,
    polynomials: Vec<[u128; 3]>,
    terminals: Vec<u128>,
}

fn oracle<'q>(case: Case<'_, 'q>, ch: &OuterChallenges<'q>, rho: &[Fq<'q>]) -> Receipt {
    let mut checked = Receipt::default();
    let fq = *case.fq;
    let layout = case.records.layout();
    let mut dense = vec![vec![[fq.zero(); 3]; 1 << layout.log_slots()]; layout.equation_slots()];
    let mont = |v| fq.to_canonical(v * fq.radix());
    for (index, block) in layout.blocks().iter().enumerate() {
        let first = layout.rank_start(index) as usize;
        let live = block.records as usize;
        let start = block.offset as usize;
        for (table, equation) in dense.iter_mut().zip(block.kind.equations()) {
            let rows = &mut table[start..start + (1 << block.log_capacity)];
            let mut dummy = [fq.zero(); 3];
            if let Some(class) = block.kind.bigint() {
                let forms =
                    Side::ALL.map(|s| equation_form(equation, s).unwrap().lower(&InField(&fq)));
                let eval = |words: &[u64]| {
                    forms.each_ref().map(|form| {
                        let read = |slice| class.read_slice(words, slice);
                        form.eval_with(read, |sum, &k, x| sum + k * fq.from_u64(x))
                            .unwrap()
                    })
                };
                dummy = eval(class.dummy().logical_words());
                rows[live..].fill(dummy);
                for (row, words) in rows[..live]
                    .iter_mut()
                    .zip(&case.rows(class.ordinal())[first..first + live])
                {
                    *row = eval(words);
                    checked.initial.extend(row.map(mont));
                }
                checked.initial.extend(dummy.map(mont));
            } else {
                for (a, row) in (3 + first as u64..).zip(&mut rows[..live]) {
                    *row = [a, 5, 5 * a].map(|v| fq.from_u64(v));
                }
            }
            for (depth, bank) in [(1, &mut checked.first), (2, &mut checked.second)] {
                if let Some(point) = rho.get(..depth) {
                    let width = 1 << depth;
                    for pack in rows.chunks(width).take(live.div_ceil(width)) {
                        let mut triple = [fq.zero(); 3];
                        for (i, row) in pack.iter().enumerate() {
                            let weight = eq_at_index(&fq, point, block.offset + i as u64);
                            for (out, &value) in triple.iter_mut().zip(row) {
                                *out += value * weight;
                            }
                        }
                        bank.extend(triple.map(mont));
                    }
                    bank.extend(dummy.map(mont));
                }
            }
        }
    }
    let mut claim = fq.zero();
    for (round, &r) in rho.iter().enumerate() {
        let tau = ch.tau[round];
        let inverse = fq.inverse(tau);
        let mut endpoint = fq.zero();
        let mut lead = fq.zero();
        for (column, &eta) in dense.iter_mut().zip(&ch.eta) {
            for i in 0..column.len() / 2 {
                let (lo, hi) = (column[2 * i], column[2 * i + 1]);
                let scale = eta * eq_at_index(&fq, &ch.tau[round + 1..], i as u64);
                let [a, b, c] = if inverse.is_err() { hi } else { lo };
                endpoint += scale * (a * b - c);
                lead += scale * (hi[0] - lo[0]) * (hi[1] - lo[1]);
                column[i] = bind(lo, hi, r);
            }
            column.truncate(column.len() / 2);
        }
        let end = match inverse {
            Ok(inverse_coordinate) => EqEndpoint::Zero {
                value: endpoint,
                inverse_coordinate,
            },
            Err(_) => EqEndpoint::One { value: endpoint },
        };
        let poly @ [a, b, c] = recipe::fq_zerocheck(&PrimeRecipe(&fq), tau, claim, end, lead);
        assert_eq!(c, lead);
        assert_eq!(if inverse.is_err() { a + b + c } else { a }, endpoint);
        assert_eq!(a + tau * (b + c), claim);
        let canonical = |v| fq.to_canonical(v);
        checked.statistics.extend([endpoint, lead].map(canonical));
        checked.polynomials.push(poly.map(canonical));
        claim = evaluate(poly, r);
    }
    let expected: Vec<_> = dense.into_iter().flat_map(|v| v[0]).collect();
    checked.terminals = expected.into_iter().map(|v| fq.to_canonical(v)).collect();
    checked
}

fn check(native: bool) {
    #[cfg(feature = "cuda")]
    let mut runner = Runner::new();
    cases(|case| {
        let (fq, meta, layout) = (case.fq, case.records, case.records.layout());
        let tau = |i: usize| fq.from_u64(if i.is_multiple_of(3) { 0 } else { i as u64 + 3 });
        let eta = |i: usize| fq.from_u64(1 + 7 * i as u64);
        let ch = OuterChallenges {
            tau: (0..layout.log_slots()).map(tau).collect(),
            eta: (0..layout.equation_slots()).map(eta).collect(),
        };
        let mut shape = Shape::new(0, 1, Vec::new());
        let stage = FoldedZerocheckLayout::declare(&mut shape, layout, meta).unwrap();
        let rows = case.x.iter().map(|v| v.rows.len()).sum::<usize>()
            + layout
                .blocks()
                .iter()
                .filter(|block| block.kind.is_bigint())
                .count();
        assert_eq!(meta.initial_words(), 6 * rows);
        assert_eq!(stage.lengths[1..3], meta.bank_words());
        if native {
            #[cfg(feature = "cuda")]
            native::compare(&mut runner, case, &ch);
        } else {
            let rho: Vec<_> = (0..layout.log_slots())
                .map(|i| fq.from_u64(i as u64 + 11))
                .collect();
            let expected = oracle(case, &ch, &rho);
            let actual = portable::run(case, &stage, &ch, &rho);
            assert_eq!(actual.initial, expected.initial);
            assert_eq!(actual.first, expected.first);
            assert_eq!(actual.second, expected.second);
            assert_eq!(actual.statistics, expected.statistics);
            assert_eq!(actual.polynomials, expected.polynomials);
            assert_eq!(actual.terminals, expected.terminals);
        }
    });
}

// keep: (c) Class dummies, sparse blocks and partial pairs agree with dense polynomial evaluation.
#[test]
fn compact_bigint_forms_and_rounds_match_cpu() {
    check(false);
}

// keep: (d) The captured producer must emit exactly the compact wire and terminal packet.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA device"]
fn native_folded_bigint_zerocheck_matches_cpu() {
    check(true);
}

struct PrimeRecipe<'a, 'q>(&'a ProofPrime<'q>);

impl<'q> Additive for PrimeRecipe<'_, 'q> {
    type Value = Fq<'q>;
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
