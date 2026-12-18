use super::super::{montgomery, CompactOp, FqRoundForm};
use super::{
    binary_jolt_bitz_compact_host, evaluate, lowered, Case, CompactArgs, CompactClassInput,
    FoldedZerocheckLayout, Fq, IntegerLayout, MOpcode, Modulus, OuterChallenges, Receipt,
    RecordMetadata, Shape,
};
use crate::prime_word::{recipe_tests::binary_jolt_recipe_zerocheck, PrimeConstants, PrimeWord};

pub(super) fn run<'q>(
    case: Case<'_, 'q>,
    stage: &FoldedZerocheckLayout,
    ch: &OuterChallenges<'q>,
    rho: &[Fq<'q>],
) -> Receipt {
    let (fq, meta) = (case.fq, case.records);
    let mut trace = Receipt::default();
    let (primary, wide) = meta.pack_fixture(case.m, case.x).unwrap();
    let descriptors = lowered(fq, meta);
    let coords: Vec<_> = ch
        .tau
        .iter()
        .chain(&ch.eta)
        .map(|&v| montgomery(fq, v))
        .collect();
    trace.initial.resize(meta.initial_words(), u128::MAX);
    let [_, even, odd, eq, partials, _] = stage.lengths;
    let mut scratch = [even, odd, eq, partials].map(|n| vec![u128::MAX; n]);
    let mut result = vec![0u128; 3 * ch.eta.len()];
    let mut p = [0; 12];
    p[0] = primary.as_ptr() as u64;
    p[1..4].copy_from_slice(&descriptors.each_ref().map(|v| v.as_ptr() as u64)[..3]);
    p[4] = coords.as_ptr() as u64;
    p[5..9].copy_from_slice(&scratch.each_mut().map(|v| v.as_mut_ptr() as u64));
    p[9] = result.as_mut_ptr() as u64;
    p[10] = wide.as_ref().map_or(0, |w| w.as_ptr() as u64);
    p[11] = trace.initial.as_mut_ptr() as u64;
    let constants = PrimeConstants::new(fq.modulus());
    let mut claim = fq.zero();
    let word = |v| PrimeWord::new(fq.to_canonical(v));
    for (i, grid) in stage.grids.iter().enumerate() {
        let launch = |operation, tasks, endpoint_one, challenge| {
            let args = CompactArgs {
                constants,
                p,
                n: [
                    tasks,
                    meta.compact().blocks().len() as u64,
                    meta.equation_count() as u64,
                    ch.eta.len() as u64,
                    i as u64,
                    rho.len() as u64,
                    grid.inner,
                    grid.blocks(),
                ],
                challenge,
                operation,
                endpoint_one: u32::from(endpoint_one),
                challenge_slot: 0,
            };
            // SAFETY: each pass uses its planned grid and synchronous, disjoint host buffers.
            unsafe { binary_jolt_bitz_compact_host(&raw const args) };
        };
        let zero = PrimeWord::default();
        if i == 0 && !trace.initial.is_empty() {
            launch(
                CompactOp::WideForms,
                trace.initial.len() as u64 / 3,
                false,
                zero,
            );
        }
        let Some(&r) = rho.get(i) else {
            launch(CompactOp::Terminal, result.len() as u64, false, zero);
            break;
        };
        let tau = ch.tau[i];
        let at_one = matches!(FqRoundForm::outer(fq, tau), FqRoundForm::OuterZero);
        launch(CompactOp::Equality, grid.eq_tasks, false, zero);
        let op = if i == 0 {
            CompactOp::FirstRound
        } else {
            CompactOp::Round
        };
        launch(op, grid.round_tasks, at_one, zero);
        if grid.partial_blocks() != 0 {
            launch(CompactOp::Reduce, 2, false, zero);
        }
        trace.statistics.extend_from_slice(&result[..2]);
        let mut poly = [zero; 3];
        // SAFETY: each scalar is one canonical word and the recipe writes three coefficients.
        unsafe {
            binary_jolt_recipe_zerocheck(
                &raw const constants,
                at_one,
                &word(tau),
                &word(claim),
                &PrimeWord::new(result[0]),
                &word(fq.inverse(tau).unwrap_or_else(|_| fq.zero())),
                &PrimeWord::new(result[1]),
                poly.as_mut_ptr(),
            );
        }
        trace.polynomials.push(poly.map(PrimeWord::value));
        claim = evaluate(poly.map(|v| fq.from_canonical(v.value()).unwrap()), r);
        launch(CompactOp::Bind, grid.bind_tasks, false, montgomery(fq, r));
        if i == 0 {
            trace.first.clone_from(&scratch[1]);
        } else if i == 1 {
            trace.second.clone_from(&scratch[0]);
        }
        p.swap(5, 6);
    }
    trace.terminals = result;
    trace
}

// keep: (b) a nonzero nonunit must select the endpoint at one.
#[test]
fn compact_composite_round_uses_explicit_endpoint() {
    #[cfg(feature = "cuda")]
    use super::Step;
    Modulus::new((1 << 65) + 1)
        .unwrap()
        .with_lease(|fq| {
            let opcode = MOpcode::MUL;
            let layout = IntegerLayout::new(&std::array::from_fn(|i| {
                3 * u64::from(i == opcode as usize)
            }))
            .unwrap();
            let logical: Vec<_> = (1u64..=3)
                .flat_map(|a| [a, a + 1, a * (a + 1), 0])
                .flat_map(u64::to_le_bytes)
                .collect();
            let inputs = [CompactClassInput {
                opcode,
                logical: &logical,
                cycles: &[0, 1, 2],
            }];
            let records = RecordMetadata::new(&fq, &layout).unwrap();
            let stage = FoldedZerocheckLayout::declare(
                &mut Shape::new(0, 1, Vec::new()),
                &layout,
                &records,
            )
            .unwrap();
            let case = Case {
                fq: &fq,
                records: &records,
                m: &inputs,
                x: &[],
                #[cfg(feature = "cuda")]
                step: Step::Single,
            };
            let tau = fq.from_u64(3);
            assert!(!tau.is_zero() && fq.inverse(tau).is_err());
            let ch = OuterChallenges {
                tau: vec![fq.one(), tau],
                eta: vec![fq.one()],
            };
            let trace = run(case, &stage, &ch, &[fq.from_u64(11), fq.one()]);
            assert_eq!(trace.statistics[2], 30 * 40 + 120);
        })
        .unwrap();
}
