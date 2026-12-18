#![expect(clippy::unwrap_used, reason = "invalid test vectors must fail")]

use super::{montgomery, FoldedQueryLayout, PrimeConstants, QueryArgs, Shape, SUCCESS};
use crate::bitz::compact::folded::tests::{bind, cases, evaluate, lowered, Case};
use crate::bitz::query::bigint;
use binary_jolt_integer::Residue;
use binary_jolt_verifier::bitz::piop::{eq_at_index, rectangle_coefficients};

struct Trace {
    metadata: Vec<u128>,
    point: Vec<u128>,
    rounds: Vec<([u128; 2], Option<u128>)>,
    value: u128,
}

fn compare_with(
    edge_rho: bool,
    mut run: impl for<'q> FnMut(Case<'_, 'q>, &[Residue<'q>], Residue<'q>) -> Trace,
) {
    cases(|case| {
        let (fq, layout) = (case.fq, case.records.layout());
        assert!(layout.is_bigint());
        let q = fq.modulus().value();
        let edge = [fq.zero(), fq.one(), fq.reduce_u128(q - 1)];
        let draws: Vec<_> = (0..layout.log_slots() + 3 * layout.equation_slots())
            .map(|i| {
                if edge_rho {
                    edge[i % edge.len()]
                } else {
                    fq.reduce_u128(((i + 3) as u128) << 99 | (i + 9) as u128)
                }
            })
            .collect();
        let (rho, lambdas) = draws.split_at(layout.log_slots());
        let mut claim = fq.zero();
        // Uncovered positions stay zero, including gaps between rectangles.
        let mut cube = vec![[fq.zero(); 2]; 1 << layout.log_bits()];
        for rect in layout.rectangles() {
            let block = layout.blocks()[rect.block];
            let first = layout.rank_start(rect.block) as usize;
            let columns = rectangle_coefficients(fq, layout, rect, lambdas);
            let wide = block.bigint().map(|c| (case.rows(c.ordinal()), c.dummy()));
            for row in 0..1 << block.log_capacity {
                let eq = eq_at_index(fq, rho, block.offset + row as u64);
                let start = rect.offset as usize + row * columns.len();
                for (j, &c) in columns.iter().enumerate() {
                    let bit = rect.first_bit as usize + j;
                    let set = if bit >= block.kind.logical_bits() as usize {
                        false
                    } else if let Some((rows, dummy)) = &wide {
                        let words = rows
                            .get(first + row)
                            .copied()
                            .unwrap_or(dummy.logical_words());
                        words[bit / 64] >> (bit % 64) & 1 != 0
                    } else {
                        let stride = block.kind.logical_bits().div_ceil(8) as usize;
                        assert_eq!(block.opcode(), Some(case.m[0].opcode));
                        case.m[0]
                            .logical
                            .get(stride * (first + row) + bit / 8)
                            .is_some_and(|v| v >> (bit % 8) & 1 != 0)
                    };
                    let value = fq.from_u64(u64::from(set));
                    cube[start + j] = [eq * c, value];
                    claim += eq * c * value;
                }
            }
        }
        let actual = run(case, &draws, claim);
        let metadata = bigint::metadata(fq, layout, case.records.compact(), rho, lambdas).unwrap();
        assert_eq!(actual.metadata, metadata);
        assert_eq!(actual.point.len(), layout.log_bits());
        assert_eq!(actual.rounds.len(), actual.point.len());
        for (point, (wire, omitted)) in actual.point.into_iter().zip(actual.rounds) {
            let r = fq.from_canonical(point).unwrap();
            let mut poly = [fq.zero(); 3];
            for i in 0..cube.len() / 2 {
                let ([a, b], [c, d]) = (cube[2 * i], cube[2 * i + 1]);
                let (u, v) = (c - a, d - b);
                poly[0] += a * b;
                poly[1] += a * v + b * u;
                poly[2] += u * v;
                cube[i] = bind([a, b], [c, d], r);
            }
            cube.truncate(cube.len() / 2);
            let [a, b, c] = poly;
            assert_eq!(wire, [a, c].map(|x| fq.to_canonical(x)));
            if let Some(x) = omitted {
                assert_eq!(x, fq.to_canonical(b));
            }
            claim = evaluate(poly, r);
        }
        let [w, value] = cube[0];
        assert_eq!(actual.value, fq.to_canonical(value));
        assert_eq!(claim, w * value);
    });
}

unsafe extern "C" {
    fn binary_jolt_bitz_query_host(args: *const QueryArgs);
}

fn run_host<'q>(case: Case<'_, 'q>, inputs: &[Residue<'q>], edge_point: bool) -> Trace {
    let (fq, m) = (case.fq, case.records);
    let mut shape = Shape::new(0, 1, Vec::new());
    let g = FoldedQueryLayout::declare(&mut shape, m.layout(), m.compact())
        .unwrap()
        .geom;
    assert!(g.tiles.is_power_of_two() && (1..=32).contains(&g.tiles));
    assert!(m.compact().rectangles.len() * g.tiles <= 4095);
    let (primary, secondary) = m.pack_fixture(case.m, case.x).unwrap();
    let draws: Vec<_> = inputs.iter().map(|&r| montgomery(fq, r)).collect();
    let mut metadata = vec![u128::MAX; g.wide_metadata];
    let mut scratch = [g.class_weights, g.bank, g.workspace].map(|n| vec![0u128; n]);
    let mut result = [0u128; 2];
    let descriptors = lowered(fq, m);
    let mut p = [0; 12];
    p[0] = primary.as_ptr() as u64;
    p[1..5].copy_from_slice(&descriptors.each_ref().map(|v| v.as_ptr() as u64));
    p[5] = draws.as_ptr() as u64;
    p[6..9].copy_from_slice(&scratch.each_mut().map(|v| v.as_mut_ptr() as u64));
    p[9] = result.as_mut_ptr() as u64;
    p[10] = secondary.as_ref().map_or(0, |v| v.as_ptr() as u64);
    p[11] = metadata.as_mut_ptr() as u64;
    let q = fq.modulus().value();
    let edge = [0, 1, q - 1];
    let point: Vec<_> = (0..g.log_bits)
        .map(|i| {
            if edge_point {
                edge[i % edge.len()]
            } else {
                17 + i as u128
            }
        })
        .collect();
    let mut rounds = Vec::new();
    let constants = PrimeConstants::new(fq.modulus());
    for r in 0..=g.log_bits {
        let prev = r
            .checked_sub(1)
            .map(|i| montgomery(fq, fq.from_canonical(point[i]).unwrap()));
        let ptr = prev.as_ref().map_or(0, |v| std::ptr::from_ref(v) as u64);
        let status = g.passes(r, constants, p, ptr, |args| {
            // SAFETY: all buffers have the planned lengths and the call is synchronous.
            unsafe { binary_jolt_bitz_query_host(args) };
            SUCCESS
        });
        assert_eq!(status, SUCCESS);
        if r < g.log_bits {
            rounds.push((result, None));
        }
    }
    Trace {
        metadata,
        point,
        rounds,
        value: result[0],
    }
}

// keep: (c) compare the device header's passes to Boolean sums.
#[test]
fn folded_bigint_query_matches_cpu() {
    compare_with(false, |case, inputs, _| run_host(case, inputs, false));
}

// keep: (c) boundary rho and challenges in {0, 1, q - 1} verify complementary subtraction and PrimeBitSum carries.
#[test]
fn folded_bigint_query_boundary_rho_matches_cpu() {
    compare_with(true, |case, inputs, _| run_host(case, inputs, true));
}

// keep: (c) capture the complete inner transcript and compare every coefficient and the final MLE.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA device"]
fn native_folded_bigint_query_matches_cpu() {
    use super::{QueryProducer, RecordMetadata};
    use crate::bitz::compact::folded::tests::{execute, raw, Runner};
    let mut runner = Runner::new();
    compare_with(false, |case, draws, claim| {
        let fq = case.fq;
        let (rho, lambdas) = draws.split_at(case.records.layout().log_slots());
        let declare = |s: &mut Shape, m: &RecordMetadata| {
            FoldedQueryLayout::declare(s, m.layout(), m.compact()).unwrap()
        };
        runner.run(case, false, declare, |query, ctx, tables, m, plan| {
            let kernel = query
                .stage(ctx, fq, (tables, m), rho, lambdas, claim)
                .unwrap();
            let producer = QueryProducer(&kernel, kernel.tables());
            let run = execute(ctx, fq, plan, &producer, claim, m.layout().log_bits(), 1);
            let metadata = raw(kernel.metadata.as_ref().unwrap().to_host().unwrap());
            let mut rounds = Vec::new();
            for msg in run.rounds {
                let wire = raw(msg.compressed).try_into().unwrap();
                rounds.push((wire, Some(msg.omitted.to_raw())));
            }
            Trace {
                metadata,
                point: raw(run.squeezed),
                rounds,
                value: run.computed.last().unwrap().to_raw(),
            }
        })
    });
}
