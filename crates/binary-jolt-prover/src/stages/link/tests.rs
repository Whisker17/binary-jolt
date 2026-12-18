#![expect(
    clippy::unwrap_used,
    reason = "component tests use valid fixed layouts"
)]

use super::{pointer_polynomial, prepare};
use crate::recorder::ClaimRecorder;
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use binary_jolt_verifier::stages::link::pointer::{
    MirrorCertificate, MirrorCoefficients, PointerFactor, PointerLayout,
};
use binary_jolt_verifier::stages::link::record::{RecordCheck, RecordGeometry};
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::{
    prove_batch, BatchMember, BatchPrelude, DegreeSchedule, ProveRounds, SequentialRounds,
};
use jolt_transcript::{protocol_tag, prover_transcript, Keccak};

pub(super) fn point(bits: usize, seed: u128) -> Vec<F128> {
    (0..bits)
        .map(|bit| F128::from_raw(seed + 37 * bit as u128))
        .collect()
}

pub(super) fn eq_index(point: &[F128], index: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(bit, &value)| {
            if index & (1 << bit) == 0 {
                F128::one() + value
            } else {
                value
            }
        })
        .product()
}

fn multilinear(table: &[F128], point: &[F128]) -> F128 {
    table
        .iter()
        .enumerate()
        .map(|(index, &value)| value * eq_index(point, index))
        .sum()
}

/// Run the actual round kernel against an independent defining sum, then
/// compare its bound reads with dense multilinear evaluations at the endpoint.
pub(super) fn run_member(relation: &RecordCheck, tables: Vec<Vec<F128>>, dense_sum: F128) {
    let mut kernel = prepare(relation, tables.clone()).unwrap();
    assert_eq!(kernel.initial_sum(), dense_sum, "{:?}", relation.relation());
    let challenges = point(relation.rounds(), 139);
    let mut claim = dense_sum;
    for (round, &challenge) in challenges.iter().enumerate() {
        let bind = round.checked_sub(1).map(|previous| challenges[previous]);
        let polynomial = kernel.prove_round(bind, round, claim).unwrap();
        assert_eq!(
            polynomial.evaluate(F128::zero()) + polynomial.evaluate(F128::one()),
            claim
        );
        assert!(polynomial.coefficients().len() <= relation.degrees()[round] + 1);
        claim = polynomial.evaluate(challenge);
    }
    if let Some(&last) = challenges.last() {
        kernel.finish_rounds(last).unwrap();
    }
    let endpoint = kernel.endpoint().unwrap();
    let dense_endpoint: Vec<_> = tables
        .iter()
        .map(|table| multilinear(table, &challenges))
        .collect();
    assert_eq!(endpoint, dense_endpoint);
    assert_eq!(relation.evaluate(&dense_endpoint).unwrap(), claim);
}

#[derive(Clone, Copy)]
struct Record {
    flags: [bool; 3],
    sigma: usize,
}

impl Record {
    fn flavour(flavour: usize, sigma: usize) -> Self {
        Self {
            flags: std::array::from_fn(|f| f == flavour),
            sigma,
        }
    }
    fn dead() -> Self {
        Self {
            flags: [false; 3],
            sigma: 0,
        }
    }
    fn flag(self, flavour: usize) -> F128 {
        F128::from_raw(u128::from(self.flags[flavour]))
    }
    fn live(self) -> F128 {
        self.flags
            .into_iter()
            .map(|bit| F128::from_raw(u128::from(bit)))
            .sum()
    }
}

/// All trace words and record forms are zero, isolating mode, flag, pointer
/// and parity coverage. The trace-side values are direct cycle-domain sums.
fn accepts(t: usize, slots: usize, records: &[Record], modes: &[[bool; 3]]) -> bool {
    let capacity = records.len().max(1).next_power_of_two();
    let calls = capacity.ilog2() as usize;
    let records: Vec<_> = records
        .iter()
        .copied()
        .chain(std::iter::repeat(Record::dead()))
        .take(capacity)
        .collect();
    let geometry = RecordGeometry::new(calls, slots).unwrap();
    let rows = capacity << slots;
    let r_link = point(geometry.rounds(), 19);
    let r_cycle = point(t, 83);
    let layout = PointerLayout::new(t).unwrap();
    let factor = if slots == 0 {
        PointerFactor::one_slot(&layout, &r_cycle).unwrap()
    } else {
        PointerFactor::two_slot(&layout, &r_cycle, F128::zero()).unwrap()
    };
    let pointer = pointer_polynomial(&factor).unwrap();
    let rho = [F128::from_raw(11), F128::from_raw(23), F128::from_raw(43)];
    let mut flags = vec![vec![F128::zero(); rows]; 3];
    let mut reads = vec![vec![F128::zero(); rows]; factor.reads().len()];
    let mut weights = [F128::zero(); 3];
    let mut count = F128::zero();
    let mut z_table = F128::zero();
    let mut z_trace = F128::zero();
    for row in 0..rows {
        let record = records[row >> slots];
        let slot = row & ((1 << slots) - 1);
        let cycle = record.sigma + slot;
        let eq_link = eq_index(&r_link, row);
        let phi = if cycle < 1 << t {
            eq_index(&r_cycle, cycle)
        } else {
            F128::zero()
        };
        let aux = layout.encode(record.sigma).unwrap();
        let row_factor = if slots == 0 {
            PointerFactor::one_slot(&layout, &r_cycle).unwrap()
        } else {
            PointerFactor::two_slot(&layout, &r_cycle, F128::from_raw(slot as u128)).unwrap()
        };
        for (table, read) in reads.iter_mut().zip(row_factor.reads()) {
            table[row] = read.evaluate(&aux).unwrap();
        }
        for f in 0..3 {
            flags[f][row] = record.flag(f);
            weights[f] += eq_link * record.flag(f) * phi;
            if cycle < 1 << t && modes[cycle][f] {
                z_trace += eq_link * record.flag(f);
            }
        }
        count += record.live() * phi;
        z_table += eq_link * record.live();
    }
    let eq_link: Vec<_> = (0..rows).map(|row| eq_index(&r_link, row)).collect();
    let weights_relation = RecordCheck::link_weights(geometry, &rho, &pointer).unwrap();
    let mut weight_tables = vec![eq_link.clone()];
    weight_tables.extend(flags.clone());
    weight_tables.extend(reads.clone());
    let weighted_sum: F128 = weights
        .iter()
        .zip(rho)
        .map(|(&weight, coefficient)| weight * coefficient)
        .sum();
    run_member(&weights_relation, weight_tables, weighted_sum);
    let count_relation = RecordCheck::link_count(geometry, 3, &pointer).unwrap();
    let mut count_tables = flags.clone();
    count_tables.extend(reads);
    run_member(&count_relation, count_tables, count);
    let table_relation = RecordCheck::link_table(
        geometry,
        3,
        [F128::zero(), F128::zero(), F128::zero(), F128::one()],
    )
    .unwrap();
    let mut table_tables = vec![eq_link];
    table_tables.extend(flags);
    table_tables.extend(vec![vec![F128::zero(); rows]; 9]);
    run_member(&table_relation, table_tables, z_table);
    let flag_beta = [F128::from_raw(17), F128::from_raw(29), F128::from_raw(61)];
    let flag_relation = RecordCheck::group_flags(calls, 3, &flag_beta).unwrap();
    let flag_point = &r_link[slots..];
    let mut flag_tables = vec![(0..capacity)
        .map(|g| eq_index(flag_point, g))
        .collect::<Vec<_>>()];
    flag_tables.extend((0..3).map(|f| records.iter().map(|record| record.flag(f)).collect()));
    let flag_sum: F128 = records
        .iter()
        .enumerate()
        .map(|(g, record)| {
            eq_index(flag_point, g)
                * (flag_beta[0] * record.flag(0) * record.flag(1)
                    + flag_beta[1] * record.flag(0) * record.flag(2)
                    + flag_beta[2] * record.flag(1) * record.flag(2))
        })
        .sum();
    run_member(&flag_relation, flag_tables, flag_sum);
    let cycle_count: F128 = modes
        .iter()
        .enumerate()
        .map(|(cycle, flags)| {
            eq_index(&r_cycle, cycle)
                * flags
                    .iter()
                    .map(|&flag| F128::from_raw(u128::from(flag)))
                    .sum::<F128>()
        })
        .sum();
    flag_sum == F128::zero() && count == cycle_count && z_trace == z_table
}

#[test]
fn exhaustive_one_slot_flags_and_modes() {
    for lane in 0..4 {
        for mode in 0..3 {
            let mut modes = vec![[false; 3]; 4];
            modes[lane][mode] = true;
            for mask in 0..8 {
                for sigma in 0..4 {
                    let record = Record {
                        flags: std::array::from_fn(|f| mask & (1 << f) != 0),
                        sigma,
                    };
                    assert_eq!(
                        accepts(2, 0, &[record], &modes),
                        sigma == lane && mask == 1 << mode,
                        "lane {lane} mode {mode} mask {mask} sigma {sigma}"
                    );
                }
            }
        }
    }
}

#[test]
fn exhaustive_pair_flags_and_modes() {
    for lane in 0..7 {
        for mode in 0..3 {
            let mut modes = vec![[false; 3]; 8];
            modes[lane][mode] = true;
            modes[lane + 1][mode] = true;
            for mask in 0..8 {
                for sigma in 0..8 {
                    let record = Record {
                        flags: std::array::from_fn(|f| mask & (1 << f) != 0),
                        sigma,
                    };
                    assert_eq!(
                        accepts(3, 1, &[record], &modes),
                        sigma == lane && mask == 1 << mode,
                        "lane {lane} mode {mode} mask {mask} sigma {sigma}"
                    );
                }
            }
        }
    }
}

#[test]
fn one_slot_coverage_parity_and_non_lane_rejection() {
    for t in [2, 3] {
        for lane in 0..1 << t {
            for mode in 0..3 {
                let mut modes = vec![[false; 3]; 1 << t];
                modes[lane][mode] = true;
                assert!(!accepts(t, 0, &[], &modes));
                let record = Record::flavour(mode, lane);
                assert!(!accepts(t, 0, &[record; 2], &modes));
                assert!(accepts(t, 0, &[record; 3], &modes));
                for non_lane in 0..1 << t {
                    if non_lane != lane {
                        assert!(!accepts(t, 0, &[Record::flavour(mode, non_lane)], &modes));
                    }
                }
            }
        }
    }
}

#[test]
fn pair_coverage_parity_straddling_and_overflow_rejection() {
    for t in [2, 3] {
        for lane in 0..(1 << t) - 1 {
            for mode in 0..3 {
                let mut modes = vec![[false; 3]; 1 << t];
                modes[lane][mode] = true;
                modes[lane + 1][mode] = true;
                let aligned = Record::flavour(mode, lane);
                assert!(!accepts(t, 1, &[], &modes));
                assert!(!accepts(t, 1, &[aligned; 2], &modes));
                assert!(accepts(t, 1, &[aligned; 3], &modes));
                assert!(!accepts(
                    t,
                    1,
                    &[aligned, Record::flavour(mode, lane + 1)],
                    &modes
                ));
                assert!(!accepts(
                    t,
                    1,
                    &[Record::flavour(mode, (1 << t) - 1)],
                    &modes
                ));
            }
        }
    }
}

#[test]
fn one_hot_members_match_dense_mirror_sums() {
    for t in [1, 2, 3, 5, 22] {
        let layout = PointerLayout::new(t).unwrap();
        let coefficients: Vec<_> = layout
            .chunks()
            .iter()
            .enumerate()
            .map(|(u, _)| MirrorCoefficients {
                mirror: Some(F128::from_raw(19 + u as u128 * 7)),
                padding: F128::from_raw(71 + u as u128 * 13),
            })
            .collect();
        let r_3 = point(t, 97);
        let factor = PointerFactor::one_slot(&layout, &r_3).unwrap();
        let certificate = MirrorCertificate::new(&layout, &factor, &r_3, coefficients).unwrap();
        let relation = RecordCheck::one_hot(2, &certificate).unwrap();
        let reads: Vec<_> = factor
            .reads()
            .iter()
            .chain(certificate.reads())
            .cloned()
            .collect();
        for malformed in 0..5 {
            let mut tables = vec![(0..4)
                .map(|g| eq_index(&point(2, 17), g))
                .collect::<Vec<_>>()];
            tables.extend(vec![vec![F128::zero(); 4]; reads.len() + 1]);
            let mut sum = F128::zero();
            for row in 0..4 {
                let mut aux = layout
                    .encode(if row == 0 { 0 } else { (1 << t) - 1 })
                    .unwrap();
                let used = if row == 0 { F128::zero() } else { F128::one() };
                if row == 1 && (1..=3).contains(&malformed) {
                    let chunk = &layout.chunks()[0];
                    aux[chunk.columns.clone()].fill(F128::zero());
                    let weight = match malformed {
                        1 => 0,
                        2 => 2,
                        _ => 3.min(chunk.columns.len()),
                    };
                    for v in 0..weight {
                        aux[chunk.columns.start + v] = F128::one();
                    }
                }
                if malformed == 4 && row == 0 {
                    aux = layout.encode(1).unwrap();
                }
                for (column, read) in reads.iter().enumerate() {
                    tables[1 + column][row] = read.evaluate(&aux).unwrap();
                }
                tables.last_mut().unwrap()[row] = used;
                let mut residual = F128::zero();
                for (chunk, beta) in layout.chunks().iter().zip(certificate.coefficients()) {
                    let r = &r_3[chunk.bits.clone()];
                    let mirrored: Vec<_> = r.iter().map(|&x| F128::one() + x).collect();
                    let target = r
                        .iter()
                        .fold(F128::one(), |acc, &x| acc * x * (F128::one() + x));
                    let (mut a, mut a_bar) = (F128::zero(), F128::zero());
                    for (digit, column) in chunk.columns.clone().enumerate() {
                        a += eq_index(r, digit) * aux[column];
                        a_bar += eq_index(&mirrored, digit) * aux[column];
                    }
                    residual += beta.mirror.unwrap_or_default() * (a * a_bar + target)
                        + (F128::one() + used)
                            * beta.padding
                            * (F128::one() + aux[chunk.columns.start]);
                }
                sum += tables[0][row] * residual;
            }
            run_member(&relation, tables, sum);
            assert_eq!(sum == F128::zero(), malformed == 0);
        }
    }
}

#[test]
fn pair_pointer_slot_degree_and_long_pointer_rounds() {
    let layout = PointerLayout::new(22).unwrap();
    let factor = PointerFactor::two_slot(&layout, &point(22, 79), F128::zero()).unwrap();
    let polynomial = pointer_polynomial(&factor).unwrap();
    let geometry = RecordGeometry::new(2, 1).unwrap();
    let relation = RecordCheck::link_weights(geometry, &[F128::from_raw(53)], &polynomial).unwrap();
    assert!(relation.degrees()[0] <= 3);
    assert_eq!(relation.degrees()[1..], [7, 7]);
    let r_link = point(3, 23);
    let r_cycle = point(22, 79);
    let mut tables = vec![
        (0..8).map(|row| eq_index(&r_link, row)).collect::<Vec<_>>(),
        vec![F128::one(); 8],
    ];
    tables.extend(vec![vec![F128::zero(); 8]; factor.reads().len()]);
    let mut sum = F128::zero();
    for row in 0..8 {
        let sigma = [0, 31, 1023, (1 << 22) - 1][row / 2];
        let slot = row & 1;
        let aux = layout.encode(sigma).unwrap();
        let reads =
            PointerFactor::two_slot(&layout, &r_cycle, F128::from_raw(slot as u128)).unwrap();
        for (column, read) in reads.reads().iter().enumerate() {
            tables[2 + column][row] = read.evaluate(&aux).unwrap();
        }
        if sigma + slot < 1 << 22 {
            sum += eq_index(&r_link, row) * F128::from_raw(53) * eq_index(&r_cycle, sigma + slot);
        }
    }
    run_member(&relation, tables, sum);
}

#[test]
fn identities_are_product_members_for_arbitrary_and_valid_claims() {
    for rounds in [0, 1, 3] {
        for valid in [false, true] {
            let rows = 1 << rounds;
            let equality: Vec<_> = (0..rows)
                .map(|row| eq_index(&point(rounds, 19), row))
                .collect();
            let a: Vec<_> = (0..rows)
                .map(|row| F128::from_raw(127 + 139 * row as u128))
                .collect();
            let b: Vec<_> = (0..rows)
                .map(|row| F128::from_raw(227 + 127 * row as u128))
                .collect();
            let p: Vec<_> = a
                .iter()
                .zip(&b)
                .map(|(&a, &b)| a * b + F128::from_raw(u128::from(!valid)))
                .collect();
            let gf_sum: F128 = (0..rows)
                .map(|row| equality[row] * (a[row] * b[row] + p[row]))
                .sum();
            run_member(
                &RecordCheck::gf_identity(rounds).unwrap(),
                vec![equality.clone(), a.clone(), b.clone(), p.clone()],
                gf_sum,
            );
            let cl_a: Vec<_> = (0..rows)
                .map(|row| F128::from_raw((1 << 63) + 127 + 139 * row as u128))
                .collect();
            let cl_b: Vec<_> = (0..rows)
                .map(|row| F128::from_raw((1 << 62) + 227 + 127 * row as u128))
                .collect();
            let products: Vec<_> = cl_a
                .iter()
                .zip(&cl_b)
                .map(|(&a, &b)| (a * b).to_raw())
                .collect();
            let lo: Vec<_> = products
                .iter()
                .map(|&raw| F128::from_raw((raw & u128::from(u64::MAX)) ^ u128::from(!valid)))
                .collect();
            let hi: Vec<_> = products
                .iter()
                .map(|&raw| F128::from_raw(raw >> 64))
                .collect();
            let cl_sum: F128 = (0..rows)
                .map(|row| {
                    equality[row]
                        * (cl_a[row] * cl_b[row]
                            + F128::from_raw(lo[row].to_raw() ^ (hi[row].to_raw() << 64)))
                })
                .sum();
            run_member(
                &RecordCheck::cl_identity(rounds).unwrap(),
                vec![equality, cl_a, cl_b, lo, hi],
                cl_sum,
            );
        }
    }
}

#[test]
fn unequal_tail_windows_use_protocol_zero_extension() {
    let relations = [
        RecordCheck::gf_identity(3).unwrap(),
        RecordCheck::cl_identity(1).unwrap(),
        RecordCheck::gf_identity(0).unwrap(),
    ];
    let mut kernels: Vec<_> = relations
        .iter()
        .enumerate()
        .map(|(member, relation)| {
            prepare(
                relation,
                (0..relation.columns().len())
                    .map(|column| {
                        (0..1 << relation.rounds())
                            .map(|row| {
                                F128::from_raw(
                                    13 + member as u128 * 53
                                        + column as u128 * 23
                                        + row as u128 * 17,
                                )
                            })
                            .collect()
                    })
                    .collect(),
            )
            .unwrap()
        })
        .collect();
    let members: Vec<_> = kernels
        .iter()
        .zip(&relations)
        .enumerate()
        .map(|(index, (kernel, relation))| BatchMember {
            input_claim: kernel.initial_sum(),
            coefficient: F128::from_raw(7 + index as u128 * 13),
            windows: vec![(3 - relation.rounds(), relation.rounds())],
        })
        .collect();
    let claimed_sum = members
        .iter()
        .map(|member| member.input_claim * member.coefficient)
        .sum();
    let mut prelude =
        BatchPrelude::try_new_scheduled(members, DegreeSchedule::binary_uniform(3, 3)).unwrap();
    prelude.claimed_sum = claimed_sum;
    let mut transcript =
        prover_transcript::<Keccak>(&protocol_tag(b"RecordCheck-tail-components"), b"");
    let mut recorder = ClaimRecorder::default();
    let mut refs: Vec<&mut dyn ProveRounds<F128>> = kernels
        .iter_mut()
        .map(|kernel| kernel as &mut dyn ProveRounds<F128>)
        .collect();
    let proved = prove_batch(
        &prelude,
        &mut refs,
        &mut SequentialRounds,
        &mut recorder,
        &mut transcript,
    )
    .unwrap();
    let mut expected = F128::zero();
    for (index, (relation, kernel)) in relations.iter().zip(&kernels).enumerate() {
        let scale = prelude
            .member_output_scale(index, &proved.challenges)
            .unwrap();
        let endpoint = relation.evaluate(&kernel.endpoint().unwrap()).unwrap();
        assert_eq!(proved.member_claims[index], scale * endpoint);
        expected += prelude.members[index].coefficient * scale * endpoint;
    }
    assert_eq!(proved.final_claim, expected);
}

#[test]
fn malformed_scopes_and_round_transitions_fail_closed() {
    let geometry = RecordGeometry::new(1, 1).unwrap();
    let relation = RecordCheck::link_table(geometry, 1, [F128::one(); 4]).unwrap();
    let mut columns = vec![vec![F128::zero(); 4]; relation.columns().len()];
    columns[1][1] = F128::one();
    assert!(prepare(&relation, columns).is_err());
    let relation = RecordCheck::gf_identity(1).unwrap();
    let mut kernel = prepare(&relation, vec![vec![F128::one(); 2]; 4]).unwrap();
    assert!(kernel.endpoint().is_err());
    assert!(kernel.finish_rounds(F128::one()).is_err());
    assert!(kernel
        .prove_round(Some(F128::one()), 0, F128::zero())
        .is_err());
    assert!(kernel.prove_round(None, 1, F128::zero()).is_err());
    assert!(kernel.prove_round(None, 0, F128::one()).is_err());
    let _polynomial = kernel.prove_round(None, 0, F128::zero()).unwrap();
    assert!(kernel.prove_round(None, 0, F128::zero()).is_err());
    kernel.finish_rounds(F128::from_raw(71)).unwrap();
    assert!(kernel.endpoint().is_ok());
    assert!(kernel.finish_rounds(F128::one()).is_err());
}
