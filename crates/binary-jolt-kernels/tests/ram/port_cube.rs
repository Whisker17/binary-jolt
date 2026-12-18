//! Port reads and writes against a dense replay that extends every factor of
//! the RAM integrand independently from the Boolean cube.

use super::{options, Accesses, Fixture};
use crate::support::proof::trimmed;
use crate::support::relation::{Relation, Run};
use crate::support::{equality, on_pool, weighted_bits, ONE, ZERO};
use binary_jolt_kernels::memory::ports::{
    RamPortAccess, RamPortEvents, RamPortId, RamPortWord, RamVirtualReads, RamVirtualWord,
};
use binary_jolt_kernels::oracle::mle_at;
use binary_jolt_kernels::ram::{RamCore, RamPortProtection, RamPortValues, RamReadPorts};
use jolt_field::F128;
use jolt_sumcheck::ProveRounds;
use std::collections::BTreeMap;
use std::ops::Range;

/// Cycle, `[family, record, port, lane]`, address, old word, XOR.
type Call = (usize, [usize; 4], usize, Option<u64>, Option<u64>);

struct Protected<'a> {
    range: Range<u64>,
    gamma: F128,
    q: Option<&'a [F128]>,
}

struct PortCube<'a> {
    initial: &'a [u64],
    native_deltas: &'a [u64],
    calls: &'a [Call],
    read_weights: &'a [RamVirtualWord],
    protection: Option<Protected<'a>>,
}

/// One family's dense read weights, and its write lifts when it has a writer.
struct Family {
    read: Vec<F128>,
    write: Option<Vec<F128>>,
}

fn port_id([family, record, port, lane]: [usize; 4]) -> RamPortId {
    RamPortId {
        family,
        record,
        port,
        lane,
    }
}

impl PortCube<'_> {
    /// Leaves: cycle equality, native selector, protected value, port reads,
    /// protection mask, address separation and port writes.
    fn replay(&self, fixture: &Fixture) -> (Relation, BTreeMap<usize, Family>) {
        let words = self.initial.len();
        let len = words * self.native_deltas.len();
        let zeros = || vec![ZERO; len];
        let [mut cycle_eq, mut native, mut values, mut reads, mut mask, mut separation, mut writes] =
            std::array::from_fn(|_| zeros());
        let mut families = BTreeMap::new();
        let mut read_weights = BTreeMap::new();
        for &(key, weight) in self.read_weights {
            *read_weights.entry(key).or_insert(ZERO) += weight;
        }
        let mut state = self.initial.to_vec();
        let mut calls = self.calls.iter().peekable();
        let mut pending = Vec::new();
        for (cycle, store, native_address) in fixture.cycles() {
            let native_delta = self.native_deltas[cycle];
            let row = cycle * words;
            native[row + native_address] = ONE;
            cycle_eq[row..][..words].fill(equality(&fixture.cycle_point, cycle));
            for (address, &word) in state.iter().enumerate() {
                values[row + address] = weighted_bits(&fixture.weights, word);
                let Some(protection) = &self.protection else {
                    continue;
                };
                separation[row + address] = protection.q.map_or(ZERO, |q| equality(q, address));
                if protection.range.contains(&(address as u64)) {
                    mask[row + address] = ONE;
                    if store {
                        values[row + address] +=
                            protection.gamma * weighted_bits(&fixture.weights, native_delta);
                    }
                }
            }
            while let Some(&(_, id, address, old, delta)) = calls.next_if(|call| call.0 == cycle) {
                if let Some(old) = old {
                    assert_eq!(state[address], old);
                }
                let cell = row + address;
                let family = families.entry(id[0]).or_insert_with(|| Family {
                    read: zeros(),
                    write: None,
                });
                let [family_id, record, port, lane] = id;
                let weight = read_weights
                    .get(&(family_id, record, port, lane))
                    .copied()
                    .unwrap_or(ZERO);
                family.read[cell] += weight;
                reads[cell] += weight;
                if let Some(delta) = delta {
                    let lifted = weighted_bits(&fixture.weights, delta);
                    family.write.get_or_insert_with(zeros)[cell] += lifted;
                    writes[cell] += lifted;
                    pending.push((address, delta));
                }
            }
            for (address, delta) in pending.drain(..) {
                state[address] ^= delta;
            }
            if store {
                state[native_address] ^= native_delta;
            }
        }
        assert!(calls.next().is_none());
        let gamma = self.protection.as_ref().map_or(ZERO, |p| p.gamma);
        let leaves = vec![cycle_eq, native, values, reads, mask, separation, writes];
        let relation = Relation::new(leaves, 3, move |leaves| {
            let [eq, ra, z, port_ra, mask, q, wa]: [F128; 7] = leaves.try_into().unwrap();
            (eq * ra + port_ra) * z + gamma * eq * mask * q * wa
        });
        (relation, families)
    }

    fn check(&self, fixture: &Fixture, phases: &[(usize, usize)], case: &str) -> Run {
        let address_bits = fixture.accesses.address_bits;
        let rows = self.calls.iter().map(|&(cycle, id, address, old, delta)| {
            let access = delta.map_or(RamPortAccess::Read { old }, |delta| RamPortAccess::Write {
                old,
                delta,
            });
            let id = port_id(id);
            (
                cycle,
                RamPortWord {
                    id,
                    address,
                    access,
                },
            )
        });
        let events =
            RamPortEvents::new(self.native_deltas.len(), self.initial.len(), rows).unwrap();
        let initial: Vec<_> = (0..).zip(self.initial.iter().copied()).collect();
        let initial: Vec<_> = initial.into_iter().filter(|word| word.1 != 0).collect();
        let protection = self.protection.as_ref().map(|p| {
            RamPortProtection::new(address_bits, std::slice::from_ref(&p.range), p.gamma).unwrap()
        });

        let (relation, families) = self.replay(fixture);
        let run = relation.run(&fixture.challenges);
        let endpoint = |table: &[F128]| mle_at(table, &run.challenges).unwrap();
        let family_values: Vec<_> = families
            .iter()
            .map(|(&family, tables)| RamPortValues {
                family,
                ra: endpoint(&tables.read),
                wa: protection
                    .as_ref()
                    .and(tables.write.as_deref())
                    .map(endpoint),
            })
            .collect();
        let selectors = fixture.accesses.addresses.iter();
        let selectors: Vec<_> = selectors
            .map(|&address| equality(&run.challenges[..address_bits], address))
            .collect();
        for &(phase_bits, block_entries) in phases {
            let mut core = RamCore::new_with_ports(
                fixture.memory.clone(),
                self.native_deltas,
                &initial,
                &fixture.bit_point,
                &fixture.cycle_point,
                options(phase_bits, block_entries),
                RamReadPorts {
                    events: &events,
                    memory: Some(RamVirtualReads::new(self.read_weights, ONE).unwrap()),
                    protection: protection.as_ref(),
                    q: self.protection.as_ref().and_then(|p| p.q),
                },
            )
            .unwrap();
            let mut claim = run.claim;
            for (round, expected) in run.messages.iter().enumerate() {
                let bind = round.checked_sub(1).map(|i| run.challenges[i]);
                let message = core.prove_round(bind, round, claim).unwrap();
                assert!(message.coefficients().len() <= 4);
                assert_eq!(
                    trimmed(message.coefficients()),
                    trimmed(expected.coefficients()),
                    "{case}, round {round}, phase {phase_bits}"
                );
                claim = message.evaluate(run.challenges[round]);
            }
            core.finish_rounds(*run.challenges.last().unwrap()).unwrap();
            assert_eq!(claim, run.value, "{case}");
            let values = [run.leaf_values[1], run.leaf_values[2]];
            assert_eq!(core.final_values(), Ok(values), "{case}");
            assert_eq!(core.port_final_values(), Ok(&family_values[..]), "{case}");
            assert_eq!(core.into_address_column().unwrap(), selectors, "{case}");
        }
        run
    }
}

// keep: (c) aliased, straddling and protected port accesses match the cube, also at degenerate challenges
#[test]
fn aliases_and_phases() {
    let mut fixture = Fixture::over(Accesses {
        address_bits: 5,
        addresses: vec![0, 0, 0, 15, 0, 0, 4, 30],
        stores: vec![false, false, false, true, false, false, true, false],
    });
    let native_deltas = [0x80, 0, 0, 0, 0, 0, 0x5100, 0x42];
    let low_before = 0x1200_0000_0000_9342;
    let mut initial = [0; 32];
    for (address, word) in [
        (0, 0x12),
        (1, 0x88),
        (3, 0x67),
        (4, 0x40),
        (15, low_before),
        (16, 0x91),
        (31, 0x7f),
    ] {
        initial[address] = word;
    }
    fixture.cycle_point = [19, 23, 29].map(F128::from_raw).to_vec();
    let [lane, record, bonus_lane] = [7, 11, 83].map(|value| [F128::from_raw(value)]);
    let [first, second, crossing, alias, bonus] = [13, 17, 31, 37, 79].map(F128::from_raw);
    let mut read_weights = vec![((3, 0, 0, 0), alias), ((0, 0, 0, 1), bonus * bonus_lane[0])];
    for i in 0..2 {
        let w = equality(&lane, i);
        read_weights.push(((0, 0, 0, i), first * w));
        read_weights.push(((1, 0, 0, i), second * w));
        for r in 0..2 {
            read_weights.push(((2, r, 0, i), crossing * w * equality(&record, r)));
        }
    }
    let q = [7, 1, 0, 0, 0].map(F128::from_raw);
    for (occupied, delta, protected) in [
        (false, 0, false),
        (false, 0, true),
        (true, 0x1a, false),
        (true, 0x1a, true),
        (true, 0, true),
    ] {
        let calls = [
            (1, [0, 0, 0, 0], 0, Some(0x12), None),
            (1, [0, 0, 0, 1], 1, Some(0x88), None),
            (1, [0, 0, 1, 0], 0, None, Some(0x8007)),
            (1, [3, 0, 0, 0], 0, Some(0x12), None),
            // SH of 0xa2b4 at byte seven crosses from word 15 into word 16.
            (3, [2, 0, 0, 0], 15, Some(low_before), Some(0xa6 << 56)),
            (3, [2, 0, 0, 1], 16, Some(0x91), Some(0x33)),
            // Both protected words change by `delta`, so only `q` keeps the sum
            // of their changes from cancelling. Cycle five has no port accesses
            // but sees both writes.
            (4, [1, 0, 0, 0], 3, Some(0x67), Some(delta)),
            (4, [1, 0, 0, 1], 4, Some(0x40), Some(delta)),
            (7, [2, 1, 0, 0], 30, Some(0), Some(0)),
            (7, [2, 1, 0, 1], 31, Some(0x7f), Some(0)),
        ];
        let cube = PortCube {
            initial: &initial,
            native_deltas: &native_deltas,
            calls: if occupied { &calls } else { &[] },
            read_weights: &read_weights,
            protection: protected.then_some(Protected {
                range: 3..5,
                gamma: F128::from_raw(43),
                q: occupied.then_some(&q),
            }),
        };
        if protected && occupied {
            // `sum eq(r, cycle) * weight(address) * lift(delta)` over the protected writes.
            let residual = |weight: &dyn Fn(usize) -> F128| -> F128 {
                let writes = calls.iter().filter(|call| (3..5).contains(&call.2));
                writes
                    .map(|&(cycle, _, address, _, delta)| {
                        equality(&fixture.cycle_point, cycle)
                            * weight(address)
                            * weighted_bits(&fixture.weights, delta.unwrap())
                    })
                    .sum()
            };
            assert_eq!(residual(&|_| ONE), ZERO);
            assert_eq!(
                residual(&|address| equality(&q, address)) == ZERO,
                delta == 0
            );
        }
        for first_challenge in [ZERO, ONE, F128::from_raw(41)] {
            fixture.challenges = [41, 47, 53, 59, 61, 67, 71, 73]
                .map(F128::from_raw)
                .to_vec();
            fixture.challenges[0] = first_challenge;
            if first_challenge == ZERO {
                fixture.challenges[5] = ONE + fixture.cycle_point[0];
            } else if first_challenge == ONE {
                fixture.challenges[6..].copy_from_slice(&[ZERO, ONE]);
            }
            let run = on_pool(1, || cube.check(&fixture, &[(1, 1), (3, 2)], "aliases"));
            if protected && delta != 0 {
                assert_ne!(run.messages[0].coefficients()[3], ZERO);
                if first_challenge == ONE {
                    assert_ne!(run.messages[1].coefficients()[3], ZERO);
                }
            }
        }
    }
}

// keep: (c) an occurrence at either cycle of the smallest trace, read, written or zero-written, matches the cube
#[test]
fn smallest_trace() {
    let fixture = Fixture::over(Accesses {
        address_bits: 1,
        addresses: vec![0, 1],
        stores: vec![false; 2],
    });
    let q = [F128::from_raw(23)];
    for (name, occurrence) in [
        ("no occurrence", None),
        ("first read", Some((0, None))),
        ("last read", Some((1, None))),
        ("first write", Some((0, Some(0x10)))),
        ("last write", Some((1, Some(0x10)))),
        ("first zero write", Some((0, Some(0)))),
        ("last zero write", Some((1, Some(0)))),
    ] {
        let call = occurrence.map(|(cycle, delta)| (cycle, [0; 4], 1, Some(0x27), delta));
        let writer = occurrence.is_some_and(|(_, delta)| delta.is_some());
        let cube = PortCube {
            initial: &[0x35, 0x27],
            native_deltas: &[0, 0],
            calls: call.as_slice(),
            read_weights: &[((0, 0, 0, 0), F128::from_raw(17))],
            protection: Some(Protected {
                range: 1..2,
                gamma: F128::from_raw(53),
                q: writer.then_some(&q),
            }),
        };
        let _ = on_pool(1, || cube.check(&fixture, &[(1, 1)], name));
    }
}

// keep: (c) occurrences on both sides of a cycle-chunk boundary match the cube on each pool
#[test]
fn across_cycle_chunks() {
    let fixture = Fixture::edited(13, 3, |accesses| {
        accesses.addresses.fill(0);
        accesses.stores.fill(false);
        accesses.stores[4094..=4095].fill(true);
    });
    let mut native_deltas = vec![0; 1 << 13];
    native_deltas[4094] = 2;
    native_deltas[4096] = 0x80;
    let record = [F128::from_raw(5), F128::from_raw(13)];
    let read_weights: Vec<_> = (0..3)
        .flat_map(|r| {
            [(0, 23), (1, 31)].map(|(port, coefficient)| {
                (
                    (0, r, port, 0),
                    F128::from_raw(coefficient) * equality(&record, r),
                )
            })
        })
        .collect();
    let q = [7, 11, 17].map(F128::from_raw);
    let cube = PortCube {
        initial: &[0x12, 0, 0, 0, 0, 0x39, 0, 0x77],
        native_deltas: &native_deltas,
        calls: &[
            (4095, [0, 0, 0, 0], 0, Some(0x10), Some(0x04)),
            (4095, [0, 0, 1, 0], 5, Some(0x39), Some(0x30)),
            (4096, [0, 1, 0, 0], 0, Some(0x14), Some(0x08)),
            (4096, [0, 1, 1, 0], 5, Some(0x09), Some(0x10)),
            // Row 4,097 has no port access but sees both writes from row 4,096.
            (4098, [0, 2, 0, 0], 0, Some(0x1c), None),
            (4098, [0, 2, 1, 0], 5, Some(0x19), None),
        ],
        read_weights: &read_weights,
        protection: Some(Protected {
            range: 0..6,
            gamma: F128::from_raw(43),
            q: Some(&q),
        }),
    };
    for threads in [1, 4] {
        let _ = on_pool(threads, || {
            cube.check(&fixture, &[(1, 2), (2, 4)], "two scatter ranges")
        });
    }
}
