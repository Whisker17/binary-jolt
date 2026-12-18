#![expect(
    clippy::unwrap_used,
    reason = "tests assert fixture shapes and successful setup"
)]

use super::*;

use crate::proof::geometry_for_layout;
use crate::stages::hosted::{boolean_rounds, HostSchedule};
use crate::transcript::BinaryJoltTranscript;
use binary_jolt_arith::{LOG_T_MAX, MAX_LOG_K_RAM};
use jolt_sumcheck::{round_pow_bits, BatchMember, DegreeSchedule};
use jolt_transcript::{grind_bits_for_loss, ChallengeCodec, GrindBitsError, SECURITY_BITS};

// keep: (d) public transcript omits committed-only draws
#[test]
fn public_plans_omit_memory_image_and_static_column_draws() {
    for (t, b, a, m) in [(22, 20, 20, 2), (22, 2, 32, 26), (1, 1, 5, 2)] {
        let committed = PhaseTable::new(t, b, a, Some(m)).unwrap().entries;
        let public = PhaseTable::new(t, b, a, None).unwrap().entries;
        let columns = PlanEntry::Phase {
            site: None,
            groups: PlanEntry::group(GroupKind::ColumnPoint {
                len: LOG_SHEET_COLUMNS,
            }),
            bits: None,
            tail: None,
        };
        // Committed order: ..., batch `memory.read`, batch `memory.image`, columns, batch `memory.value`, batch `memory.bytecode`, columns, batch `reduce.cycles`.
        let mut expected = committed.clone();
        assert_eq!(expected.remove(10), columns);
        assert_eq!(expected.remove(7), columns);
        assert!(matches!(
            expected.remove(6),
            PlanEntry::Rounds { count, .. } if count == m
        ));
        assert_eq!(public, expected);
        assert!(!public.contains(&columns));
    }
}

// keep: (d) Empty hosts preserve the native degree schedule and grinding plan
#[test]
fn hosting_native_degrees_keeps_the_native_plan() {
    let layout = Layout::new(20, 20, 0).unwrap();
    let schedule = geometry_for_layout(22, &layout, Some(2)).unwrap();
    let native = PhaseTable::for_layout(22, &layout, Some(2)).unwrap();
    for (batch, prelude) in [
        (RoundBatch::Outer, &schedule.spartan_outer),
        (RoundBatch::Slots, &schedule.router_slots),
        (RoundBatch::Cycles, &schedule.router_cycles),
        (RoundBatch::Read, &schedule.memory_read),
        (RoundBatch::Value, &schedule.memory_value),
    ] {
        let rounds = prelude.max_num_vars;
        let degree = prelude.max_degree;
        let host = HostSchedule::new(&boolean_rounds(prelude.degree_schedule()), &[]).unwrap();
        assert_eq!(host.native_offset(), 0, "{batch:?}");
        let mut hosted = native.clone();
        hosted.host(batch, host.degrees()).unwrap();
        assert_eq!(hosted, native, "{batch:?}");
        assert_eq!(
            host.into_schedule(),
            DegreeSchedule::binary_uniform(rounds, degree),
            "{batch:?}"
        );
    }
}

// keep: (d) hosted nonce order and per-round grinding difficulty
#[test]
fn hosted_rounds_take_bits_from_each_round_degree() {
    let layout = Layout::new(20, 20, 0).unwrap();
    let schedule = geometry_for_layout(22, &layout, Some(2)).unwrap();
    let native = PhaseTable::for_layout(22, &layout, Some(2)).unwrap();
    let read = &schedule.memory_read;
    // Longer than the native window, with idle, low and high rounds.
    let mut member = vec![1, 1, 9, 9, 2];
    member.resize(read.max_num_vars + 4, 3);
    let hosted_schedule =
        HostSchedule::new(&boolean_rounds(read.degree_schedule()), &[&member]).unwrap();
    let mut plan = native.clone();
    plan.host(RoundBatch::Read, hosted_schedule.degrees())
        .unwrap();

    let expected = hosted_schedule
        .degrees()
        .iter()
        .filter_map(|&degree| {
            let bits = round_pow_bits::<F128, BinaryJoltTranscript>(degree).unwrap();
            GrindBits::new(bits)
        })
        .enumerate()
        .map(|(index, bits)| {
            (
                FrontEndSite::Round {
                    batch: RoundBatch::Read,
                    index,
                },
                bits,
            )
        })
        .collect::<Vec<_>>();
    let read_sites = |plan: &PhaseTable| {
        plan.nonce_sites()
            .filter(|(site, _)| {
                matches!(
                    site,
                    FrontEndSite::Round {
                        batch: RoundBatch::Read,
                        ..
                    }
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(read_sites(&plan), expected);
    // The idle head has no nonce, and degree 9 is priced above the native degree.
    assert_eq!(expected.len(), hosted_schedule.rounds() - 2);
    let bits_at = |index: usize| expected.get(index).map(|(_, bits)| bits.get());
    assert!(bits_at(0) > bits_at(2));

    let entries = plan
        .entries
        .iter()
        .filter_map(|entry| match *entry {
            PlanEntry::Rounds {
                batch: RoundBatch::Read,
                first,
                count,
                bits: Some(bits),
                ..
            } => Some((first, count, Some(bits.get()))),
            PlanEntry::Phase { .. } | PlanEntry::Rounds { .. } => None,
        })
        .collect::<Vec<_>>();
    let runs = expected.chunk_by(|a, b| a.1 == b.1).collect::<Vec<_>>();
    assert_eq!(entries.len(), runs.len());
    let mut first = 0;
    for (entry, run) in entries.iter().zip(&runs) {
        let bits = run.first().map(|(_, bits)| bits.get());
        assert_eq!(*entry, (first, run.len(), bits));
        first += run.len();
    }
    // Every other batch keeps its native entry.
    let others = |plan: &PhaseTable| {
        plan.entries
            .iter()
            .filter(|entry| {
                !matches!(
                    entry,
                    PlanEntry::Rounds {
                        batch: RoundBatch::Read,
                        ..
                    }
                )
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(others(&plan), others(&native));
}

// keep: (c) every native round retains its own width in the ledger with or without a member
#[test]
fn nonuniform_native_rounds_keep_their_grinding_widths() {
    let native = [(2, 2), (3, 2), (5, 2)];
    let bits = |table: &PhaseTable| {
        table
            .nonce_sites()
            .filter_map(|(site, bits)| match site {
                FrontEndSite::Round {
                    batch: RoundBatch::Outer,
                    ..
                } => Some(bits.get()),
                FrontEndSite::Phase(_) | FrontEndSite::Round { .. } => None,
            })
            .collect::<Vec<_>>()
    };
    let schedule = HostSchedule::new(&native, &[]).unwrap();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: F128::from_raw(0),
            coefficient: F128::from_raw(1),
            windows: vec![(0, native.len())],
        }],
        schedule.into_schedule(),
    )
    .unwrap();
    let mut table = PhaseTable {
        entries: PhaseTable::native_runs(RoundBatch::Outer, &prelude).unwrap(),
        priced_rows: Vec::new(),
    };
    assert_eq!(bits(&table), [1, 2, 3]);

    let schedule = HostSchedule::new(&native, &[&[5, 2]]).unwrap();
    table.host(RoundBatch::Outer, schedule.degrees()).unwrap();
    assert_eq!(bits(&table), [1, 3, 3]);
}

// keep: (e) active and idle hosted members require Boolean native rounds
#[test]
fn a_non_boolean_round_refuses_hosted_members() {
    let native = [(2, 3), (3, 2)];
    assert_eq!(HostSchedule::new(&native, &[]).unwrap().domains(), [3, 2]);
    assert!(HostSchedule::new(&native, &[&[2]]).is_err());
    assert!(HostSchedule::new(&native, &[&[]]).is_err());
}

// keep: (d) an unground round keeps its degree and consumes no nonce index
#[test]
fn rounds_split_by_a_zero_bit_round_stay_separate_entries() {
    let mut plan = PhaseTable::new(22, 20, 20, Some(2)).unwrap();
    plan.host(RoundBatch::Slots, &[3, 1, 3]).unwrap();
    let slots = plan
        .entries
        .iter()
        .filter_map(|entry| match *entry {
            PlanEntry::Rounds {
                batch: RoundBatch::Slots,
                first,
                count,
                degree,
                bits,
            } => Some((first, count, degree, bits.map(GrindBits::get))),
            PlanEntry::Phase { .. } | PlanEntry::Rounds { .. } => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        slots,
        [(0, 1, 3, Some(2)), (1, 1, 1, None), (1, 1, 3, Some(2))]
    );
}

// keep: (d) pricing preserves nonce difficulties at the byte gate's front-end sites
#[test]
fn phase_bits_matches_every_former_vector_site() {
    fn old_vector_bits(loss: u64) -> Result<Option<GrindBits>, ProofDecodeError> {
        let bits = loss.saturating_sub(1).bit_width();
        match bits {
            0 => Ok(None),
            _ => GrindBits::new(bits)
                .map(Some)
                .ok_or(ProofDecodeError::GrindingDifficulty { bits }),
        }
    }

    // Rounds keep `phase_bits`; phases now price with `grind_bits_for_loss`.
    let check = |site, loss| {
        let old = old_vector_bits(loss);
        assert_eq!(phase_bits(loss), old, "{site} loss {loss}");
        assert_eq!(
            phase::price(loss, ChallengeSetSize::power_of_two(128)),
            old,
            "{site} loss {loss}"
        );
    };
    // The goldens share their bytecode, RAM and image dimensions. Public input-loop
    // routes omit the image; the large-loop routes use the larger trace exponent.
    let layout = Layout::new(5, 10, 0).unwrap();
    for (t, image) in [(7, None), (7, Some(4)), (20, Some(4))] {
        let geometry = geometry_for_layout(t, &layout, image).unwrap();
        for (_, batch) in geometry.hosts() {
            check("native batch degree", batch.max_degree as u64);
        }
    }
    // Enumerate the admitted trace and RAM exponents, including every gate shape.
    // The gate's hosted, appended and candidate degrees are below 256.
    for t in 1..=u64::from(LOG_T_MAX) {
        check("F2 and final-PC", LANE_ROW_VARIABLES as u64 + t);
    }
    for loss in 1..=MAX_LOG_K_RAM as u64 {
        check("RAM output", loss);
    }
    for loss in 1..=u64::from(LOG_T_MAX) + 2 {
        check("protected family draws and vector prover/verifier", loss);
    }
    for loss in 0..=u64::from(u8::MAX) {
        check("hosted, appended and candidate degrees", loss);
    }
    check("vector nonce range fixture", 63);
    for bit in 0..u64::BITS {
        let power = 1_u64 << bit;
        for loss in [power - 1, power, power + 1, u64::MAX >> bit] {
            check("phase admission", loss);
        }
    }
}

// keep: (c) the guest specialization agrees with the generic integer loss rule
#[test]
fn phase_bits_closed_form_equals_grind_bits_for_loss() {
    let challenge_set = F128::challenge_set_size();
    let neighbors = (0..u64::BITS).flat_map(|bit| {
        let power = 1_u64 << bit;
        [power.saturating_sub(1).max(1), power, power + 1]
    });
    for loss in (1..=1 << 20).chain(neighbors).chain([u64::MAX]) {
        let actual = phase_bits(loss).map(|bits| bits.map_or(0, |b| u32::from(b.get())));
        match grind_bits_for_loss(loss, challenge_set, SECURITY_BITS) {
            Ok(bits) if bits <= MAX_GRINDING_BITS => assert_eq!(actual, Ok(bits), "{loss}"),
            Ok(bits) => assert_eq!(
                actual,
                Err(ProofDecodeError::GrindingDifficulty { bits }),
                "{loss}"
            ),
            Err(error) => {
                assert_eq!(error, GrindBitsError::Unattainable, "loss {loss}");
                // Check minimality in u128 because 2^64 exceeds u64::MAX.
                let loss = u128::from(loss);
                assert!(
                    matches!(actual, Err(ProofDecodeError::GrindingDifficulty { bits })
                        if bits > MAX_GRINDING_BITS && bits <= u64::BITS
                            && (1_u128 << (bits - 1)) < loss && loss <= (1_u128 << bits)),
                    "unexpected price for unattainable loss {loss}: {actual:?}"
                );
            }
        }
    }
}

// keep: (e) grinding plan rejects out-of-range difficulty
#[test]
fn plan_difficulty_rejects_values_above_the_cap() {
    assert_eq!(phase_bits(0), Ok(None));
    assert_eq!(phase_bits(1), Ok(None));
    assert_eq!(phase_bits(1 << 25), Ok(GrindBits::new(25)));
    assert_eq!(
        phase_bits((1 << 25) + 1),
        Err(ProofDecodeError::GrindingDifficulty { bits: 26 })
    );
    assert_eq!(
        phase_bits(u64::MAX),
        Err(ProofDecodeError::GrindingDifficulty { bits: 64 })
    );
}

// keep: (b) native constructors include register draws even in chunks without a RAM output check
#[test]
fn native_read_phases_include_register_coefficients() {
    let layout = Layout::new(4, 5, 0).unwrap();
    let native = PhaseTable::new(6, 4, 5, None).unwrap();
    let hosting = Hosting::native();
    assert_eq!(
        native,
        PhaseTable::hosted(6, &layout, None, &hosting).unwrap()
    );
    let output = native
        .phases()
        .find(|entry| entry.0 == Some(PhaseSite::Output))
        .unwrap();
    assert_eq!(phase::elements(&output.1), 8);
    for role in [Role::First, Role::Middle] {
        let chunk = PhaseTable::hosted_role(6, &layout, None, role, &hosting).unwrap();
        assert!(!chunk.phase_sites().contains(&PhaseSite::Output));
        assert!(chunk.phases().any(|(_, groups, bits)| {
            bits.is_none()
                && groups
                    .iter()
                    .map(|group| group.kind)
                    .eq([GroupKind::Linear { len: 3 }])
        }));
    }
}

// keep: (d) the port phases carry their nonces without changing Output's price.
#[test]
fn port_phases_are_priced_in_table_order() {
    use crate::stages::reduce::ports::PortSchedule;
    use std::sync::Arc;

    let layout = Layout::new(20, 20, 0).unwrap();
    let sites = [PhaseSite::Link, PhaseSite::RamProtect, PhaseSite::Ports];
    let schedule = PortSchedule {
        members: vec![Arc::from([2; 4]); 5],
        mixing: 5,
        groups: sites
            .into_iter()
            .map(|site| {
                let mut phase = PhaseGroups::new(site);
                phase.push(GroupKind::Point { len: 9 }, 0);
                phase.push(GroupKind::Linear { len: 2 }, 0);
                phase
            })
            .collect(),
        ..PortSchedule::default()
    };
    let hosting = Hosting::native().with_port_schedule(&schedule);
    // Degree-two port tails do not widen the native Bytecode rounds; the
    // Bytecode host draws one coefficient per native and port member.
    let native_members = (geometry_for_layout(22, &layout, Some(2)).unwrap())
        .memory_bytecode
        .members
        .len();
    let mixing = PlanEntry::group(GroupKind::Linear {
        len: native_members + 5,
    });
    for role in [Role::Single, Role::First, Role::Middle] {
        let table = PhaseTable::hosted_role(22, &layout, Some(2), role, &hosting).unwrap();
        let native = PhaseTable::for_role(22, &layout, Some(2), role).unwrap();
        assert_eq!(
            table.nonce_bits().count(),
            native.nonce_bits().count() + sites.len()
        );
        let output = |table: &PhaseTable| {
            table
                .phases()
                .find(|entry| entry.0 == Some(PhaseSite::Output))
                .map(|(_, groups, bits)| (groups.to_vec(), bits))
        };
        if !role.has_output() {
            let (native_groups, native_bits) = output(&native).unwrap();
            let (hosted_groups, hosted_bits) = output(&table).unwrap();
            assert_eq!(native_groups, hosted_groups);
            assert_eq!(native_bits, hosted_bits);
        } else {
            assert!(output(&native).is_none() && output(&table).is_none());
        }
        let added = table
            .phases()
            .filter(|(site, _, _)| site.is_some_and(|site| sites.contains(&site)));
        let expected = schedule.groups.iter().map(|phase| {
            (
                Some(phase.site),
                Cow::Borrowed(phase.groups.as_slice()),
                GrindBits::new(4),
            )
        });
        assert!(added.eq(expected));
        let mut ports = table.phases().skip_while(|p| p.0 != Some(PhaseSite::Ports));
        assert!(ports.next().is_some());
        assert_eq!(
            ports.next(),
            Some((None, Cow::Borrowed(mixing.as_slice()), None))
        );
    }
}

// keep: (d) column-growth nonce order after reduction
#[test]
fn growth_column_round_nonces_follow_reduction() {
    let layout = Layout::new(20, 20, 0).unwrap();
    for column_rounds in [0, 9] {
        let mut plan = PhaseTable::for_layout(22, &layout, Some(2)).unwrap();
        plan.append(
            RoundBatch::Columns,
            &vec![2; column_rounds],
            RoundBatch::Reduction,
        )
        .unwrap();
        let sites = plan.nonce_sites().collect::<Vec<_>>();
        let last_reduction = sites
            .iter()
            .rposition(|(site, _)| {
                matches!(
                    site,
                    FrontEndSite::Round {
                        batch: RoundBatch::Reduction,
                        ..
                    }
                )
            })
            .unwrap();
        let continuation = sites
            .into_iter()
            .skip(last_reduction + 1)
            .collect::<Vec<_>>();
        assert_eq!(continuation.len(), column_rounds);
        for (index, &(site, bits)) in continuation.iter().enumerate() {
            assert_eq!(
                site,
                FrontEndSite::Round {
                    batch: RoundBatch::Columns,
                    index,
                }
            );
            assert_eq!(bits.get(), 1);
        }
    }
}
