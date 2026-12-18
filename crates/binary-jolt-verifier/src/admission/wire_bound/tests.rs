#![expect(
    clippy::unwrap_used,
    reason = "tests assert successful inventory and plan construction"
)]

use super::*;
use crate::commitment::BitsGeometry;
use crate::whir::{
    fold::{FoldForm, RoundRecord},
    join::{CommittedOpeningProof, EntranceProof, JoinContext, JoinProof},
    join_schedule::Selection,
    merkle::Leaves,
    params::{Level, OpeningSite, ParameterSet},
    wire::{WhirLevelMessage, WhirLevelProof},
};
use binary_jolt_arith::Configuration;
use jolt_field::{Zero, F128};

fn zero_record(form: FoldForm) -> RoundRecord {
    match form {
        FoldForm::Scalar => RoundRecord::Scalar([F128::zero(); 2]),
        FoldForm::Affine => RoundRecord::Affine([F128::zero(); 4]),
    }
}

// keep: (d) The committed nonce inventory matches the Python schedule and fixed word width
#[test]
fn nonce_inventory_uses_actual_wire_site_owner() {
    let plan = PhaseTable::new(22, 20, 20, Some(2)).unwrap();
    assert_eq!(
        FrontEndNonceInventory::from_plan(&plan).unwrap(),
        FrontEndNonceInventory {
            sites: 177,
            grinding_bits: 365,
            wire_bytes: 177 * 8,
        }
    );
}

// keep: (d) The public log_T 22 stream has 204 nonce words and no WHIR count words.
#[test]
fn public_trace_nonce_and_framing_budget() {
    let plan = PhaseTable::new(22, 20, 20, None).unwrap();
    let front = FrontEndNonceInventory::from_plan(&plan).unwrap();
    let geometry = BitsGeometry { log_rows: 22 };
    let backend = BackendWireBound::public(geometry, ParameterSet::UNPREFIXED).unwrap();
    let schedule = Schedule::public_trace(geometry, ParameterSet::UNPREFIXED).unwrap();
    let mut encoded = Vec::new();
    maximal_opening(&schedule, ParameterSet::UNPREFIXED)
        .write_with_schedule(&mut encoded, Some(&schedule));
    assert_eq!(front.wire_bytes, 175 * 8);
    assert_eq!(backend.opening.nonce_bytes, 29 * 8);
    assert_eq!(backend.framed_opening_bytes + 24, encoded.len() as u64);
    assert_eq!(
        backend.framed_commitment_bytes,
        32 + 16 * schedule.commit_samples() as u64
    );
}

// keep: (d) Each positive site is exactly one word, including the maximum difficulty.
#[test]
fn nonce_wire_bounds_use_whole_words() {
    let mut bound = OpeningWireBound::default();
    bound.nonce(None).unwrap();
    assert_eq!(bound.bytes, 0);
    for difficulty in 1..=25 {
        bound.nonce(GrindBits::new(difficulty)).unwrap();
        assert_eq!(bound.bytes, u64::from(difficulty) * 8);
    }
}

// keep: (c) shared rounds displace Keccak events. Charge the longest supported P5 schedule once.
#[cfg(feature = "test-utils")]
#[test]
fn shared_nonce_schedule_extremes() {
    use crate::bitz::exponent::proof::WireShape;
    use crate::bitz::plan::{domain_level_chains, BitzVersion, Levels};
    use crate::chains::Chains;
    use crate::transcript::BinaryJoltTranscript;
    use binary_jolt_keccak::{EventSchedule, Shape};

    // Every unshared layer adds one round per coordinate. A shared layer
    // uses max(Keccak rounds, BitZ rounds), also monotone in the joint exponent.
    let versions = [BitzVersion::DEFAULT, BitzVersion::XBIGINT];
    let levels = versions
        .iter()
        .flat_map(|version| domain_level_chains(version).unwrap())
        .collect::<Vec<_>>();
    let peak = |joint| {
        let shape = Shape::new(joint, KeccakRecordShape::GKR_DEPTH).unwrap();
        let charge = |levels: Option<&Levels>| {
            let chains = Chains::new(levels, Some(shape));
            let events = EventSchedule::shared(shape, chains.ticked_keccak()).unwrap();
            let shared = WireShape::shared_rounds::<BinaryJoltTranscript>(chains).unwrap();
            FrontEndNonceInventory::native_bytes(
                events.nonce_bits().unwrap().len(),
                shared.nonce_count().unwrap(),
            )
            .unwrap()
        };
        levels
            .iter()
            .map(Some)
            .chain([None])
            .map(charge)
            .max()
            .unwrap()
    };
    let largest = peak(29);
    assert_eq!(
        largest,
        (FrontEndNonceInventory::PEAK_NATIVE_SITES * 8) as u64
    );
    // A smaller joint exponent can add at most three Bytecode rounds.
    assert!(peak(28) + 3 * 8 <= largest);
}

// keep: (c) the placement and arithmetic limits couple the maximal native and hosted rounds.
#[cfg(feature = "test-utils")]
#[test]
fn frontend_schedule_placement_extremes() {
    use crate::bitz::plan::{plan_bigint_records, BitzVersion, IntegerClass, BIGINT_CLASSES};
    use crate::stages::link::keccak_port::KeccakPortShape;
    use crate::statement::straddle::segments;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_arith::{
        balanced_widths, width_columns, Addon, Layout, FIXED_COLUMNS, MAX_CHUNKS,
    };

    // At least 128 logical bits per M record and 1024 per Xbigint record.
    // Thus M fits 29 record bits, bigint 26 plus at most four lane bits.
    // A sparse M class needs >128 bits and adds at most twelve Outer rounds.
    for class in IntegerClass::ALL {
        let d = class.descriptor();
        assert!(d.logical_bits >= if class.is_m() { 128 } else { 1024 });
        if !d.comparison && !d.decoder {
            continue;
        }
        assert!(d.logical_bits > 128);
        if d.logical_bits > 256 {
            continue;
        }
        // With 28 record bits, P1 is full height at log N = 36. Adding
        // any bigint forces a split. Even the two-class plans exceed P5's
        // caps. Extra classes only add work at this fixed logical size.
        let counts = MOpcode::ALL.map(|op| {
            if IntegerClass::of_opcode(op) == class {
                1 << 28
            } else {
                0
            }
        });
        for ordinal in 0..BIGINT_CLASSES {
            for rank in 2..=26 {
                let mut big = [0; BIGINT_CLASSES];
                *big.get_mut(ordinal).unwrap() = 1 << rank;
                assert!(plan_bigint_records(&counts, &big, LOG_T_MAX).is_err());
            }
        }
    }
    assert_eq!(BitzVersion::XBIGINT.log_n_max, 36);
    // Committed Single keeps the image and output. The two value points and
    // the final gather each grind once. The register tail adds no nonce.
    // At most 18 phases accompany 39 Outer rounds, or two fewer with 40 M-only rounds.
    let capacity = 1u64 << (MAX_LOG_ROWS + LOG_SHEET_COLUMNS);
    let t = usize::from(LOG_T_MAX);
    let config = Configuration::RV64I.with(Addon::Xkeccak);
    let area = |partition, trace, ram| {
        // Splitting a digit never raises its indicator cost. At the maximum
        // digit count, convexity makes balanced widths the cheapest.
        let widths = balanced_widths(ram, MAX_CHUNKS.min(ram)).unwrap();
        let layout = Layout::from_admitted_widths(1, ram, 0, config, &[1], &widths).unwrap();
        let shape = KeccakPortShape::with_records(partition, 28, trace, &layout).unwrap();
        let record = shape
            .exponents()
            .into_iter()
            .map(|bits| 1u64 << (bits - 28))
            .sum::<u64>();
        let trace_bits = ((FIXED_COLUMNS + 1 + width_columns(&widths)) as u64) << trace;
        (trace_bits, record)
    };
    // A partition cannot exceed 28 bits. One additional coordinate selects
    // the partition. Thus Bytecode is at most 28 + 5 sponge lane bits.
    for trace in 29..=t {
        for partition in KeccakPartition::ALL {
            let (trace_bits, record) = area(partition, trace, config.min_log_ram());
            assert!(trace_bits + (record << 29) > capacity);
        }
    }
    // Decreasing t loses four native rounds and buys at most one column
    // round. Decreasing RAM loses one per bit. Only t=31, RAM=30..32 can
    // improve on 30 Bytecode rounds at the expense of fewer than three sites.
    for ram in 30..=MAX_LOG_K_RAM {
        let (trace, short) = area(KeccakPartition::Short, t, ram);
        let (_, sponge) = area(KeccakPartition::Sponge, t, ram);
        assert!(trace + (sponge << 28) > capacity);
        let left = capacity - trace - (short << 28);
        let first_larger = 31 + MAX_LOG_K_RAM - ram;
        assert!((sponge << (first_larger - 5)) > left);
        // Each binary record holds a word and a full, power-of-two pointer
        // group. A table of height h reserves more than 2^(h-1) records.
        let widths = balanced_widths(t, MAX_CHUNKS).unwrap();
        let pointer = (width_columns(&widths) + MAX_CHUNKS).next_power_of_two();
        assert!((((64 + pointer) as u64) << (first_larger - 1)) > left);
        // The lane bit doubles the Bytecode domain. Only stores add two increments.
        let [load, store] = Family::ALL.map(|family| {
            segments((t, ram), family)
                .unwrap()
                .into_iter()
                .map(|segment| 1u64 << segment.log_size(0))
                .sum::<u64>()
        });
        assert_eq!(store, load + 128);
        assert!((load << (first_larger - 1)) > left);
    }
}

fn maximal_nonce(bits: Option<GrindBits>) -> Option<u32> {
    bits.map(|bits| u32::try_from(bits.nonce_bound() - 1).unwrap())
}

pub(crate) fn maximal_opening(schedule: &Schedule, parameters: ParameterSet) -> WhirOpeningProof {
    let nonce = maximal_nonce;
    let levels = schedule
        .levels()
        .iter()
        .enumerate()
        .map(|(index, level)| {
            let positions = 1usize << level.d;
            let leaves = match level.queries {
                Queries::All => positions,
                Queries::Count(queries) => positions.min(usize::try_from(queries).unwrap()),
            };
            let digests = if level.queries == Queries::All {
                0
            } else {
                leaves * level.d
            };
            let message = if index + 1 == schedule.levels().len() {
                WhirLevelMessage::Final {
                    values: vec![F128::zero(); 1 << schedule.res()],
                    overflow: vec![F128::zero(); level.overflow_len()],
                }
            } else {
                WhirLevelMessage::Intermediate {
                    root: [0; 32],
                    overflow: vec![F128::zero(); level.overflow_len()],
                    values: vec![F128::zero(); schedule.samples_after(index)],
                }
            };
            WhirLevelProof {
                rounds: vec![zero_record(level.kind.fold_form()); level.k],
                round_nonces: level.fold_grind_bits.iter().copied().map(nonce).collect(),
                batch_nonce: nonce(
                    index
                        .checked_sub(1)
                        .and_then(|i| schedule.levels().get(i))
                        .and_then(|level| level.next_batch_grind_bits),
                ),
                message,
                nonce: nonce(level.grind_bits),
                leaves: Leaves::new(vec![0; leaves * level.leaf_bytes / 8], level.leaf_bytes / 8)
                    .unwrap(),
                digests: vec![[0; 4]; digests],
            }
        })
        .collect();
    WhirOpeningProof {
        parameters,
        bridge_nonce: nonce(schedule.parameters().bridge_grind_bits),
        levels,
        closing_rounds: vec![[F128::zero(); 2]; schedule.res()],
        closing_nonces: schedule
            .parameters()
            .closing_grind_bits
            .iter()
            .copied()
            .map(nonce)
            .collect(),
    }
}

// keep: (e) rejects oversized or truncated public openings
#[test]
fn backend_wire_bound_matches_maximal_encodings_from_real_codec() {
    for (rows, id) in [(1, 1), (22, 1), (22, 2), (22, 3), (22, 4), (22, 5), (22, 6)]
        .into_iter()
        .chain((20..=27).map(|rows| (rows, 1)))
    {
        let parameters = ParameterSet::new(id).unwrap();
        let schedule = Schedule::public_trace(BitsGeometry { log_rows: rows }, parameters).unwrap();
        let opening = maximal_opening(&schedule, parameters);
        let mut encoded = Vec::new();
        opening.write_with_schedule(&mut encoded, Some(&schedule));
        let bound = OpeningWireBound::for_schedule(&schedule).unwrap();
        let counts = 8 * opening.levels.len();
        assert_eq!(bound.bytes + counts as u64, encoded.len() as u64);
        let nonce_bytes: usize = schedule
            .grind_sites(true, None)
            .filter_map(|site| match site {
                OpeningSite::Grind { bits, .. } => bits,
                OpeningSite::Samples { .. } | OpeningSite::CommitSamples(_) => None,
            })
            .map(|_| size_of::<u64>())
            .sum();
        assert_eq!(bound.nonce_bytes, nonce_bytes as u64);
        bound.check_encoding(&encoded, &schedule).unwrap();
        encoded.push(0);
        assert_eq!(
            bound.check_encoding(&encoded, &schedule),
            Err(WireBoundError::OpeningWireCap)
        );
        encoded.truncate(encoded.len() - 2);
        assert_eq!(
            bound.check_encoding(&encoded, &schedule),
            Err(WireBoundError::OpeningEncoding)
        );
    }
}

pub(crate) fn maximal_committed(context: JoinContext) -> CommittedOpeningProof {
    // The opening runs the selection's source or fallback tier.
    let (selection, trace) = Selection::committed(context).unwrap();
    let leaves = |level: &Level, common: usize| {
        let positions = 1usize << level.d;
        let count = if level.queries == Queries::All {
            positions
        } else {
            positions.min(common)
        };
        (
            Leaves::new(vec![0; count * level.leaf_bytes / 8], level.leaf_bytes / 8).unwrap(),
            vec![
                [0; 4];
                if level.queries == Queries::All {
                    0
                } else {
                    count * level.d
                }
            ],
        )
    };
    let entrance = |schedule: &Schedule, count: usize, common: usize| {
        let mut full = maximal_opening(schedule, ParameterSet::UNPREFIXED);
        let last = full.levels.remove(count - 1);
        let level = schedule.levels().get(count - 1).unwrap();
        let (leaves, digests) = leaves(level, common);
        EntranceProof {
            prefix: full.levels.into_iter().take(count - 1).collect(),
            rounds: last.rounds,
            round_nonces: last.round_nonces,
            overflow: vec![F128::zero(); level.overflow_len()],
            batch_nonce: last.batch_nonce,
            leaves,
            digests,
        }
    };
    let statics = Schedule::static_opening(context.static_geometry).unwrap();
    match selection {
        Selection::TwoRecursions => CommittedOpeningProof::TwoRecursions {
            trace: maximal_opening(&trace, context.parameters),
            statics: maximal_opening(&statics.into_body(), ParameterSet::UNPREFIXED),
        },
        Selection::Join(join) => CommittedOpeningProof::Joined(JoinProof {
            bridge_nonce: maximal_nonce(join.bridge),
            trace: entrance(&trace, join.trace_count, join.query_count),
            statics: entrance(&statics, join.static_count, join.query_count),
            h_root: [0; 32],
            samples: vec![F128::zero(); join.tail.commit_samples()],
            position_nonce: maximal_nonce(join.gq),
            batch_nonce: maximal_nonce(join.gb),
            tail: maximal_opening(&join.tail, ParameterSet::UNPREFIXED),
        }),
    }
}

// keep: (e) rejects oversized or truncated committed openings
#[test]
fn selected_committed_wrappers_match_maximal_real_codec_encodings() {
    use super::BackendWireBound;
    use crate::commitment::{BitsWire, StaticGeometry};
    use crate::whir::wire::WhirCommitment;

    let mut formats = [false; 2];
    for (rows, static_rows, id) in [
        (1, 2, 1),
        (22, 21, 1),
        (22, 22, 1),
        (32, 21, 1),
        (22, 21, 2),
    ]
    .into_iter()
    .chain((20..=27).flat_map(|rows| {
        [2, 25, rows, rows + 1]
            .into_iter()
            .filter(|&static_rows| static_rows <= 25)
            .map(move |static_rows| (rows, static_rows, 1))
    })) {
        let context = JoinContext {
            geometry: BitsGeometry { log_rows: rows },
            static_geometry: StaticGeometry::new(1, static_rows + 1).unwrap(),
            parameters: ParameterSet::new(id).unwrap(),
        };
        let opening = maximal_committed(context);
        let framing = match &opening {
            CommittedOpeningProof::TwoRecursions { trace, statics } => {
                formats[0] = true;
                8 + 8 * (trace.levels.len() + statics.levels.len())
            }
            CommittedOpeningProof::Joined(proof) => {
                formats[1] = true;
                let levels = proof.trace.prefix.len()
                    + proof.statics.prefix.len()
                    + 2
                    + proof.tail.levels.len();
                4 + 8 * levels
            }
        };
        let configuration = Configuration::RV64I;
        let bound = BackendWireBound::committed(context, configuration).unwrap();
        let mut bytes = Vec::new();
        opening.write(&mut bytes, context, configuration).unwrap();
        assert_eq!(bound.opening.bytes + framing as u64, bytes.len() as u64);
        assert_eq!(bound.framed_opening_bytes, bound.opening.bytes);
        bound
            .check_committed(&bytes, context, configuration)
            .unwrap();
        assert_eq!(
            CommittedOpeningProof::read(&bytes, context, configuration),
            Some(opening)
        );
        bytes.push(0);
        assert_eq!(
            bound.check_committed(&bytes, context, configuration),
            Err(WireBoundError::OpeningWireCap)
        );
        bytes.truncate(bytes.len() - 2);
        assert_eq!(
            bound.check_committed(&bytes, context, configuration),
            Err(WireBoundError::OpeningEncoding)
        );
        let commitment = WhirCommitment {
            parameters: context.parameters,
            root: [0; 32],
            // The commitment carries tier 0's commit samples in either mode.
            samples: vec![
                F128::zero();
                Schedule::public_trace(context.geometry, context.parameters)
                    .unwrap()
                    .commit_samples()
            ],
        };
        commitment.send_commitment(|root, samples| {
            assert_eq!(
                bound.framed_commitment_bytes,
                (root.len() + 16 * samples.len()) as u64
            );
        });
        let mut commitment_bytes = Vec::new();
        commitment.write(&mut commitment_bytes);
        let marker = 2 * u64::from(context.parameters != ParameterSet::UNPREFIXED);
        assert_eq!(
            bound.framed_commitment_bytes + marker,
            commitment_bytes.len() as u64
        );
    }
    assert_eq!(formats, [true, true]);
}
