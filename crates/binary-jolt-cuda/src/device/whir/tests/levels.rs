//! The host model's definitions of the kept levels' gather, induction and
//! sample-weight kernels, from `cuda/whir/ntt.cu`'s, `cuda/whir/gather.cu`'s
//! and `cuda/whir/open.cu`'s comments, and kept-level openings against the
//! CPU prover.

use std::sync::Arc;

use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_pcs::levels::JoinedLevels;
use binary_jolt_pcs::ntt::Encoder;
use binary_jolt_pcs::query::LevelZeroQueryCapacity;
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::join::JoinContext;
use binary_jolt_verifier::whir::join_schedule::Selection;
use binary_jolt_verifier::whir::params::{Level, ParameterSet, Schedule, TraceOpening};
use jolt_field::F128;

use super::super::launch::PHI_ELEMENTS;
use super::super::levels::{encode_launches, EncodeAt, KeptLevels};
use super::super::{commit_on, ArenaLaunch, WhirArena, WhirWorkspace, OOD_SAMPLES};
use super::{admitted_with, Case, Kind, Model};
use crate::device::launch::blocks_for;
use crate::device::plan::WhirReadbackOracle;
use crate::device::whir::layout::OracleLayout;
use crate::device::{fits, ArenaPlan, Refusal, Shape};

/// One-lane adjoint layers `low..low + count`: each pair of a run of
/// `2^(layer+1)` entries becomes `(a + b, b + t·(a + b))`, with `t` the sum of
/// the layer's constants over the set bits of the run index.
fn adjoint(domain: &mut [F128], bases: &[F128], code_log: u32, low: u32, count: u32) {
    for layer in low..low + count {
        let start = OracleLayout::basis_offset(code_log, layer) as usize;
        let basis = &bases[start..][..(code_log - layer - 1) as usize];
        let half = 1_usize << layer;
        for (run, block) in domain.chunks_exact_mut(2 * half).enumerate() {
            let twiddle = basis
                .iter()
                .enumerate()
                .filter(|&(bit, _)| run >> bit & 1 == 1)
                .fold(F128::from_raw(0), |sum, (_, &base)| sum + base);
            let (top, bottom) = block.split_at_mut(half);
            for (top, bottom) in top.iter_mut().zip(bottom) {
                let sum = *top + *bottom;
                *bottom += twiddle * sum;
                *top = sum;
            }
        }
    }
}

impl Model {
    pub(super) fn kept(&self, launch: ArenaLaunch) {
        match launch {
            ArenaLaunch::GatherOracle {
                codeword,
                code_words,
                tree,
                nodes,
                indices,
                leaf_output,
                digest_output,
                queries,
                siblings,
                leaf_words,
                blocks,
            } => {
                let width = u64::from(leaf_words);
                assert_eq!(
                    blocks,
                    blocks_for((queries * width).max(siblings * 4)).unwrap()
                );
                assert!(width.is_power_of_two() && (2..=64).contains(&width));
                for (i, item) in self.words(indices, queries).into_iter().enumerate() {
                    if item < code_words / width {
                        let leaf = self.words(codeword + item * width * 8, width);
                        self.write(leaf_output + i as u64 * width * 8, &leaf);
                    }
                }
                let digest_indices = indices + queries * 8;
                for (i, node) in self.words(digest_indices, siblings).into_iter().enumerate() {
                    if node < nodes {
                        let digest = self.words(tree + node * 32, 4);
                        self.write(digest_output + i as u64 * 32, &digest);
                    }
                }
            }
            ArenaLaunch::Zero {
                domain,
                domain_len,
                blocks,
            } => {
                assert!(domain_len.is_power_of_two());
                assert_eq!(blocks, blocks_for(domain_len).unwrap());
                self.write(domain, &vec![0; 2 * domain_len as usize]);
            }
            ArenaLaunch::Scatter {
                domain,
                positions,
                coefficients,
                bases,
                domain_len,
                count,
                bases_len,
                code_log,
                layers,
                blocks,
            } => {
                assert_eq!(domain_len, 1 << code_log);
                assert!((1..=3).contains(&layers) && layers < code_log);
                assert!(OracleLayout::basis_offset(code_log, layers) <= bases_len);
                assert_eq!(blocks, blocks_for(count).unwrap());
                let mut values = self.values(domain, domain_len);
                let coefficients = self.values(coefficients, count);
                let positions = self.words(positions, count);
                assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
                for (position, coefficient) in positions.into_iter().zip(coefficients) {
                    values[position as usize] = coefficient;
                }
                let bases = self.values(bases, bases_len);
                adjoint(&mut values, &bases, code_log, 0, layers);
                self.put(domain, &values);
            }
            ArenaLaunch::Transpose {
                domain,
                bases,
                domain_len,
                bases_len,
                code_log,
                high,
                count,
                blocks,
            } => {
                assert_eq!(domain_len, 1 << code_log);
                assert!((1..=4).contains(&count) && count <= high + 1 && high + 1 < code_log);
                assert!(OracleLayout::basis_offset(code_log, high + 1) <= bases_len);
                assert_eq!(blocks, blocks_for(domain_len >> count).unwrap());
                let mut values = self.values(domain, domain_len);
                let bases = self.values(bases, bases_len);
                adjoint(&mut values, &bases, code_log, high + 1 - count, count);
                self.put(domain, &values);
            }
            ArenaLaunch::Merge {
                scale,
                domain,
                weight,
                domain_len,
                message_len,
                blocks,
            } => {
                assert!(message_len.is_power_of_two() && message_len <= domain_len);
                assert_eq!(blocks, blocks_for(message_len).unwrap());
                let domain = self.values(domain, domain_len);
                let mut sums = self.values(weight, message_len);
                if let Some(scale) = scale {
                    for value in &mut sums {
                        *value *= super::super::element(scale);
                    }
                }
                for coset in domain.chunks_exact(message_len as usize) {
                    sums.iter_mut()
                        .zip(coset)
                        .for_each(|(sum, &value)| *sum += value);
                }
                self.put(weight, &sums);
            }
            ArenaLaunch::Interleave {
                source: _,
                target,
                even,
                odd,
                even_len,
                odd_len,
                half,
                blocks,
            } => {
                assert!([even_len, odd_len, half]
                    .iter()
                    .all(|len| len.is_power_of_two()));
                assert!(even_len <= half && odd_len <= half);
                assert_eq!(blocks, blocks_for(half).unwrap());
                let sources = [self.values(even, even_len), self.values(odd, odd_len)];
                let joined: Vec<F128> = (0..2 * half as usize)
                    .map(|t| {
                        let source = &sources[t % 2];
                        source.get(t / 2).copied().unwrap_or(F128::from_raw(0))
                    })
                    .collect();
                self.put(target, &joined);
            }
            ArenaLaunch::SampleWeight {
                tables,
                weight,
                len,
                sample_low,
                sample_high,
                samples,
                blocks,
            } => {
                assert!((1..=2).contains(&samples) && len == sample_low * sample_high);
                assert_eq!(blocks, blocks_for(len).unwrap());
                let (low_len, high_len) = (sample_low as usize, sample_high as usize);
                let count = samples as usize;
                let table = self.values(tables, u64::from(samples) * (sample_low + sample_high));
                let (low, high) = table.split_at(count * low_len);
                let mut sums = self.values(weight, len);
                for (t, sum) in sums.iter_mut().enumerate() {
                    for s in 0..count {
                        *sum += low[s * low_len + t % low_len] * high[s * high_len + t / low_len];
                    }
                }
                self.put(weight, &sums);
            }
            other => unreachable!("{}", other.name()),
        }
    }
}

/// The launches of `name` in `log`.
pub(super) fn count(log: &[(Kind, u64, u64)], name: &'static str) -> usize {
    log.iter()
        .filter(|entry| entry.0 == Kind::Launch(name))
        .count()
}

// keep: (a) an opening whose levels 1.. stay in the fold part matches the CPU prover byte for byte under both hash suites, encodes, induces and folds every later level on the device and copies no folded message out before the last level
#[test]
fn kept_levels_open_like_cpu() {
    for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
        for (log_t, sheets, log_rows) in [(14, 4, 16), (17, 4, 19)] {
            let (plan, shape) = admitted_with(log_t, sheets, log_rows, suite);
            let arena = WhirArena::new(&plan, &shape).unwrap();
            assert!(arena.retain_codeword);
            let schedule = shape.plan().schedule().clone();
            let levels = schedule.levels();
            assert!(levels.len() > 1, "{log_rows}");
            assert!(KeptLevels::plan(&arena, &schedule).is_some(), "{log_rows}");
            let model = Model::new(&plan);
            let case = Case::with_suite(log_rows, suite);
            model.write(arena.rows.offset, case.rows.as_flattened());
            let mut transcript = recorded_fixture(b"folded-whir");
            let workspace = Arc::<WhirWorkspace>::default();
            let resident = workspace.resident_rows(case.rows.len());
            let (commitment, oracle) = commit_on(
                model.clone(),
                &plan,
                &workspace,
                resident,
                shape,
                &mut transcript,
            )
            .unwrap();
            let committed = model.log.lock().unwrap().len();
            case.check(&commitment, oracle, &mut transcript);

            let opened = model.log.lock().unwrap()[committed..].to_vec();
            let later = levels.len() - 1;
            let bottoms = count(&opened, "binary_jolt_launch_whir_merkle_bottom")
                + count(&opened, "binary_jolt_launch_whir_transform_merkle");
            let merges = count(&opened, "binary_jolt_launch_whir_merge");
            let weights = count(&opened, "binary_jolt_launch_whir_sample_weight");
            let gathers = count(&opened, "binary_jolt_launch_whir_oracle_gather");
            assert_eq!(
                (bottoms, merges, weights, gathers),
                (later, later, later, later + 1)
            );
            assert_eq!(count(&opened, "binary_jolt_launch_whir_digest_gather"), 0);
            let bridge = Kind::Launch("binary_jolt_launch_whir_bridge_weight");
            let sampled = &opened[..opened.iter().position(|entry| entry.0 == bridge).unwrap()];
            assert_eq!(count(sampled, "binary_jolt_launch_whir_expand_samples"), 1);
            let banks = &arena.banks;
            let input_bytes: u64 = sampled
                .iter()
                .filter(|entry| {
                    entry.0 == Kind::Upload
                        && [banks.tables, banks.fold]
                            .iter()
                            .any(|span| span.holds(entry.1, entry.2))
                })
                .map(|entry| entry.2)
                .sum();
            let high = log_rows + 1 - 8;
            let sample_entries = 256 + (1 << (high / 2)) + (1 << high.div_ceil(2));
            let equality_entries = (1 << (log_rows / 2)) + (1 << log_rows.div_ceil(2));
            let expected =
                16 * (PHI_ELEMENTS + equality_entries + OOD_SAMPLES as u64 * sample_entries);
            assert_eq!(input_bytes, expected);
            // Besides query replies, only roots, records, answers, overflow and
            // the last level's message and weight come back.
            let last = levels.last().unwrap();
            let replies = [arena.groups, arena.open_digests];
            let downloads: Vec<u64> = opened
                .iter()
                .filter(|entry| entry.0 == Kind::Download)
                .filter(|entry| !replies.iter().any(|span| span.holds(entry.1, entry.2)))
                .map(|entry| entry.2)
                .collect();
            let level_one = 16_u64 << levels[0].c;
            assert!(downloads.iter().sum::<u64>() < level_one, "{downloads:?}");
            let finals = downloads.iter().filter(|&&bytes| bytes == 16 << last.c);
            assert_eq!(finals.count(), 2, "{log_rows}");
            assert_eq!(
                model.touching(Kind::Upload, arena.rows, 0),
                Vec::<u64>::new()
            );
        }
    }
}

// keep: (a) the one-sheet trace arenas of log T 18 to 26 keep every later WHIR level in the fold part
#[test]
fn trace_arenas_keep_later_levels() {
    for log_t in [18, 20, 22, 24, 25, 26] {
        let commit = CheckedCommitShape::trace(
            BitsGeometry {
                log_rows: log_t as usize,
            },
            ParameterSet::trace(1).unwrap(),
            TraceOpening::Public,
        )
        .unwrap();
        let mut shape = Shape::new(log_t, 1, Vec::new());
        shape.commit(&commit).unwrap();
        let plan = fits(&shape).unwrap();
        let arena = WhirArena::new(&plan, &commit).unwrap();
        let schedule = commit.plan().schedule();
        assert!(schedule.levels().len() > 1, "{log_t}");
        assert!(KeptLevels::plan(&arena, schedule).is_some(), "{log_t}");
    }
}

// keep: (b) a T26 selected join keeps the large first level and exports at its entrance
#[test]
fn trace_arena_keeps_selected_join_prefix() {
    let geometry = BitsGeometry { log_rows: 26 };
    let parameters = ParameterSet::trace(1).unwrap();
    let statics = StaticGeometry::new(2, 18).unwrap();
    let selection = Selection::new(geometry, statics, parameters).unwrap();
    let join = match selection {
        Selection::Join(join) => Some(join),
        Selection::TwoRecursions => None,
    }
    .unwrap();
    let commit =
        CheckedCommitShape::trace(geometry, parameters, TraceOpening::Committed { statics })
            .unwrap();
    let mut shape = Shape::new(geometry.log_rows as u32, 1, Vec::new());
    shape.commit(&commit).unwrap();
    let plan = fits(&shape).unwrap();
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let export_level = join.trace_count - 1;
    let kept =
        KeptLevels::plan_prefix(&arena, &join.trace, export_level, join.query_count).unwrap();
    assert_eq!(export_level, 1);
    assert!(kept.keeps(0));
    assert!(!kept.keeps(export_level));
    let entrance = &join.trace.levels()[export_level];
    assert_eq!(32 << entrance.c, 4 << 20);
    let table = DomainTable::new(entrance.c, entrance.d).unwrap();
    let encoder = Encoder::new(&table, entrance.c, entrance.d, 1 << entrance.k).unwrap();
    let layout = OracleLayout::from_encoder(&encoder).unwrap();
    assert_eq!(
        layout.opening_forward_passes().collect::<Vec<_>>(),
        [(16, 9), (7, 8)]
    );
    // Verify L0 fuses `(8, 8, 6)` and L1 keeps SM120-safe `(9, 8)` + `MerkleBottom`.
    let l0_launches = arena.encoding().unwrap();
    let l0_ntt: Vec<(u32, u32, bool)> = l0_launches
        .iter()
        .filter_map(|launch| match *launch {
            ArenaLaunch::Transform { high, count, .. } => Some((high, count, false)),
            ArenaLaunch::TransformMerkle { high, count, .. } => Some((high, count, true)),
            _ => None,
        })
        .collect();
    assert_eq!(l0_ntt, [(21, 8, false), (13, 8, false), (5, 6, true)]);
    assert!(!l0_launches
        .iter()
        .any(|launch| matches!(launch, ArenaLaunch::MerkleBottom { .. })));
    let l1_at = EncodeAt {
        message: 0,
        codeword: 0,
        tree: 0,
        bases: 0,
        leaf_words: 64,
    };
    let l1_launches = encode_launches(&layout, &l1_at, layout.opening_forward_passes()).unwrap();
    let l1_ntt: Vec<(u32, u32, bool)> = l1_launches
        .iter()
        .filter_map(|launch| match *launch {
            ArenaLaunch::Transform { high, count, .. } => Some((high, count, false)),
            ArenaLaunch::TransformMerkle { high, count, .. } => Some((high, count, true)),
            _ => None,
        })
        .collect();
    assert_eq!(l1_ntt, [(16, 9, false), (7, 8, false)]);
    assert_eq!(
        l1_launches
            .iter()
            .filter(|launch| matches!(launch, ArenaLaunch::MerkleBottom { .. }))
            .count(),
        1
    );
}

fn check_replies(
    plan: &ArenaPlan,
    arena: &WhirArena,
    levels: &[Level],
    entrance: Option<usize>,
    tail: &[Level],
) {
    let mut reserved = 0;
    for (index, level) in levels.iter().chain(tail).enumerate() {
        let capacity = match entrance.filter(|_| index + 1 == levels.len()) {
            Some(queries) => LevelZeroQueryCapacity::selected(level, queries).unwrap(),
            None => LevelZeroQueryCapacity::new(level).unwrap(),
        };
        reserved += capacity.output_bytes().unwrap();
        assert!(arena.open_indices.bytes >= capacity.index_bytes().unwrap());
        assert!(arena.open_digests.bytes >= capacity.siblings() as u64 * 32);
        assert!(arena.groups.bytes >= (capacity.queries() * level.leaf_bytes) as u64);
    }
    let slot = arena.readback_oracle.unwrap();
    assert!(matches!(
        slot,
        WhirReadbackOracle::Trace | WhirReadbackOracle::Static
    ));
    assert!(plan.whir_readback_range(slot).len() as u64 >= reserved);
}

fn check_placement(
    geometry: BitsGeometry,
    statics: StaticGeometry,
    parameters: ParameterSet,
) -> Result<u64, Refusal> {
    let commit =
        CheckedCommitShape::trace(geometry, parameters, TraceOpening::Committed { statics })
            .unwrap();
    let mut shape = Shape::new(geometry.log_rows as u32, 1, Vec::new());
    shape.commit(&commit)?;
    let plan = fits(&shape)?;
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let other = &arena.static_layout.as_ref().unwrap().arena;
    assert!(plan
        .whir_openings
        .iter()
        .any(|p| Arc::ptr_eq(p, &arena.opening)));
    let schedule = Schedule::static_opening(statics).unwrap();
    match Selection::new(geometry, statics, parameters).unwrap() {
        Selection::TwoRecursions => {
            let trace = commit.plan().schedule();
            let _ = KeptLevels::plan(&arena, trace).unwrap();
            let _ = KeptLevels::plan(other, &schedule).unwrap();
            check_replies(&plan, &arena, trace.levels(), None, &[]);
            check_replies(&plan, other, schedule.levels(), None, &[]);
        }
        Selection::Join(join) => {
            let trace = &join.trace.levels()[..join.trace_count];
            let prefix = &schedule.levels()[..join.static_count];
            let request = JoinedLevels::new_resident(
                &join.trace,
                join.trace_count - 1,
                join.query_count,
                prefix.last().unwrap(),
                &join.tail,
            )
            .unwrap()
            .unwrap();
            let _ = KeptLevels::plan_join(&arena, &request).unwrap();
            let _ =
                KeptLevels::plan_prefix(other, &schedule, join.static_count - 1, join.query_count)
                    .unwrap();
            check_replies(
                &plan,
                &arena,
                trace,
                Some(join.query_count),
                join.tail.levels(),
            );
            check_replies(&plan, other, prefix, Some(join.query_count), &[]);
            let first = &join.tail.levels()[0];
            let oracle = (16_u64 << (first.d + first.k)) + ((2_u64 << first.d) - 1) * 32;
            assert!(arena.banks.fold.bytes >= oracle + (32 << (join.m + 1)));
        }
    }
    Ok(arena.banks.fold.bytes)
}

// keep: (b) the set-4 tail needs over 256 MiB for both the forced T20 join and the selected T21 join.
#[test]
fn selected_t20_join_reserves_tail_and_entrances() {
    let parameters = ParameterSet::default();
    let static_geometry = StaticGeometry::new(1, 24).unwrap();
    let t20 = BitsGeometry { log_rows: 20 };
    assert_eq!(
        Selection::new(t20, static_geometry, parameters).unwrap(),
        Selection::TwoRecursions
    );
    let forced = Selection::force_join(t20, static_geometry, parameters)
        .unwrap()
        .unwrap();
    let t21 = BitsGeometry { log_rows: 21 };
    let (selection, _, _, tail) = Selection::committed_with_source(JoinContext {
        geometry: t21,
        static_geometry,
        parameters,
    })
    .unwrap();
    let Selection::Join(join) = selection else {
        unreachable!("T21 selects a join")
    };
    let first = &join.tail.levels()[0];
    assert_eq!(
        (tail.unwrap().id(), join.m, first.k, first.d),
        (4, 19, 5, 19)
    );
    assert_eq!(forced.tail, join.tail);
    for geometry in [t20, t21] {
        assert!(check_placement(geometry, static_geometry, parameters).unwrap() > 256 << 20);
    }
}

// keep: (c) each admitted production selection fits its chain and all outstanding replies.
#[test]
fn admitted_trace_static_pairs_keep_the_selected_chain() {
    for log_rows in 7..=26 {
        for static_log in 2..=25 {
            let geometry = BitsGeometry { log_rows };
            let statics = StaticGeometry::new(1, static_log + 1).unwrap();
            let placed = check_placement(geometry, statics, ParameterSet::default());
            assert!(
                matches!(placed, Ok(_) | Err(Refusal::Exceeds { .. })),
                "trace {log_rows}, static {static_log}: {placed:?}"
            );
        }
    }
}

// keep: (a) on a device, openings that keep levels 1.. in the fold part match the CPU prover byte for byte under both hash suites, including a four-level schedule whose last level has 16-lane leaves
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_kept_levels_open_like_cpu_large() {
    use super::super::{commit, ArenaStream, WhirStream};
    use super::commit_shape;
    use crate::device::{Device, DeviceTelemetry};

    for suite in [HashSuite::Sha3_256, HashSuite::Keccak256] {
        for (log_t, sheets, log_rows, levels) in [
            (14, 4, 16, 2),
            (17, 4, 19, 3),
            (20, 4, 22, 3),
            (22, 4, 24, 4),
        ] {
            let commit_shape = commit_shape(log_rows, suite);
            let mut shape = Shape::new(log_t, sheets, Vec::new());
            shape.commit(&commit_shape).unwrap();
            let device = Device::new(0, &shape).unwrap();
            let ctx = device.begin().unwrap();
            let arena = WhirArena::new(device.plan(), &commit_shape).unwrap();
            let schedule = commit_shape.plan().schedule();
            assert_eq!(schedule.levels().len(), levels, "{log_rows}");
            assert!(KeptLevels::plan(&arena, schedule).is_some(), "{log_rows}");
            let case = Case::with_suite(log_rows, suite);
            let rows = ArenaStream(ctx.clone());
            rows.upload(arena.rows.offset, case.rows.as_flattened())
                .unwrap();
            for scheduled in [false, true] {
                use binary_jolt_verifier::transcript::PreparedTranscript;
                let mut transcript = recorded_fixture(b"folded-whir");
                let resident = ctx.resident_rows(case.rows.len());
                let (commitment, oracle) =
                    commit(&ctx, resident, commit_shape.clone(), &mut transcript).unwrap();
                if scheduled {
                    let before = DeviceTelemetry::now();
                    case.check(&commitment, oracle, transcript.integer_prover_transcript());
                    let delta = DeviceTelemetry::now().since(before);
                    assert_eq!(delta.whir_query_waits, 1);
                    assert!(delta.whir_scalar_windows > 0);
                } else {
                    case.check(&commitment, oracle, &mut transcript);
                }
            }
        }
    }
}

// keep: (c) a one-round scalar level reuses its dead inputs for closing and exports only proof values
#[test]
fn scalar_closing_reuses_a_single_target_pair() {
    use super::super::fold::{FoldPlace, ScalarFold};

    let (plan, shape) = super::admitted(7, 1, 7);
    let arena = WhirArena::new(&plan, &shape).unwrap();
    let model = Model::new(&plan);
    let [target, first] = arena.banks.level_zero(arena.rows.offset).targets;
    let place = FoldPlace {
        first,
        from_rows: false,
        targets: [target; 2],
    };
    let values = [1, 2, 3, 4, 5, 6, 7, 8].map(F128::from_raw);
    model.put(first.0, &values);
    model.put(first.1, &values);
    let (mut fold, record) = ScalarFold::new(place, 8, 1)
        .unwrap()
        .begin_prepared(&*model, &arena, &[])
        .unwrap();
    assert!(record.is_some());
    assert!(fold.finish_kept(&arena).is_err());
    assert!(fold
        .bind(&*model, &arena, F128::from_raw(0))
        .unwrap()
        .is_none());
    assert_eq!(fold.finish_kept(&arena).unwrap(), (target, 4));
    assert_eq!(
        model.touching(Kind::Download, arena.banks.fold, 0),
        Vec::<u64>::new()
    );
    let (mut closing, final_values) = fold.finish_terminal(&*model, &arena, 2, false).unwrap();
    let [a, _, b, _, c, _, d, _] = values;
    assert_eq!(final_values.message, [a, b, c, d]);
    assert_eq!(final_values.overflow, Vec::<F128>::new());
    let square = |x: F128| x * x;
    assert_eq!(
        final_values.record,
        Some([square(a + c), square(a + b + c + d)])
    );
    let one = F128::from_raw(1);
    assert_eq!(
        closing.bind(&*model, &arena, one).unwrap(),
        Some([square(b), square(b + d)])
    );
    let before = model.launches();
    assert!(closing.bind(&*model, &arena, one).unwrap().is_none());
    assert_eq!(model.launches(), before);
    assert_eq!(
        model.touching(Kind::Download, arena.banks.fold, 0),
        [4 * 16]
    );
}

// keep: (c) compact bridges expand both face projections and singular challenges exactly
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_compact_bridge_tables_match_definitions() {
    use super::super::{fold::read, ArenaStream, WhirStream};
    use super::commit_shape;
    use crate::device::Device;

    let commit = commit_shape(10, HashSuite::Sha3_256);
    let mut shape = Shape::new(10, 1, Vec::new());
    shape.commit(&commit).unwrap();
    let device = Device::new(0, &shape).unwrap();
    let stream = ArenaStream(device.begin().unwrap());
    let model = Model::new(device.plan());
    let arena = WhirArena::new(device.plan(), &commit).unwrap();
    let inputs = arena.banks.params;
    let tables = arena.banks.tables.offset;
    for (log_rows, points, alpha, scale) in [(1, 1, 0, 1), (7, 2, 1, 0), (10, 2, 19, 1)] {
        let mut fields = Vec::new();
        for face in 0..points {
            fields.extend([
                F128::from_raw(alpha),
                F128::from_raw(if face == 0 { 1 } else { scale }),
            ]);
            fields.push(F128::from_raw((1 << 127) | 0x5b));
            fields.extend((1..log_rows).map(|i| F128::from_raw((i % 5).into())));
            fields.push(F128::from_raw(face.into()));
        }
        let launch = ArenaLaunch::BridgeTables {
            inputs,
            tables,
            log_rows,
            points,
        };
        arena.admit(&[launch]).unwrap();
        model.put(inputs, &fields);
        model.launch(&launch).unwrap();
        stream
            .upload(inputs, &model.words(inputs, 2 * fields.len() as u64))
            .unwrap();
        stream.launch(&launch).unwrap();
        let len = u64::from(points)
            * (PHI_ELEMENTS + (1 << (log_rows / 2)) + (1 << log_rows.div_ceil(2)));
        assert_eq!(
            read(&stream, tables, len as usize).unwrap(),
            model.values(tables, len)
        );
    }
}
