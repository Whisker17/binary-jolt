//! Committed joins kept in the fold part against the CPU prover.

use std::sync::Arc;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_pcs::backend::{CheckedCommitShape, PcsExecutionError};
use binary_jolt_pcs::commit::{
    commit_static, commit_static_with_suite, commit_with_parameters, StaticProverState,
};
use binary_jolt_pcs::levels::JoinedLevels;
use binary_jolt_pcs::open::{
    open_committed_backend_oracle_with_selection, open_committed_with_selection,
};
use binary_jolt_transcript::{LaneInspection, ScriptedLaneInspection};
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::commitment::{BitsGeometry, BitsOpening, FaceClaim, StaticOpening};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript};
use binary_jolt_verifier::whir::join::CommittedOpeningProof;
use binary_jolt_verifier::whir::join_schedule::{JoinSchedule, Selection};
use binary_jolt_verifier::whir::params::{ParameterSet, Schedule, TraceOpening};
use jolt_field::F128;

use super::super::levels::KeptLevels;
use super::super::{
    commit_on, ArenaLaunch, FoldedWhirError, FoldedWhirOracle, StaticCache, StaticKey, StaticRows,
    WhirArena, WhirStream, WhirWorkspace,
};
use super::levels::count;
use super::{rows, Kind, Model};
use crate::device::{fits, ArenaPlan, GpuError, Shape};

fn values(seed: u128, len: usize) -> Vec<F128> {
    (0..len as u128)
        .map(|i| F128::from_raw((seed + i).rotate_left(43) ^ 0x5bd1_e995))
        .collect()
}

/// A committed trace with a static table and claims on both, under the
/// forced join of `(log_rows, bytecode_log)`.
struct JoinCase {
    image: bool,
    geometry: BitsGeometry,
    statics: StaticGeometry,
    selection: Selection,
    rows: Arc<[[u64; 4]]>,
    static_rows: Arc<Vec<[u64; 4]>>,
    static_state: StaticProverState,
    points: [Vec<F128>; 6],
}

impl JoinCase {
    fn new(log_rows: usize, bytecode_log: usize) -> Self {
        let geometry = BitsGeometry { log_rows };
        let statics = StaticGeometry::new(bytecode_log, 2).unwrap();
        let join = Selection::force_join(geometry, statics, ParameterSet::default())
            .unwrap()
            .unwrap();
        let static_rows = Arc::new(rows(statics.log_rows()).to_vec());
        let (_, static_state) = commit_static(
            statics,
            &static_rows,
            &mut recorded_fixture(b"committed-static"),
        )
        .unwrap();
        Self {
            image: true,
            geometry,
            statics,
            selection: Selection::Join(join),
            rows: rows(log_rows),
            static_rows,
            static_state,
            points: [
                values(1, log_rows),
                values(2, 8),
                values(3, 256),
                values(4, bytecode_log),
                values(5, 8),
                values(6, 256),
            ],
        }
    }

    fn join(&self) -> &JoinSchedule {
        let Selection::Join(join) = &self.selection else {
            unreachable!("forced join")
        };
        join
    }

    fn plan(&self, arena: &WhirArena) -> Option<KeptLevels> {
        let join = self.join();
        let statics = Schedule::static_opening(self.statics).unwrap();
        let levels = JoinedLevels::new_resident(
            &join.trace,
            join.trace_count - 1,
            join.query_count,
            &statics.levels()[join.static_count - 1],
            &join.tail,
        )
        .unwrap()?;
        KeptLevels::plan_join(arena, &levels)
    }

    fn commit(&self) -> CheckedCommitShape {
        CheckedCommitShape::trace(
            self.geometry,
            ParameterSet::default(),
            TraceOpening::new(Some(self.statics)),
        )
        .unwrap()
    }

    fn opening(&self) -> (BitsOpening<'_>, StaticOpening<'_>) {
        let [row, column, columns, bytecode_row, face_column, face_columns] = &self.points;
        let face = |row_point| FaceClaim {
            row_point,
            column_point: face_column,
            columns: face_columns,
        };
        (
            BitsOpening {
                geometry: self.geometry,
                row_point: row,
                column_point: column,
                columns,
            },
            StaticOpening {
                geometry: self.statics,
                bytecode: face(bytecode_row),
                image: self.image.then(|| face(&[])),
            },
        )
    }

    /// The CPU prover's proof and transcript state.
    fn expected(&self) -> (CommittedOpeningProof, LaneInspection) {
        let mut transcript = recorded_fixture(b"committed-trace");
        let (_, state) = commit_with_parameters(
            self.geometry,
            ParameterSet::default(),
            TraceOpening::new(Some(self.statics)),
            &self.rows,
            &mut transcript,
        )
        .unwrap();
        let (trace, statics) = self.opening();
        let proof = open_committed_with_selection(
            state,
            &self.static_state,
            &trace,
            &statics,
            self.selection.clone(),
            &mut transcript,
        )
        .unwrap();
        (proof, transcript.state())
    }

    fn open<T: PreparedTranscript>(
        &self,
        oracle: FoldedWhirOracle,
        transcript: &mut T,
    ) -> Result<CommittedOpeningProof, PcsExecutionError<FoldedWhirError>> {
        let (trace, statics) = self.opening();
        let FoldedWhirOracle { state, claim, .. } = oracle;
        let proof = open_committed_backend_oracle_with_selection(
            state,
            &self.static_state,
            &trace,
            &statics,
            self.selection.clone(),
            transcript,
        );
        drop(claim);
        proof
    }
}

fn admitted(case: &JoinCase, log_t: u32, sheets: u32) -> (ArenaPlan, CheckedCommitShape) {
    let commit = case.commit();
    let mut shape = Shape::new(log_t, sheets, Vec::new());
    shape.commit(&commit).unwrap();
    (fits(&shape).unwrap(), commit)
}

// keep: (a) a forced join entering the trace at level 1 or 0 opens byte for byte like the CPU prover with the trace levels, joined oracle and tail kept in the fold part: two interleaves, no folded trace message read back
#[test]
fn kept_joins_open_like_cpu() {
    for (log_t, sheets, log_rows, bytecode_log, entrance, tail) in [
        (14, 4, 16, 15, 1, 1),
        (14, 4, 16, 13, 1, 1),
        (16, 4, 18, 1, 0, 1),
        (17, 4, 19, 1, 0, 2),
    ] {
        let case = JoinCase::new(log_rows, bytecode_log);
        let join = case.join();
        assert_eq!(
            (join.trace_count, join.tail.levels().len()),
            (entrance + 1, tail)
        );
        let (expected, state) = case.expected();
        let (plan, commit) = admitted(&case, log_t, sheets);
        let arena = WhirArena::new(&plan, &commit).unwrap();
        assert!(case.plan(&arena).is_some(), "t{log_rows}");
        let model = Model::new(&plan);
        model.write(arena.rows.offset, case.rows.as_flattened());
        let workspace = Arc::<WhirWorkspace>::default();
        let resident = workspace.resident_rows(case.rows.len());
        let mut transcript = recorded_fixture(b"committed-trace");
        let (_, oracle) = commit_on(
            model.clone(),
            &plan,
            &workspace,
            resident,
            commit,
            &mut transcript,
        )
        .unwrap();
        let committed = model.log.lock().unwrap().len();
        let proof = case.open(oracle, &mut transcript).unwrap();
        assert_eq!(proof, expected, "t{log_rows}");
        assert_eq!(transcript.state(), state, "t{log_rows}");

        let opened = model.log.lock().unwrap()[committed..].to_vec();
        let kept = entrance + tail + join.static_count;
        let statics = &arena.static_layout.as_ref().unwrap().arena;
        assert_eq!(
            model.touching(Kind::Upload, statics.rows, committed),
            [statics.rows.bytes]
        );
        assert_eq!(
            model.touching(Kind::Download, statics.rows, committed),
            Vec::<u64>::new()
        );
        assert_eq!(
            model.touching(Kind::Download, statics.banks.fold, committed),
            vec![32; join.static_count - 1]
        );
        assert_eq!(
            model.touching(Kind::Upload, statics.banks.fold, committed),
            Vec::<u64>::new()
        );
        assert_eq!(count(&opened, "binary_jolt_launch_whir_bridge_tables"), 2);
        assert_eq!(count(&opened, "binary_jolt_launch_whir_interleave"), 2);
        assert_eq!(count(&opened, "binary_jolt_launch_whir_merge"), kept);
        assert_eq!(
            count(&opened, "binary_jolt_launch_whir_merkle_bottom")
                + count(&opened, "binary_jolt_launch_whir_transform_merkle"),
            kept
        );
        let replies = [
            arena.groups,
            arena.open_digests,
            statics.groups,
            statics.open_digests,
        ];
        let downloads: u64 = opened
            .iter()
            .filter(|entry| entry.0 == Kind::Download)
            .filter(|entry| !replies.iter().any(|span| span.holds(entry.1, entry.2)))
            .map(|entry| entry.2)
            .sum();
        let entered = 16_u64 << join.trace.levels()[entrance].c;
        let last = 16_u64 << join.tail.levels().last().unwrap().c;
        let mut trace_reads = vec![32; kept - join.static_count];
        trace_reads.push(last);
        assert_eq!(
            model.touching(Kind::Download, arena.banks.fold, committed),
            trace_reads
        );
        assert!(
            downloads < 2 * last + entered / 2,
            "t{log_rows}: {downloads}"
        );
        assert_eq!(
            model.touching(Kind::Upload, arena.rows, 0),
            Vec::<u64>::new()
        );
    }
}

// keep: (c) both selections reuse only the authenticated static oracle between cuts.
#[test]
fn resident_static_prefixes_and_scalar_tails_match_cpu() -> Result<(), String> {
    for (log_rows, bytecode_log) in [(16, 14), (16, 1), (12, 1)] {
        let mut case = JoinCase::new(log_rows, bytecode_log);
        if bytecode_log == 14 {
            assert!(case.join().static_count > 1);
        }
        let (plan, commit) = admitted(&case, log_rows as u32 - 2, 4);
        let model = Model::new(&plan);
        let arena = WhirArena::new(&plan, &commit).unwrap();
        let statics = &arena.static_layout.as_ref().unwrap().arena;
        let workspace = Arc::<WhirWorkspace>::default();
        model.write(arena.rows.offset, case.rows.as_flattened());
        for joined in [true, false] {
            if !joined {
                case.selection = Selection::TwoRecursions;
                case.image = false;
            }
            let (expected, state) = case.expected();
            let mut transcript = recorded_fixture(b"committed-trace");
            let (_, oracle) = commit_on(
                model.clone(),
                &plan,
                &workspace,
                workspace.resident_rows(case.rows.len()),
                commit.clone(),
                &mut transcript,
            )
            .unwrap();
            let start = model.log.lock().unwrap().len();
            let proof = case
                .open(oracle, &mut transcript)
                .map_err(|err| format!("{log_rows}/{bytecode_log} joined={joined}: {err}"))?;
            assert_eq!(proof, expected);
            assert_eq!(transcript.state(), state);
            assert_eq!(
                count(
                    &model.log.lock().unwrap()[start..],
                    "binary_jolt_launch_whir_interleave"
                ),
                2 * usize::from(joined)
            );
            assert_eq!(
                model.touching(Kind::Upload, statics.rows, 0),
                [statics.rows.bytes]
            );
            assert_eq!(
                model.touching(Kind::Download, statics.rows, 0),
                Vec::<u64>::new()
            );
            let schedule = Schedule::static_opening(case.statics).unwrap();
            let waits = model.query_waits.lock().unwrap();
            assert_eq!(waits.len(), if joined { 1 } else { 2 });
            if joined {
                let join = case.join();
                assert_eq!(
                    waits[0],
                    join.trace_count + join.static_count + join.tail.levels().len()
                );
            }
            let mut reads = vec![
                32;
                if joined {
                    case.join().static_count - 1
                } else {
                    schedule.levels().len() - 1
                }
            ];
            if !joined {
                reads.push(16 << schedule.levels().last().unwrap().c);
            }
            assert_eq!(
                model.touching(Kind::Download, statics.banks.fold, start),
                reads
            );
        }
    }
    Ok(())
}

// keep: (e) ingress binds a program before a cold static upload can mutate device state.
#[test]
fn static_commit_checks_the_admitted_program_before_upload() {
    let case = JoinCase::new(12, 1);
    let (plan, commit) = admitted(&case, 10, 4);
    let model = Model::new(&plan);
    let arena = WhirArena::new(&plan, &commit).unwrap();
    model.write(arena.rows.offset, case.rows.as_flattened());
    let workspace = Arc::<WhirWorkspace>::default();
    let mut root = case.static_state.root();
    root[0] ^= 1;
    let bind = |program| {
        workspace.bind_program(program, case.statics, case.static_state.hash_suite(), root)
    };
    bind([1; 32]).unwrap();
    assert_eq!(bind([2; 32]), Err(FoldedWhirError::Binding));
    let mut transcript = recorded_fixture(b"committed-trace");
    let (_, oracle) = commit_on(
        model.clone(),
        &plan,
        &workspace,
        workspace.resident_rows(case.rows.len()),
        commit,
        &mut transcript,
    )
    .unwrap();
    let before = transcript.state();
    let start = model.log.lock().unwrap().len();
    assert!(matches!(
        case.open(oracle, &mut transcript),
        Err(PcsExecutionError::Backend(FoldedWhirError::Binding))
    ));
    assert_eq!(transcript.state(), before);
    assert_eq!(model.log.lock().unwrap().len(), start);
    assert!(workspace.claim().is_ok());
}

fn model_open(
    case: &JoinCase,
    stream: Arc<dyn WhirStream>,
    plan: &ArenaPlan,
    workspace: &Arc<WhirWorkspace>,
) -> Result<(CommittedOpeningProof, LaneInspection), PcsExecutionError<FoldedWhirError>> {
    let mut transcript = recorded_fixture(b"committed-trace");
    let (_, oracle) = commit_on(
        stream,
        plan,
        workspace,
        workspace.resident_rows(case.rows.len()),
        case.commit()
            .with_hash_suite(case.static_state.hash_suite()),
        &mut transcript,
    )?;
    let before = transcript.state();
    let result = case.open(oracle, &mut transcript);
    if result.is_err() {
        assert_eq!(transcript.state(), before);
    }
    result.map(|proof| (proof, transcript.state()))
}

// keep: (b) the image batch and both statements share one authenticated upload, scoped to the workspace.
#[test]
fn image_and_changed_statement_reuse_only_their_workspace_static_rows() {
    let mut case = JoinCase::new(12, 1);
    let (plan, commit) = admitted(&case, 10, 4);
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let statics = &arena.static_layout.as_ref().unwrap().arena;
    let model = Model::new(&plan);
    model.write(arena.rows.offset, case.rows.as_flattened());
    let workspace = Arc::<WhirWorkspace>::default();
    let staged = StaticRows::new(case.statics, &case.static_rows, &case.static_state).unwrap();
    workspace
        .bind_program(
            [1; 32],
            case.statics,
            case.static_state.hash_suite(),
            case.static_state.root(),
        )
        .unwrap();
    assert_eq!(
        staged.stage_image(&*model, &plan, &workspace, [2; 32]),
        Err(FoldedWhirError::Binding)
    );
    assert!(model.log.lock().unwrap().is_empty());
    let image = |workspace: &WhirWorkspace| {
        let at = staged
            .stage_image(&*model, &plan, workspace, [1; 32])
            .unwrap()
            .unwrap();
        assert_eq!(model.words(at, 4), staged.image());
    };
    image(&workspace);
    let cold = model_open(&case, model.clone(), &plan, &workspace).unwrap();
    assert_eq!(cold, case.expected());
    case.points[0] = values(42, case.geometry.log_rows);
    case.points[3] = values(23, 1);
    case.points[5] = values(71, 256);
    image(&workspace);
    let warm = model_open(&case, model.clone(), &plan, &workspace).unwrap();
    assert_ne!(cold, warm);
    assert_eq!(warm, case.expected());
    let root_reads = || {
        model
            .log
            .lock()
            .unwrap()
            .iter()
            .filter(|&&(kind, offset, _)| {
                kind == Kind::Download && offset == statics.tree.end() - 32
            })
            .count()
    };
    assert_eq!(root_reads(), 1);
    assert_eq!(
        model.touching(Kind::Upload, statics.rows, 0),
        [statics.rows.bytes]
    );
    let fresh = Arc::<WhirWorkspace>::default();
    assert_eq!(
        model_open(&case, model.clone(), &plan, &fresh).unwrap(),
        warm
    );
    assert_eq!(root_reads(), 2);
    assert_eq!(
        model.touching(Kind::Upload, statics.rows, 0),
        [statics.rows.bytes; 2]
    );

    let image_bytes = |committed| {
        let mut shape = Shape::new(10, 4, Vec::new());
        if committed {
            shape.commit(&commit).unwrap();
        }
        shape.memory_image(case.statics.log_image_words()).unwrap();
        shape.memory_image_bytes().unwrap()
    };
    assert_eq!(
        image_bytes(false) - image_bytes(true),
        size_of_val(staged.image()) as u64
    );
}

// keep: (e) a warm workspace rejects both another root and another suite before modifying the static oracle.
#[test]
fn warm_static_cache_rejects_changed_root_or_suite() {
    let mut case = JoinCase::new(12, 1);
    let (plan, commit) = admitted(&case, 10, 4);
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let statics = &arena.static_layout.as_ref().unwrap().arena;
    let model = Model::new(&plan);
    model.write(arena.rows.offset, case.rows.as_flattened());
    let workspace = Arc::<WhirWorkspace>::default();
    let open = |case: &JoinCase| model_open(case, model.clone(), &plan, &workspace);
    let expected = open(&case).unwrap();
    // A real suite change also changes the digest. Hold that digest fixed
    // to verify that the cache checks the suite independently.
    let wrong_suite = StaticKey {
        geometry: case.statics,
        suite: HashSuite::Keccak256,
        root: case.static_state.root(),
    };
    assert_eq!(
        StaticCache::stage(
            &mut workspace.static_cache.lock().unwrap(),
            &*model,
            statics.rows.offset,
            &wrong_suite,
            &case.static_rows,
        ),
        Err(FoldedWhirError::Binding)
    );
    let mut changed = case.static_rows.clone();
    Arc::make_mut(&mut changed)[0][0] ^= 1;
    for (suite, rows) in [
        (HashSuite::Sha3_256, &changed),
        (HashSuite::Keccak256, &case.static_rows),
    ] {
        let (_, changed_state) = commit_static_with_suite(
            suite,
            case.statics,
            rows,
            &mut recorded_fixture(b"committed-static"),
        )
        .unwrap();
        let original = std::mem::replace(&mut case.static_state, changed_state);
        assert!(matches!(
            open(&case),
            Err(PcsExecutionError::Backend(FoldedWhirError::Binding))
        ));
        case.static_state = original;
        assert_eq!(open(&case).unwrap(), expected);
    }
    assert_eq!(
        model.touching(Kind::Upload, statics.rows, 0),
        [statics.rows.bytes]
    );
}

struct CorruptRoot {
    model: Arc<Model>,
    root: u64,
}

impl WhirStream for CorruptRoot {
    fn upload(&self, offset: u64, words: &[u64]) -> Result<(), GpuError> {
        self.model.upload(offset, words)
    }

    fn download(&self, offset: u64, words: &mut [u64]) -> Result<(), GpuError> {
        self.model.download(offset, words)?;
        if offset == self.root {
            words[0] ^= 1;
        }
        Ok(())
    }

    fn zero(&self, offset: u64, bytes: u64) -> Result<(), GpuError> {
        self.model.zero(offset, bytes)
    }

    fn launch(&self, launch: &ArenaLaunch) -> Result<(), GpuError> {
        self.model.launch(launch)
    }
}

// keep: (e) a failed cold root check must release the lease and force fresh authentication on retry.
#[test]
fn corrupted_static_root_allows_a_clean_retry() {
    let case = JoinCase::new(12, 1);
    let (plan, commit) = admitted(&case, 10, 4);
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let statics = &arena.static_layout.as_ref().unwrap().arena;
    let model = Model::new(&plan);
    model.write(arena.rows.offset, case.rows.as_flattened());
    let workspace = Arc::<WhirWorkspace>::default();
    let bad = Arc::new(CorruptRoot {
        model: model.clone(),
        root: statics.tree.end() - 32,
    });
    assert!(matches!(
        model_open(&case, bad, &plan, &workspace),
        Err(PcsExecutionError::Backend(FoldedWhirError::Binding))
    ));
    assert_eq!(
        model_open(&case, model.clone(), &plan, &workspace).unwrap(),
        case.expected()
    );
    assert_eq!(
        model.touching(Kind::Upload, statics.rows, 0),
        [statics.rows.bytes; 2]
    );
}

// keep: (c) each static level has room for its own query set and transpose domain.
#[test]
fn static_levels_fit_through_the_largest_image() {
    for log_words in 2..=26 {
        let statics = StaticGeometry::new(1, log_words).unwrap();
        let commit = CheckedCommitShape::trace(
            BitsGeometry { log_rows: 16 },
            ParameterSet::default(),
            TraceOpening::Committed { statics },
        )
        .unwrap();
        let mut shape = Shape::new(14, 4, Vec::new());
        shape.commit(&commit).unwrap();
        let plan = fits(&shape).unwrap();
        let arena = WhirArena::new(&plan, &commit).unwrap();
        let static_arena = &arena.static_layout.as_ref().unwrap().arena;
        assert!(
            KeptLevels::plan(static_arena, &Schedule::static_opening(statics).unwrap()).is_some(),
            "image exponent {log_words}"
        );
    }
}

// keep: (a) the Ethereum-geometry T26 committed trace keeps its production join in the WHIR open region's fold part
#[test]
fn production_join_at_t26_plans_in_the_fold_part() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let statics = StaticGeometry::configured(configuration, 19, 22).unwrap();
    let geometry = BitsGeometry { log_rows: 26 };
    let parameters = ParameterSet::default();
    let Selection::Join(join) = Selection::new(geometry, statics, parameters).unwrap() else {
        unreachable!("eth T26 selects the join")
    };
    let commit =
        CheckedCommitShape::trace(geometry, parameters, TraceOpening::Committed { statics })
            .unwrap();
    let mut shape = Shape::new(26, 1, Vec::new());
    shape.commit(&commit).unwrap();
    let plan = fits(&shape).unwrap();
    let arena = WhirArena::new(&plan, &commit).unwrap();
    let static_schedule = Schedule::static_opening(statics).unwrap();
    let static_entrance = &static_schedule.levels()[join.static_count - 1];
    let levels = JoinedLevels::new(
        &join.trace,
        join.trace_count - 1,
        join.query_count,
        static_entrance,
        &join.tail,
    )
    .unwrap()
    .unwrap();
    let kept = KeptLevels::plan_join(&arena, &levels).unwrap();
    assert!(kept.induces_static_join());
}

// keep: (a) on a device, a forced join kept in the fold part opens byte for byte like the CPU prover
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_kept_join_opens_like_cpu() {
    device_join_case(16, 15);
}

// keep: (c) compact scalar and multi-level static prefixes authenticate from independent query queues.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite"]
fn device_resident_static_prefixes() {
    device_join_case(16, 14);
    device_join_case(12, 1);
}

#[cfg(feature = "cuda")]
fn device_join_case(log_rows: usize, bytecode_log: usize) {
    use super::super::{commit, ArenaStream};
    use crate::device::{Device, DeviceTelemetry};

    let (log_t, sheets) = (log_rows as u32 - 2, 4);
    let case = JoinCase::new(log_rows, bytecode_log);
    let (expected, state) = case.expected();
    let commit_shape = case.commit();
    let mut shape = Shape::new(log_t, sheets, Vec::new());
    shape.commit(&commit_shape).unwrap();
    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let arena = WhirArena::new(device.plan(), &commit_shape).unwrap();
    ArenaStream(ctx.clone())
        .upload(arena.rows.offset, case.rows.as_flattened())
        .unwrap();
    for scheduled in [false, true] {
        let mut transcript = recorded_fixture(b"committed-trace");
        let resident = ctx.resident_rows(case.rows.len());
        let (_, oracle) = commit(&ctx, resident, commit_shape.clone(), &mut transcript).unwrap();
        let before = DeviceTelemetry::now();
        let proof = if scheduled {
            case.open(oracle, transcript.integer_prover_transcript())
        } else {
            case.open(oracle, &mut transcript)
        }
        .unwrap();
        let delta = DeviceTelemetry::now().since(before);
        assert_eq!(delta.whir_query_waits, 1);
        assert_eq!(delta.whir_scalar_windows > 0, scheduled);
        assert_eq!(proof, expected, "t{log_rows}");
        assert_eq!(transcript.state(), state, "t{log_rows}");
    }
}
