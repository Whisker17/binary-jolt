#![expect(
    clippy::unwrap_used,
    reason = "fixtures use admitted shapes and known reservations"
)]

use super::admission::RECORD_BYTES;
use super::{
    fits, fits_regenerating, Refusal, Rv64iPlanError, Shape, StrictReleaseCapacities, WhirExtents,
    ARENA_RESERVE_BYTES, DEVICE_BYTES, EXPAND, OPEN, OUTER,
};
use crate::device::expand::ExpandCapacity;
use crate::device::plan::{ArenaPlan, Region, ALIGN, SCRATCH_BYTES};
use crate::device::whir::{STATIC_OPEN, STATIC_ROWS};
use binary_jolt_arith::integer::{placement::RecordPlacement, MOpcode};
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_pcs::query::LevelZeroQueryCapacity;
use binary_jolt_prover::test_programs::{
    program_fixture, program_words_fixture_with_facts, Program,
};
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::whir::join_schedule::Selection;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use proptest::prelude::*;
use std::error::Error;

fn committed_shape(log_t: u32, sheets: u32, log_rows: u32, set: u8) -> Result<Shape, Refusal> {
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: log_rows as usize,
        },
        ParameterSet::trace(set).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    let mut shape = Shape::new(log_t, sheets, vec![22]);
    shape.commit(&commit)?;
    Ok(shape)
}

fn committed(log_t: u32, sheets: u32, log_rows: u32, set: u8) -> Result<ArenaPlan, Refusal> {
    fits(&committed_shape(log_t, sheets, log_rows, set)?)
}

fn region<'a>(plan: &'a ArenaPlan, name: &str) -> &'a Region {
    &plan
        .regions()
        .iter()
        .find(|(region, _)| region.name == name)
        .unwrap()
        .0
}

// keep: (b) a typed batch replaces just its own estimate
#[test]
fn typed_router_and_memory_batches_replace_their_estimates() {
    let log_t = 10;
    let (_, _, witness) = program_fixture(Program::CountingLoop, log_t);
    let layout = witness.layout();
    let bytecode = witness.bytecode();
    let families = FamilyDescriptor::new(layout, usize::from(log_t), &[], &[]).unwrap();
    let mut shape = Shape::new(u32::from(log_t), 1, vec![]);
    let names = [
        "router.slots",
        "router.cycles native and links",
        "memory.read",
        "memory.value",
        "memory.bytecode",
    ];
    let sizes = |shape: &Shape| {
        let plan = fits(shape).unwrap();
        names.map(|name| {
            let estimate = region(&plan, name);
            assert!(estimate.estimated);
            estimate.bytes >> log_t
        })
    };
    assert_eq!(sizes(&shape), [21, 63, 100, 24, 21]);
    shape.router_slots(layout, bytecode, 0, 0).unwrap();
    shape.memory_read(layout).unwrap();
    assert_eq!(sizes(&shape), [0, 63, 0, 24, 21]);
    shape
        .router_cycles(layout, bytecode, &families, &[])
        .unwrap();
    shape.memory_value(layout).unwrap();
    shape.memory_bytecode(layout.log_K_bytecode()).unwrap();
    assert_eq!(sizes(&shape), [0; 5]);
}

// keep: (a) the target chunk fits with a single committed row array and compact input slots
#[test]
fn target_shape_fits() {
    let plan = committed(26, 1, 26, 1).unwrap();
    let region = |name| region(&plan, name);
    assert!(plan.bytes() <= DEVICE_BYTES);
    assert_eq!(region("committed rows").bytes, 2 << 30);
    assert_eq!(region("WHIR commit codeword").bytes, 4 << 30);
    assert_eq!(region("WHIR commit codeword").last, OPEN);
    assert_eq!(region("level-0 Merkle tree").bytes, (512 << 20) - 32);
    assert!(plan.upload_bytes() < region("committed rows").bytes as usize);
    for name in ["checkpoint and value tape A", "checkpoint and value tape B"] {
        assert_eq!(region(name).bytes as usize, plan.upload_bytes());
    }
    assert!(matches!(
        fits(&Shape::new(26, 32, vec![22])),
        Err(Refusal::Exceeds { .. })
    ));
}

// keep: (c) both working placements must leave room for the live oracle arena
#[test]
fn streaming_cut_charges_oracles_before_allocation() -> Result<(), Refusal> {
    let mut shape = committed_shape(26, 1, 26, 1)?;
    let working = fits_regenerating(&shape)?.bytes();
    let remaining = DEVICE_BYTES - ARENA_RESERVE_BYTES - working;
    shape.external_oracles(remaining);
    assert_eq!(fits(&shape)?.bytes(), working);
    shape.external_oracles(remaining + 1);
    assert!(matches!(fits(&shape), Err(Refusal::Exceeds { .. })));
    assert!(matches!(
        fits_regenerating(&shape),
        Err(Refusal::Exceeds { .. })
    ));
    Ok(())
}

// keep: (a) the reference T26 arena accounts for every live continuation and advice lease.
#[test]
fn target_continuation_shape_fits() {
    let mut shape = Shape::new(26, 1, vec![22]);
    let trace = |opening| {
        CheckedCommitShape::trace(
            BitsGeometry { log_rows: 26 },
            ParameterSet::trace(1).unwrap(),
            opening,
        )
        .unwrap()
    };
    shape.commit(&trace(TraceOpening::Public)).unwrap();
    shape.continuation_snapshots(25, 3).unwrap();
    let advice_bytes = 32 << 20;
    let memory = MemoryLayout::new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: advice_bytes,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(32),
    });
    shape
        .continuation_advice(AdviceRegion::new(&memory, advice_bytes).unwrap())
        .unwrap();
    let public = fits(&shape).unwrap();
    assert!(public.bytes() <= DEVICE_BYTES);
    shape.tables.assert_disjoint(&public);
    let statics = StaticGeometry::new(2, 18).unwrap();
    shape
        .commit(&trace(TraceOpening::Committed { statics }))
        .unwrap();
    let committed = fits(&shape).unwrap();
    assert!(committed.bytes() <= DEVICE_BYTES);
    shape.tables.assert_disjoint(&committed);
    let regenerating = fits_regenerating(&shape).unwrap();
    shape.tables.assert_disjoint(&regenerating);
}

// keep: (b) a retained continuation trace can defer a larger joined entrance reply.
#[test]
fn continuation_readback_covers_joined_entrance() -> Result<(), Box<dyn Error>> {
    let geometry = BitsGeometry { log_rows: 16 };
    let parameters = ParameterSet::trace(1)?;
    let statics = StaticGeometry::new(2, 16)?;
    let commit =
        CheckedCommitShape::trace(geometry, parameters, TraceOpening::Committed { statics })?;
    let join = Selection::force_join(geometry, statics, parameters)?
        .ok_or("expected a join for this fixture")?;
    let mut needed = commit.query_capacity().output_bytes()?;
    for (index, level) in join
        .trace
        .levels()
        .iter()
        .enumerate()
        .take(join.trace_count)
        .skip(1)
    {
        let ordinary = LevelZeroQueryCapacity::new(level)?;
        let capacity = if index + 1 == join.trace_count {
            assert!(join.query_count > ordinary.queries());
            LevelZeroQueryCapacity::selected(level, join.query_count)?
        } else {
            ordinary
        };
        needed += capacity.output_bytes()?;
    }
    assert!(WhirExtents::record(&commit, &mut Vec::new())?.readback_bytes as u64 >= needed);
    Ok(())
}

// keep: (b) typed batches replace their estimates so the T26 codeword stays live
#[test]
fn declared_batches_replace_estimates_and_retain_t26_codeword() {
    let log_t = 26;
    let mut shape = committed_shape(log_t, 1, log_t, 1).unwrap();
    shape.estimate_integer_records(Some(log_t - 2));
    let undeclared = fits(&shape).unwrap();
    let configuration = Configuration::RV64I.with(Addon::M);
    let program = Program::CountingLoop;
    let (_, preprocessing, witness, _) = program_words_fixture_with_facts::<WhirBits>(
        program,
        8,
        program.words(),
        3,
        ProgramMode::Committed,
        configuration,
    );
    let router_layout = witness.layout();
    let layout = Layout::new_with_configuration(16, 25, 0, configuration).unwrap();
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL) << 24);
    let families = FamilyDescriptor::new(&layout, log_t as usize, &[], &[])
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
    let layout = families.layout();
    let bytecode = preprocessing.bytecode();
    shape.outer(1 << (log_t - 12)).unwrap();
    shape
        .expand(ExpandCapacity::for_trace(
            log_t,
            false,
            bytecode.rows().len(),
        ))
        .unwrap();
    shape.router_slots(router_layout, bytecode, 0, 0).unwrap();
    shape
        .router_cycles(router_layout, bytecode, &families, &[])
        .unwrap();
    shape.memory_read(layout).unwrap();
    shape.memory_image(22).unwrap();
    shape.memory_value(layout).unwrap();
    shape.memory_bytecode(layout.log_K_bytecode()).unwrap();
    shape
        .records(families.integer_placement().unwrap())
        .unwrap();
    shape.reduce_cycles(layout, None).unwrap();

    let plan = fits(&shape).unwrap();
    for (name, bytes_per_cycle) in [
        ("router.slots", 21),
        ("router.cycles native and links", 63),
        ("memory trace", 10),
        ("bytecode groups", 4),
        ("cross-batch Inc", 16),
        ("memory.read", 100),
        ("memory.value", 24),
        ("memory.bytecode", 21),
    ] {
        assert_eq!(region(&undeclared, name).bytes, bytes_per_cycle << log_t);
        assert_eq!(region(&plan, name).bytes, 0, "{name}");
    }
    assert_eq!(
        region(&undeclared, "family records").bytes - region(&plan, "family records").bytes,
        RECORD_BYTES << (log_t - 2)
    );
    assert!(plan.bytes() <= DEVICE_BYTES);
    assert_eq!(region(&plan, "WHIR commit codeword").last, OPEN);
    shape.tables.assert_disjoint(&plan);
    let regenerating = fits_regenerating(&shape).unwrap();
    shape.tables.assert_disjoint(&regenerating);
}

// keep: (b) a singleton requires bytecode and a refused declaration preserves its estimate
#[test]
fn singleton_records_require_bytecode() {
    let log_t = 6;
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    let placement = RecordPlacement::new(&layout, log_t, &counts, &[]).unwrap();
    let mut shape = Shape::new(log_t, 1, Vec::new());
    assert_eq!(placement.log_records(), Some(0));
    assert!(shape.records(&placement).is_err());
    let plan = fits(&shape).unwrap();
    assert_eq!(region(&plan, "memory.bytecode").bytes, 21 << log_t);
    shape.memory_bytecode(layout.log_K_bytecode()).unwrap();
    shape.records(&placement).unwrap();
    assert!(shape.holds_record_rows());
    assert!(shape.records(&placement).is_err());
}

// keep: (a) the WHIR regions take the checked commit's exact sizes across sheets and keep rows resident
#[test]
fn folded_commit_regions_stay_resident() {
    // One leaf is 32 lanes of 16 bytes, and the public set-1 query opens 217 leaves.
    for (log_t, sheets, rows, codeword, tree) in [
        (24, 1, 512_u64 << 20, 1_u64 << 30, (128_u64 << 20) - 32),
        (26, 1, 2 << 30, 4 << 30, (512 << 20) - 32),
        (24, 4, 2 << 30, 4 << 30, (512 << 20) - 32),
    ] {
        let shape = committed_shape(log_t, sheets, log_t + sheets.ilog2(), 1).unwrap();
        let plan = fits_regenerating(&shape).unwrap();
        let region = |name| region(&plan, name);
        let (resident, encoded) = (region("committed rows"), region("WHIR commit codeword"));
        let (level_zero, groups) = (
            region("level-0 Merkle tree"),
            region("WHIR opening lane groups"),
        );
        assert_eq!(
            [
                resident.bytes,
                encoded.bytes,
                level_zero.bytes,
                groups.bytes
            ],
            [rows, codeword, tree, 217 * 512],
            "log T {log_t}, {sheets} sheets"
        );
        assert_eq!(
            (resident.last, level_zero.last),
            (groups.first, groups.first)
        );
        assert!(encoded.last < groups.first);
        assert!(plan.bytes() <= DEVICE_BYTES);
    }
}

// keep: (a) an exact one-lane commit, which has no level-0 fold, is still planned
#[test]
fn one_lane_exact_commit_is_planned() {
    let commit = CheckedCommitShape::trace(
        BitsGeometry { log_rows: 1 },
        ParameterSet::default(),
        TraceOpening::Public,
    )
    .unwrap();
    assert_eq!(commit.plan().lanes(), 1);
    Shape::new(1, 1, vec![]).commit(&commit).unwrap();
}

// keep: (e) a set-4 codeword past the arena and a commit of other rows are refused
#[test]
fn whir_commit_beyond_the_arena_or_shape_is_refused() {
    assert!(matches!(
        committed(26, 1, 26, 4),
        Err(Refusal::Exceeds { peak, .. }) if peak > 32 << 30
    ));
    for (log_t, sheets, log_rows) in [(24, 1, 26), (24, 4, 24), (24, 3, 26)] {
        assert_eq!(
            committed(log_t, sheets, log_rows, 1).unwrap_err(),
            Refusal::CommitRows
        );
    }
}

/// The `spartan.outer` peak that `estimate` budgets in `admission.rs`:
/// 73 bytes per cycle, 4.56 GiB at log T 26.
const OUTER_BUDGET_PER_CYCLE: u64 = 73;

/// An upper bound on the bytes of the outer schedule's whole-proof tables.
const SCHEDULE_SLACK: u64 = 1 << 20;

// keep: (a) the folded outer tables stay within the design's 4.56 GiB at log T 26 for one-sheet RV64I and mask-63 shapes, and the whole committed plan fits
#[test]
fn outer_tables_fit_the_design_budget() {
    // RV64I declares no family records; the mask-63 block shape carries an
    // estimated record domain of a quarter of the cycles.
    for (name, records) in [("rv64i", None), ("scoped_eth_block", Some(2))] {
        for log_t in [24_u32, 25, 26] {
            let commit = CheckedCommitShape::trace(
                BitsGeometry {
                    log_rows: log_t as usize,
                },
                ParameterSet::trace(1).unwrap(),
                TraceOpening::Public,
            )
            .unwrap();
            let domains = records.map_or(Vec::new(), |shift| vec![log_t - shift]);
            let mut shape = Shape::new(log_t, 1, domains);
            shape.commit(&commit).unwrap();
            let estimated = fits(&shape).unwrap();
            shape.outer(1 << (log_t - 12)).unwrap();
            let outer = shape.outer_bytes().unwrap();
            let budget = OUTER_BUDGET_PER_CYCLE << log_t;
            assert!(outer <= budget, "{name} log T {log_t}: {outer} > {budget}");
            if log_t == 26 {
                assert!(outer as f64 <= 4.56 * f64::from(1 << 30), "{name}: {outer}");
            }
            let plan = fits(&shape).unwrap();
            assert_eq!(region(&plan, "spartan.outer").bytes, 0, "{name}");
            assert_eq!(region(&estimated, "spartan.outer").bytes, budget, "{name}");
            // The folded tables replace the reservation within OUTER. Only the
            // lowered schedule's op and data tables (a few KiB), which live for
            // the whole proof, may grow the arena.
            assert!(
                plan.bytes() <= estimated.bytes() + SCHEDULE_SLACK,
                "{name} log T {log_t}: {} > {}",
                plan.bytes(),
                estimated.bytes()
            );
            assert!(plan.bytes() < DEVICE_BYTES, "{name} log T {log_t}");
        }
    }
}

// keep: (b) a typed M layout drops only its own record estimate
#[test]
fn typed_m_records_preserve_other_family_estimates() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    let placement = RecordPlacement::new(&layout, 6, &counts, &[]).unwrap();
    let sheets = placement.geometry().committed_sheets() as u32;
    let mut shape = Shape::new(6, sheets, vec![0]);
    shape.estimate_integer_records(Some(0));
    shape.memory_bytecode(layout.log_K_bytecode()).unwrap();
    let before = fits(&shape).unwrap();
    assert_eq!(region(&before, "family records").bytes, 2 * RECORD_BYTES);
    shape.records(&placement).unwrap();
    let after = fits(&shape).unwrap();
    assert_eq!(region(&after, "family records").bytes, RECORD_BYTES);
}

// keep: (a) extra typed tables are placed and accounted for by shape admission
#[test]
fn typed_tables_are_in_the_admitted_layout() {
    let mut shape = Shape::new(20, 1, Vec::new());
    let empty = fits(&shape).unwrap();
    let id = shape
        .table::<u16>((empty.bytes() / 2) as usize, EXPAND..=OPEN)
        .unwrap();
    shape.adoption::<u32>(16, EXPAND..=OPEN).unwrap();
    let plan = fits(&shape).unwrap();
    let placed = &plan.tables[id.index];
    let end = placed.offset + placed.len as u64 * 2;
    assert!(end <= plan.bytes());
    assert!(plan.bytes() > empty.bytes());
    assert!(plan.regions().iter().all(|(region, offset)| {
        region.bytes == 0 || end <= *offset || offset + region.bytes <= placed.offset
    }));
}

proptest! {
    // keep: (e) arbitrary shape exponents and sheet counts cannot wrap or panic
    #[test]
    fn arbitrary_shape_is_typed(
        log_t in prop_oneof![0_u32..80, any::<u32>()],
        committed_sheets in prop_oneof![0_u32..40, any::<u32>()],
        family_domain_exponents in prop::collection::vec(prop_oneof![0_u32..80, any::<u32>()], 0..8),
    ) {
        let shape = Shape::new(log_t, committed_sheets, family_domain_exponents);
        let result = fits(&shape);
        if committed_sheets == 0 {
            prop_assert!(matches!(result, Err(Refusal::NoSheets)));
        } else if log_t >= 64 || shape.family_domain_exponents.iter().any(|&exponent| exponent >= 64) {
            prop_assert!(matches!(result, Err(Refusal::Overflow)));
        }
        match result {
            Ok(plan) => {
                prop_assert_ne!(committed_sheets, 0);
                prop_assert!(plan.bytes() <= DEVICE_BYTES);
                prop_assert!(plan.bytes() >= SCRATCH_BYTES);
                for (region, offset) in plan.regions() {
                    prop_assert!(offset + region.bytes <= plan.bytes());
                }
            }
            Err(Refusal::NoSheets) => prop_assert_eq!(committed_sheets, 0),
            Err(Refusal::Overflow) => {},
            Err(Refusal::Exceeds { peak, capacity }) => prop_assert!(peak > capacity),
            Err(
                Refusal::CommitRows
                | Refusal::AuxiliaryWhirDeclared
                | Refusal::AuxiliaryWhirShape
                | Refusal::AdviceWhirDeclared
                | Refusal::AdviceWhirShape
                | Refusal::ContinuationSnapshotsDeclared
                | Refusal::ContinuationSnapshotShape
                | Refusal::MeasuredPeak { .. },
            ) => {
                prop_assert!(false, "the shape declares no commit");
            }
        }
    }
}

// keep: (b) the resident schedule and static banks used to shift router addresses.
#[test]
fn resident_whir_preserves_router_placement_across_packing_ties() {
    let mut shape = Shape::new(26, 1, vec![]);
    let router = shape.table::<[u64; 4]>(16, 4..=4).unwrap();
    for (units, live) in [(4, 3..=10), (3, 1..=6), (5, 10..=10)] {
        let _ = shape.table::<[u64; 4]>(units * 8, live).unwrap();
    }
    let before = shape.tables.finish(vec![], 0, [0; 3]).unwrap();
    shape.declare_whir_schedule().unwrap();
    let rows = Region {
        name: STATIC_ROWS,
        bytes: ALIGN,
        first: 0,
        last: u32::MAX,
        estimated: false,
    };
    let open = Region {
        name: STATIC_OPEN,
        bytes: 3 * ALIGN,
        first: OPEN,
        last: OPEN,
        estimated: false,
    };
    let after = shape.tables.finish(vec![rows, open], 0, [128; 3]).unwrap();
    assert_eq!(
        before.tables[router.index].offset,
        after.tables[router.index].offset
    );
}

// keep: (b) a missing port descriptor must not synthesize a reduction reservation.
#[test]
fn strict_capacities_reject_undeclared_ports() {
    let layout = Layout::new(8, 12, 0).unwrap();
    let families = FamilyDescriptor::new(&layout, 12, &[], &[]).unwrap();
    let empty = StrictReleaseCapacities::from_families(&families, false).unwrap();
    assert!(empty.reduce_family.is_none());
    assert!(matches!(
        StrictReleaseCapacities::from_families(&families, true),
        Err(Rv64iPlanError::Geometry)
    ));
}

// keep: (a) a full tape can move a formerly fitting plan exactly onto the excluded limit.
#[test]
fn descriptor_tape_refuses_the_device_limit() {
    let layout = Layout::new(8, 12, 0).unwrap();
    let families = FamilyDescriptor::new(&layout, 16, &[], &[]).unwrap();
    let full = ExpandCapacity::for_descriptor(&families, 256);
    let plan = |capacity, resident| {
        let mut shape = Shape::new(16, 1, vec![]);
        let _ = shape.table::<u8>(resident, EXPAND..=u32::MAX).unwrap();
        // Keep expansion at the peak so later batches cannot mask tape growth.
        let _ = shape.table::<u8>(1 << 26, OUTER..=OUTER).unwrap();
        shape.expand(capacity).unwrap();
        fits(&shape)
    };
    let resident = (DEVICE_BYTES - plan(full, 0).unwrap().bytes()) as usize;
    assert!(plan(ExpandCapacity::for_trace(16, false, 256), resident).is_ok());
    assert!(matches!(
        plan(full, resident),
        Err(Refusal::Exceeds {
            peak: DEVICE_BYTES,
            capacity: DEVICE_BYTES,
        })
    ));
}

// keep: (b) the node fits by itself but its live front and Keccak together exceed the arena.
#[test]
fn node_gkr_rejects_combined_peak() {
    use crate::keccak_gkr::KeccakGkrBackend;
    use binary_jolt_keccak::Shape as KeccakShape;

    let bytes =
        KeccakGkrBackend::arena_bytes(KeccakShape::new(9, 12).unwrap(), None, Some(1)).unwrap();
    let mut shape = Shape::new(9, 1, vec![]);
    let slack = DEVICE_BYTES - fits(&shape).unwrap().bytes();
    let _ = shape
        .table::<u8>(slack as usize - bytes / 2, EXPAND..=OPEN)
        .unwrap();
    assert!(fits(&shape).is_ok());
    assert!(matches!(
        shape.finish_node(Some(bytes)),
        Err(Refusal::Exceeds { .. })
    ));
}
