//! CPU ground truth for the single-cycle Xgf128 device path.
#![expect(
    clippy::unwrap_used,
    reason = "a fixture or honest proof failure fails the test"
)]

#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
#[expect(
    dead_code,
    reason = "shared RV64I assembler covers unrelated instructions"
)]
mod asm;
#[path = "xgf128/guest.rs"]
mod guest;

use binary_jolt_arith::family::capacity::{ladder_k, RecordTable, RecordType};
use binary_jolt_arith::family::dyadic_tiles::DyadicTiledTable;
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_arith::{
    Bytecode, BytecodeError, FamilyKind, Layout, LoweringError, LoweringInstruction, Mode,
};
use binary_jolt_isa::{decode_instruction, DecodeMode};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    error::{BinaryJoltProverError, FactField},
    family::{scan, FamilyCallCounts, FamilyWitness},
    plane::WitnessTraceRef,
    prover::{family_commitment, prove, wire_log},
    stages::link::binary::BinaryRecordTable,
};
use binary_jolt_trace::{trace_adapt, AdapterError};
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    hash_suite::HashSuite,
    program::ProgramMode,
    proof::{inspect, inspect_checked},
    stages::link::binary::{shapes, BinaryRecordShape},
    statement::CheckedInputs,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
};
use guest::{calls, elf, gf_word, program, Guest, CONFIG, RUN};

// Reconstruct the legacy device oracle from the execution trace.
fn device_words(guest: &Guest, i: usize) -> [u64; 7] {
    let pair = guest.trace.gf_pairs[i];
    let fact = &guest.trace.facts[pair.cycle as usize];
    let class = guest.trace.precompile_records.as_ref().unwrap().gf[i]
        .class()
        .unwrap();
    let left = [fact.rs1_value, pair.rs1_hi];
    let right = [fact.rs2_value, pair.rs2_hi];
    let old = [fact.rd_pre_value, pair.rd_hi_pre];
    let (a, b, e, addend) = match class {
        0 => (left, right, old[1], [0; 2]),
        1 => (left, right, old[1], old),
        _ => (old, left, right[1], right),
    };
    [
        a[0],
        a[1],
        b[0],
        b[1],
        fact.rd_post_value ^ addend[0],
        pair.rd_hi_post ^ addend[1],
        e,
    ]
}

// keep: (c) pair aliasing must read all six old limbs before either destination changes
#[test]
fn all_modes_and_aliases_match_bit_serial_execution() {
    let calls = calls(16);
    let guest = Guest::run(&calls, ProgramMode::Public, HashSuite::Sha3_256);
    let gf = &guest.trace.precompile_records.as_ref().unwrap().gf;
    assert_eq!(&device_words(&guest, 0)[4..6], &[0x87, 0]);
    assert_eq!(gf[15].high_increment(), 0);
    let witness = guest.witness();
    for run in guest.trace.gf_pairs.chunks(RUN) {
        let pair = run.last().unwrap();
        let next = witness.cycle_words(pair.cycle as usize + 1).unwrap();
        assert_eq!(next.rs1_value, pair.rd_hi_post);
    }
}

const TILE: usize = 256; // binary-jolt-cuda/src/family/records.rs

const COUNTS: [usize; 16] = [
    0,
    1,
    2,
    3,
    4,
    8,
    15,
    16,
    31,
    32,
    33,
    64,
    128,
    TILE - 1,
    TILE,
    TILE + 1,
];

fn size_byte(guest: &Guest, floor: u8) -> u8 {
    let mut counts = [0; RecordType::BINARY_CLASSES];
    for record in &guest.trace.precompile_records.as_ref().unwrap().gf {
        counts[record.class().unwrap()] += 1;
    }
    let count: u32 = counts.into_iter().map(|n| ladder_k(2, n).unwrap()).sum();
    if count == 0 {
        0
    } else {
        (1 + count.next_power_of_two().ilog2() as u8).max(floor)
    }
}

fn check_placement(count: usize, floor: u8) {
    let calls = calls(count);
    let guest = Guest::run(&calls, ProgramMode::Public, HashSuite::Sha3_256);
    let witness = guest.witness();
    let (sizes, canonical) = family_commitment(&guest.pp, &guest.statement, &witness).unwrap();
    assert_eq!(sizes, [size_byte(&guest, 0)]);
    let size = size_byte(&guest, floor);
    let (checked, placed) = if size == sizes[0] {
        let declarations = FamilyCallCounts::of_witness(&witness)
            .declare(
                &Default::default(),
                &Default::default(),
                &[0; RecordType::STRADDLE_CLASSES],
                &Default::default(),
            )
            .unwrap();
        let checked = CheckedInputs::of_record_header(
            &guest.pp,
            &guest.statement,
            witness.trace_exponent().unwrap(),
            guest.trace.log_K_ram,
            declarations,
            guest.trace.final_pc(),
            false,
        )
        .unwrap();
        (checked, canonical)
    } else {
        // The prover chooses the minimum GF domain. Exercise larger checked domains directly.
        let checked = guest.checked(size);
        let calls = match witness.trace() {
            WitnessTraceRef::Narrow(trace) => scan(&trace.reader()),
            WitnessTraceRef::Wide(trace) => scan(&trace.reader()),
        }
        .unwrap();
        let family = FamilyWitness::new(&calls, checked.families())
            .unwrap()
            .unwrap();
        let rows = family
            .committed_rows(witness.bits(), checked.families())
            .unwrap();
        (checked, Some((family, rows)))
    };
    let shapes = shapes(checked.families()).unwrap();
    if count == 0 {
        assert!(placed.is_none());
        assert_eq!(shapes.len(), 0);
        return;
    }
    let (family, rows) = placed.unwrap();
    assert_eq!(shapes.len(), 1);
    let shape = &shapes[0];
    let records = &guest.trace.precompile_records.as_ref().unwrap().gf;
    if count == TILE + 1 {
        for cycle in [31, 32, 33, TILE - 1, TILE, TILE + 1] {
            assert!(records.iter().any(|r| r.cycle == cycle as u64));
        }
    }
    let table = BinaryRecordTable::gf(records, shape).unwrap();
    assert_eq!(family.binary_tables(), std::slice::from_ref(&table));
    assert_eq!(shape.records(), usize::from(size - 1));
    assert!(shape.is_gf());
    assert!(!shape.pointer().is_affine());
    let rects = &checked.families().binary()[0].rects;
    let capacity = checked
        .families()
        .records()
        .unwrap()
        .family_capacity(FamilyKind::GfMultiply);
    let physical = RecordTable::new(u32::try_from(capacity).unwrap()).unwrap();
    assert_eq!(
        shape.physical_capacity(rects).unwrap(),
        u64::from(physical.ranks())
    );
    assert!(physical.ranks() as usize >= count);
    let spans = physical.ranks().count_ones() as usize;
    assert_eq!(rects.len(), table.groups.len() * spans);
    let cells = rects
        .chunks_exact(spans)
        .zip(&table.groups)
        .map(|(group_rects, group)| {
            physical
                .rects(
                    group.width() as u32,
                    group_rects,
                    checked.families().placement().log_rows(),
                )
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert!(shape.flag_columns().is_empty());
    let mut class_counts = [0_u32; RecordType::BINARY_CLASSES];
    for record in records {
        class_counts[record.class().unwrap()] += 1;
    }
    let order = [0, 1, 2].map(RecordType::GfMultiply);
    let tiles = DyadicTiledTable::from_counts(&order, &class_counts).unwrap();
    let mut ranks = [0, 1, 2].map(|class| {
        tiles
            .tiles()
            .iter()
            .filter(move |tile| tile.class_id == RecordType::GfMultiply(class))
            .flat_map(|tile| tile.global_start..tile.global_start + (1_u64 << tile.log_size))
    });
    let mut placed_records = vec![(0_usize, 0_u64); 1_usize << shape.records()];
    for record in records {
        let rank = ranks[record.class().unwrap()].next().unwrap() as usize;
        placed_records[rank] = (record.cycle as usize, record.high_increment());
    }
    for (i, &(cycle, high_increment)) in placed_records.iter().enumerate() {
        let mut aux = vec![false; shape.pointer().aux_columns()];
        for column in shape.pointer().encoded_columns(cycle).unwrap() {
            aux[column] = true;
        }
        let expected = (0..64)
            .map(move |bit| (high_increment >> bit) & 1 != 0)
            .chain(aux);
        let committed = cells.iter().zip(&table.groups).flat_map(|(map, group)| {
            let rows = &rows;
            (0..group.width()).map(move |offset| {
                // The public suffix has logical padding but no committed rectangle.
                if i >= physical.ranks() as usize {
                    return group.bit(i, offset).unwrap();
                }
                let (column, row) = map.cell(i as u64, offset as u64).unwrap();
                (rows[row as usize][column / 64] >> (column % 64)) & 1 != 0
            })
        });
        assert!(
            expected.eq(committed),
            "record {i} of {count} calls, size {size}"
        );
    }
}

// keep: (c) the retained layout binds live ordinals and digit-zero padding across warp and tile boundaries
#[test]
fn committed_cells_match_calls_and_padded_domains() {
    for count in COUNTS {
        check_placement(count, 0);
    }
    for count in [0, 1, 2, 4] {
        check_placement(count, 4);
    }
    check_placement(1, 3);
}

// keep: (e) pair bases must fit two architectural registers and may not name x0
#[test]
fn invalid_bases_fail_in_each_operand_position() {
    let layout = Layout::new_with_configuration(8, 8, 0, CONFIG).unwrap();
    for flavour in 0..=2 {
        for invalid in [0, 3, 31, 32] {
            for (rd, rs1, rs2) in [(invalid, 2, 4), (30, invalid, 4), (30, 2, invalid)] {
                let source = LoweringInstruction::Family {
                    pc: 0x100,
                    mode: Mode::Gf(flavour),
                    rd,
                    rs1,
                    rs2,
                };
                let expected = BytecodeError::Lowering(LoweringError::RegisterPair {
                    pc: 0x100,
                    register: invalid,
                });
                assert_eq!(
                    Bytecode::preprocess_descriptors(&[source], &layout).unwrap_err(),
                    expected
                );
                if invalid < 32 {
                    let word = gf_word(flavour, rd, rs1, rs2);
                    let decoded =
                        decode_instruction(word, 0x100, false, &CONFIG.source_profile()).unwrap();
                    assert_eq!(
                        Bytecode::preprocess(&[decoded], &layout).unwrap_err(),
                        expected
                    );
                }
            }
        }
    }
}

// keep: (e) equal low limbs must not hide a static selector absent from the raw instruction
#[test]
fn raw_and_static_operands_must_agree() {
    let mut calls = calls(1);
    assert_eq!(calls[0].rs1, 2);
    let raw = elf(&calls);
    let original = program(&raw);
    let adapt = |bytecode: &Bytecode| {
        trace_adapt(
            &raw,
            &[],
            &original.memory_config,
            DecodeMode::Strict,
            bytecode,
            &original.image,
            original.entry_pc,
        )
    };
    let matched = adapt(&original.bytecode).unwrap().trace;
    let gf_cycle = matched.gf_pairs[0].cycle as usize;
    assert_eq!(matched.facts[gf_cycle].rs1_value, 0);
    calls[0].rs1 = 8;
    let other = program(&elf(&calls));
    assert!(matches!(
        adapt(&other.bytecode),
        Err(AdapterError::MissingRegister { cycle, register: 8 }) if cycle == gf_cycle
    ));
}

// keep: (e) replay checks the recorded low limb against the selected register
#[test]
fn replay_rejects_wrong_rs1_value() {
    let mut calls = calls(1);
    let raw = Guest::run(&calls, ProgramMode::Public, HashSuite::Sha3_256);
    calls[0].rs1 = 4;
    let other = Guest::run(&calls, ProgramMode::Public, HashSuite::Sha3_256);
    let replay = other.replay(&raw.trace.facts);
    assert!(matches!(replay, Err(BinaryJoltProverError::FactMismatch {
        cycle, field: FactField::Rs1Value, expected: 2, found: 0,
    }) if cycle == raw.trace.gf_pairs[0].cycle as usize));
}

fn check_wire(guest: &Guest, size: u8) -> Vec<u8> {
    let pp = &guest.pp;
    let statement = &guest.statement;
    let backend = BinaryJoltBackend::optimized();
    let (bytes, mut logs) =
        wire_log::capture(|| prove(pp, statement, &guest.witness(), &backend).unwrap());
    let log = logs.pop().unwrap();
    let header = inspect(&bytes, pp, statement).unwrap();
    assert_eq!(header.exponents(), [size]);
    assert_eq!(header.log_T().get(), guest.trace.log_T());
    let rebuilt = guest.replay(&guest.trace.facts).unwrap();
    let replay = prove(pp, statement, &rebuilt, &backend).unwrap();
    assert_eq!(replay, bytes);
    let check = |proof: &[u8]| {
        verify(VerifyRequest::bytes(
            pp,
            statement,
            proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    check(&bytes).unwrap();
    let checked = inspect_checked(&bytes, pp, statement).unwrap();
    let binary_shapes = shapes(checked.families()).unwrap();
    assert_eq!(binary_shapes.len(), usize::from(size != 0));
    let shape = binary_shapes.first();
    let binary_outputs = shape.map_or(0, BinaryRecordShape::record_outputs);
    let offsets = |label, kind| {
        log.iter()
            .filter(|i| i.label == label && i.kind == kind)
            .map(|i| i.range.start)
            .collect::<Vec<_>>()
    };
    let outer = offsets("spartan.outer", "output");
    let router = offsets("router.cycles", "output");
    let value = offsets("memory.value", "output");
    let bytecode = offsets("memory.bytecode", "output");
    let native = 1 + usize::from(pp.key().is_some()) * SHEET_COLUMNS;
    assert_eq!(outer.len(), 3 + 4 * usize::from(size != 0));
    assert_eq!(bytecode.len(), native + binary_outputs);
    assert_eq!(offsets("router.cycles", "input"), [] as [usize; 0]);
    assert_eq!(value.len(), 4 + 2 * usize::from(size != 0));
    if size != 0 {
        let rejects_at = |at: usize, expected: &str| {
            let mut changed = bytes.clone();
            changed[at] ^= 1;
            let error = check(&changed).unwrap_err();
            assert!(
                matches!(&error, BinaryJoltVerifierError::Batch { batch, source }
                    if *batch == expected && matches!(source.as_ref(),
                        BinaryJoltVerifierError::TerminalMismatch { batch } if *batch == expected)),
                "expected a terminal mismatch in {expected}, got {error:?}"
            );
        };
        // The four GF product outputs (A, B, virtual P, high) close spartan.outer.
        for &at in &outer[outer.len() - 4..] {
            rejects_at(at, "spartan.outer");
        }
        // The three reflected high limbs close router.cycles.
        for &at in &router[router.len() - 3..] {
            rejects_at(at, "router.cycles");
        }
        let shape = shape.unwrap();
        let direct_reads = shape.pointer().chunks().len();
        let mirror_reads = shape.pointer().certified().count();
        let padding_slot = direct_reads + mirror_reads;
        // Direct, mirror, write pointer reads and the high increment close memory.bytecode.
        for slot in [0, direct_reads, padding_slot + 1, binary_outputs - 1] {
            rejects_at(bytecode[native + slot], "memory.bytecode");
        }
        let records = checked.records().unwrap();
        let tiles = records.class_tiles(FamilyKind::GfMultiply).unwrap();
        if tiles.live() < 1_u64 << shape.records() {
            rejects_at(bytecode[native + padding_slot], "memory.bytecode");
        }
        // Both reflected register write outputs (rd_reflected, inc_hi) close memory.value.
        for &at in &value[3..5] {
            rejects_at(at, "memory.value");
        }
    }
    bytes
}

// keep: (d) empty, zero-round and padded mixed-mode GF proofs round-trip under each registered suite and program mode
#[test]
fn registered_whir_wire_binds_both_limbs() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        for count in COUNTS {
            let [sha3, keccak] = HashSuite::ALL.map(|suite| {
                let guest = Guest::run(&calls(count), mode, suite);
                check_wire(&guest, size_byte(&guest, 0))
            });
            assert_ne!(sha3, keccak);
        }
    }
}
