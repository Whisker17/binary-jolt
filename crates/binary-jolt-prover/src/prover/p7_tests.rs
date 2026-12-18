//! The honest staging path must commit the same public M geometry the verifier derives.

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures and committed-cell assertions panic on failure"
)]

#[expect(
    dead_code,
    reason = "the assembler fixture also serves other integration suites"
)]
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/binary_multiply.rs"
    ));
}

#[path = "../../tests/support/forged.rs"]
mod forged;
mod in_word;

use forged::{assert_semantic_batch_rejection, ForgedBackend};

use super::admission::WitnessAdmission;
use super::admit;
use super::execution::bridged::prove_integer_checked;
use super::{prove_admitted_in, CpuBackend, ProverPreprocessing, SourcePreparation};
use crate::backend::BinaryJoltBackend;
use crate::bitz::bridge::native::NativeColumns;
use crate::bitz::placement::write_retained;
use crate::continuation::capacity::{CapacityPolicy, CapacityProfile, CapacityRule};
use crate::error::{BinaryJoltProverError, CapacityError};
use crate::integer::IntegerRecords;
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, WitnessTraceRef};
use crate::witness_fixtures::asm;
use binary_jolt_arith::family::capacity::{
    vectors::{D, D_REBOUND},
    RecordTable, RecordType,
};
use binary_jolt_arith::family::segments::{Placement, Rect};
use binary_jolt_arith::integer::placement::{RecordPlacement, RecordPlacementImage};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout, FIXED_COLUMNS};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::admission::{descriptor::rows, Admission};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::reads::{Read, ReadPlan, INC_COLUMNS};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::whir::WhirBits;
use binary_jolt_verifier::{
    advice::AdvicePolicy,
    proof::admit_integer,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use fixture::Prepared;
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn all_opcode_words() -> Vec<u32> {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, -21),
        asm::addi(4, 0, 3),
    ];
    // RISC-V M encodings, followed by two more MULs so MUL splits into two tiles.
    for (opcode, funct3) in [
        (0x33, 0),
        (0x33, 1),
        (0x33, 2),
        (0x33, 3),
        (0x33, 4),
        (0x33, 5),
        (0x33, 6),
        (0x33, 7),
        (0x3b, 0),
        (0x3b, 4),
        (0x3b, 5),
        (0x3b, 6),
        (0x3b, 7),
        (0x33, 0),
        (0x33, 0),
    ] {
        words.push(fixture::binary_word(opcode, 1, funct3, 10, 2, 4));
    }
    words.push(asm::jolt_success());
    words
}

fn root_bit(rows: &[BitsRow], cell: (usize, u64)) -> bool {
    let (column, row) = cell;
    rows[row as usize][column / 64] >> (column % 64) & 1 == 1
}

fn fixture_mode(mode: ProgramMode) -> u8 {
    match mode {
        ProgramMode::Public => 1,
        ProgramMode::Committed => 2,
    }
}

fn advice_population(encodings: &[u32], mode: ProgramMode) -> Prepared<WhirBits> {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, -21),
        asm::addi(4, 0, 3),
        asm::slli(5, 4, 40),
        asm::slli(6, 4, 41),
    ];
    // MUL's advice is the high product word, 3 * 2^40 - 1 for x2 * x5 and
    // 3 * 2^41 - 1 for x2 * x6, so consecutive MULs differ above bit 32.
    let mut muls = 0;
    words.extend(encodings.iter().map(|&encoding| {
        let rs2 = if encoding == MUL {
            muls += 1;
            6 - muls % 2
        } else {
            4
        };
        fixture::binary_word(encoding, 1, 0, 10, 2, rs2)
    }));
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(configuration, fixture_mode(mode)).unwrap();
    let mut prepared = fixture::prepare_elf_with_scheme::<WhirBits>(
        &elf,
        configuration,
        mode,
        &[],
        (),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    );
    // Mixed-width cases exercise the 2+1 upper spans and the in-word boundary.
    if muls > 0 && (muls as usize) < encodings.len() {
        prepared.witness = prepared
            .witness
            .with_capacity_policy(CapacityPolicy::Rule(CapacityRule::Exact));
    }
    prepared
}

// keep: (c) the native increment read covers the protocol's 64 increment columns.
#[test]
fn rd_out_is_rd_pre_plus_the_increment() {
    let prepared = advice_population(&[MUL], ProgramMode::Public);
    let witness = &prepared.witness;
    let sources = [SourceId::RdOut, SourceId::RdPreValue];
    let plan = ReadPlan::new(sources, witness.layout()).unwrap();
    assert_eq!(plan.reads(), &[Read::Inc]);
    assert_eq!(INC_COLUMNS, 0..64);

    let log_T = usize::from(prepared.witness.trace_exponent().unwrap().get());
    let columns = NativeColumns::new(witness, log_T, &sources, plan.reads()).unwrap();
    let out = &columns.sources[0].values;
    let pre = &columns.sources[1].values;
    let inc = &columns.reads.columns[0].values;
    assert!(inc.iter().any(|&inc| inc != 0));
    assert!(out
        .iter()
        .zip(pre.iter())
        .zip(inc.iter())
        .all(|((&out, &pre), &inc)| out == pre ^ inc));
}

const MULW: u32 = 0x3b;
const MUL: u32 = 0x33;

// keep: (b) word-only, mixed and rank-interleaved wide records verify against their original commitment.
#[test]
fn wide_opcode_tiles_prove_beside_shared_word_advice() {
    for ((encodings, word, upper), mode) in [
        (&[MULW, MULW, MULW][..], 5, None),
        (&[MULW, MULW, MUL], 5, Some(&[5][..])),
        // Tiles MUL [0, 2), MULW [2, 4), MUL [4]: the wide records are not contiguous.
        (&[MUL, MUL, MUL, MULW, MULW], 5, Some(&[1 + 5, 5][..])),
        // Three wide slots round to the four records: each 64-cell word holds both halves.
        (&[MUL, MUL, MULW, MUL], 6, None),
    ]
    .into_iter()
    .flat_map(|case| [ProgramMode::Public, ProgramMode::Committed].map(|mode| (case, mode)))
    {
        let prepared = advice_population(encodings, mode);
        let preprocessor = prepared.preprocessing.verifier();
        let proof = super::prove(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        let admitted = admit_integer(
            &proof,
            preprocessor,
            &prepared.statement,
            AdvicePolicy::Forbid,
            None,
        )
        .unwrap();
        let checked = admitted.checked();
        let placement = checked.families().integer_placement().unwrap();
        let (advice, _) = placement.record_rects().unwrap();
        let exponent = |rect: Rect| rect.log_columns + rect.log_rows;
        assert_eq!(placement.live(), encodings.len() as u64);
        let cells: u64 = advice
            .spans()
            .iter()
            .map(|span| 1 << exponent(span.rect))
            .sum();
        assert_eq!(cells, placement.advice().unwrap().ranks() << word);
        let exponents = placement.upper_rects().map(|rects| {
            rects
                .spans()
                .iter()
                .map(|span| exponent(span.rect))
                .collect::<Vec<_>>()
        });
        assert_eq!(exponents.as_deref(), upper);
        verify(VerifyRequest::bytes(
            preprocessor,
            &prepared.statement,
            &proof,
            ByteAdmission::Integer,
            Single::default(),
        ))
        .unwrap();
    }
}

/// Proves `prepared` from its honest committed rows changed by `edit`, with
/// the honest reads' claims, and expects the record check to fail.
fn rejects_committed_edit(
    prepared: &Prepared<WhirBits>,
    case: &str,
    expected_batch: &str,
    edit: impl Fn(&RecordPlacement, &mut Vec<BitsRow>),
) {
    let (checked, admission) = WitnessAdmission::new(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )
    .unwrap();
    let (family, honest) = admission.family().unwrap();
    let mut malformed = honest.unwrap().to_vec();
    edit(
        checked.families().integer_placement().unwrap(),
        &mut malformed,
    );
    assert_ne!(malformed.as_slice(), honest.unwrap().as_ref(), "{case}");
    let malformed = Arc::from(malformed);
    let params = prepared.preprocessing.registered_parameters().unwrap();
    let forged = if expected_batch == "memory.bytecode" {
        ForgedBackend::memory_bytecode()
    } else {
        ForgedBackend::reduce_cycles()
    };
    let _ = prove_integer_checked::<_, BinaryJoltTranscript, _>(
        &prepared.preprocessing,
        checked,
        &prepared.witness,
        admission.trace(&prepared.witness).unwrap(),
        Some((family, Some(&malformed))),
        &BinaryJoltBackend::optimized(),
        &forged,
        &params,
        |_| {},
    )
    .err()
    .unwrap();
    let native = forged.take_proof();
    let error = verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        &native,
        ByteAdmission::Integer,
        Single::default(),
    ))
    .unwrap_err();
    assert_semantic_batch_rejection(&error, expected_batch, case);
}

fn set(rows: &mut [BitsRow], cell: (usize, u64), value: bool) {
    let (column, row) = cell;
    let word = &mut rows[row as usize][column / 64];
    let shift = column % 64;
    *word = (*word & !(1 << shift)) | (u64::from(value) << shift);
}

// keep: (e) Wrong strides, exchanged upper words and dead indicators must fail.
#[test]
fn advice_reads_reject_other_strides_and_exchanged_upper_words() {
    let cycles = "reduce.cycles";
    let bytecode = "memory.bytecode";
    let word_only = advice_population(&[MULW, MULW, MULW], ProgramMode::Public);
    // Only the part of a 64-cell pitch inside the admitted cells is read.
    rejects_committed_edit(&word_only, "64-cell pitch", cycles, |placement, rows| {
        let (advice, _) = placement.record_rects().unwrap();
        let cells: Vec<_> = (0..3)
            .flat_map(|rank| (0..32).map(move |bit| (rank, bit)))
            .map(|(rank, bit)| advice.cell(rank, bit).unwrap())
            .collect();
        let honest = rows.clone();
        for (index, &cell) in cells.iter().enumerate() {
            let (rank, bit) = (index / 64, index % 64);
            let value = bit < 32 && root_bit(&honest, cells[rank * 32 + bit]);
            set(rows, cell, value);
        }
    });
    // An out-of-width write at bit 32 of rank zero modifies rank one's low bit.
    rejects_committed_edit(&word_only, "bit 32", cycles, |placement, rows| {
        let (advice, _) = placement.record_rects().unwrap();
        let cell = advice.cell(1, 0).unwrap();
        assert!(!root_bit(rows, cell));
        set(rows, cell, true);
    });
    // The three live ranks pad to four; rank 3's indicators must stay zero.
    rejects_committed_edit(
        &word_only,
        "dead rank 3 indicator",
        bytecode,
        |placement, rows| {
            let (_, pointer) = placement.record_rects().unwrap();
            assert_eq!(placement.advice().unwrap().ranks(), 4);
            let cell = placement.pointer().unwrap().packed_cell(&pointer, 3, 0, 1);
            set(rows, cell.unwrap().unwrap(), true);
        },
    );
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let interleaved = advice_population(&[MUL, MUL, MUL, MULW, MULW], mode);
        rejects_committed_edit(
            &interleaved,
            "swapped upper words across spans",
            cycles,
            |placement, rows| {
                let (first, second) = placement.upper_span(1).unwrap();
                let (last, local) = placement.upper_span(4).unwrap();
                assert_eq!((first.first, first.log_records, second), (0, 1, 1));
                assert_eq!((last.first, last.log_records, local), (2, 0, 0));
                let high = |rank| {
                    (0..32).fold(0u32, |word, bit| {
                        let cell = placement.upper_cell(rank, bit).unwrap();
                        word | (u32::from(root_bit(rows, cell)) << bit)
                    })
                };
                // The three high products are x5 - 1, x6 - 1 and x5 - 1.
                assert_eq!([0, 1, 4].map(high), [767, 1535, 767]);
                for bit in 0..32 {
                    let left = placement.upper_cell(1, bit).unwrap();
                    let right = placement.upper_cell(4, bit).unwrap();
                    let (a, b) = (root_bit(rows, left), root_bit(rows, right));
                    set(rows, left, b);
                    set(rows, right, a);
                }
            },
        );
    }
}

// keep: (b) changing the last MUL count must preserve D's reservation in both program modes.
#[test]
fn rebound_census_and_commitment_follow_admission() {
    let pinned = D.rows.map(|(op, b, _)| (RecordType::M(op), b));
    let policy = CapacityPolicy::Profile(CapacityProfile::from_capacities(pinned).unwrap());
    let backend = BinaryJoltBackend::optimized();
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        for example in [D, D_REBOUND, D] {
            let mut opcodes = vec![MUL; example.rows[0].2 as usize];
            opcodes.extend([MULW; 4]);
            let prepared = advice_population(&opcodes, mode);
            let pp = &prepared.preprocessing;
            let statement = &prepared.statement;
            let witness = prepared.witness.with_capacity_policy(policy.clone());
            let (checked, admission) = WitnessAdmission::new(pp, statement, &witness).unwrap();
            let entries = admission.declared_records().unwrap();
            assert_eq!(entries.iter().len(), example.rows.len());
            let mut capacities = [0; MOpcode::ALL.len()];
            let mut counts = capacities;
            for (op, capacity, count) in example.rows {
                let entry = entries.get(RecordType::M(op)).unwrap();
                assert_eq!((entry.capacity(), entry.count()), (capacity, Some(count)));
                capacities[op as usize] = entry.capacity().into();
                counts[op as usize] = count.into();
            }
            assert_eq!(checked.records().unwrap(), entries);
            let replay = admission.checked(pp, statement, &witness).unwrap();
            assert_eq!(replay.records().unwrap(), entries);
            let placement = replay.families().integer_placement().unwrap();
            assert_eq!(placement.counts(), &counts);
            assert_eq!(placement.capacities(), &capacities);
            assert!(placement
                .tiles()
                .iter()
                .map(|t| (t.class_id, t.local_start, t.global_start, t.log_size))
                .eq(example.tiles));
            let rows = admission.family().unwrap().1.unwrap();
            let (words, _) = placement.record_rects().unwrap();
            assert_eq!(
                root_bit(rows, words.cell(21, 0).unwrap()),
                example.rows[0].2 == 18
            );
            let proof = prove_admitted_in(
                pp,
                statement,
                &witness,
                Some(&admission),
                &backend,
                &CpuBackend,
                &pp.registered_parameters().unwrap(),
                SourcePreparation::Cpu,
                |_| {},
            )
            .unwrap();
            let admitted =
                admit_integer(&proof, pp.verifier(), statement, AdvicePolicy::Forbid, None)
                    .unwrap();
            let actual = admitted.checked().families().integer_placement().unwrap();
            assert_eq!(actual.counts(), &counts);
            assert_eq!(actual.capacities(), &capacities);
            verify(VerifyRequest::bytes(
                pp.verifier(),
                statement,
                &proof,
                ByteAdmission::Integer,
                Single::default(),
            ))
            .unwrap();
        }
    }
}

// keep: (c) D and D_REBOUND move the last high words across the narrow gap only in Segment mode.
#[test]
fn upper_words_follow_rebound_counts_in_both_storage_modes() {
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let mut capacities = [0; MOpcode::ALL.len()];
    for (opcode, capacity, _) in D.rows {
        capacities[opcode as usize] = u64::from(capacity);
    }
    let table = RecordTable::new(22).unwrap();
    for in_word in [false, true] {
        let mut sizes: Vec<_> = table.exponents(if in_word { 64 } else { 32 }).collect();
        if !in_word {
            sizes.extend(RecordTable::new(18).unwrap().exponents(32));
        }
        sizes.extend(table.exponents(30));
        let geometry = Placement::new(&layout, 8, &sizes).unwrap();
        let image = RecordPlacementImage {
            log_committed_sheets: geometry.log_committed_sheets(),
            rects: geometry.rects(),
            pointer_chunks: Some(2),
            in_word,
            padded: false,
        };
        let mut placement = RecordPlacement::from_image(8, &capacities, &image).unwrap();
        let mut rows = vec![[u64::MAX; 4]; 1 << geometry.log_rows()];
        for example in [D, D_REBOUND, D] {
            let count = u64::from(example.rows[0].2);
            let calls = (0..count)
                .map(|i| (i, MOpcode::MUL, (i + 1) << 32))
                .chain((0..4).map(|i| (count + i, MOpcode::MULW, 7)))
                .collect::<Vec<_>>();
            let records = IntegerRecords::new(&calls).unwrap();
            placement = placement
                .with_live_counts(&records.counts().map(|n| n as u64))
                .unwrap();
            write_retained(&mut rows, &placement, &records).unwrap();
            let (words, _) = placement.record_rects().unwrap();
            let upper = placement.upper_rects();
            let starts = if in_word {
                example.in_word_upper_starts
            } else {
                example.segment_upper_starts
            };
            for slot in 0..if in_word { 22 } else { 18 } {
                let actual = (0..32).fold(0u64, |value, bit| {
                    let cell = if in_word {
                        words.cell(slot, 2 * bit + 1).unwrap()
                    } else {
                        upper.as_ref().unwrap().cell(slot, bit).unwrap()
                    };
                    value | (u64::from(root_bit(&rows, cell)) << bit)
                });
                let expected = if slot < 16 {
                    slot + 1
                } else if (starts[1]..starts[1] + count - 16).contains(&slot) {
                    slot - starts[1] + 17
                } else {
                    0
                };
                assert_eq!(
                    actual, expected,
                    "in_word={in_word} count={count} slot={slot}"
                );
            }
        }
    }
}

#[test]
fn p7_precommit_matches_public_statement_and_retained_records() {
    let m = Configuration::RV64I.with(Addon::M);
    let elf = build_elf64(&all_opcode_words(), &[], StrtabOrder::GnuLd);
    for (configuration, mode) in [m, m.with(Addon::Zbc)]
        .into_iter()
        .flat_map(|c| [ProgramMode::Public, ProgramMode::Committed].map(|mode| (c, mode)))
    {
        let row = rows::fixture(configuration, fixture_mode(mode)).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let prepared = fixture::prepare_elf_with_scheme::<WhirBits>(
            &elf,
            configuration,
            mode,
            &[],
            (),
            &admission,
        );
        let retained = Arc::clone(prepared.witness.integer_records().unwrap());
        let counts = retained.counts().map(|n| n as u64);
        let (checked, log_ram, trace, family) = admit(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
        )
        .unwrap();
        let mut capacities = counts;
        capacities[MOpcode::MUL as usize] = 4; // The default ladder reserves four slots for three MULs.
        let public = CheckedInputs::of_header(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            prepared.witness.trace_exponent().unwrap(),
            log_ram,
            &checked.families().exponents(),
            prepared.witness.final_pc(),
        )
        .unwrap()
        .families()
        .clone()
        .with_integer_capacities(&capacities, &counts)
        .unwrap();
        let placement = checked.families().integer_placement().unwrap();
        assert_eq!(Some(placement), public.integer_placement());
        assert_eq!(placement.counts(), &counts);
        assert!(counts.iter().all(|&count| count > 0));
        let pointer = placement.pointer().unwrap();
        let rows = family
            .unwrap()
            .committed_trace(trace, checked.families())
            .unwrap();
        let (advice, packed) = placement.record_rects().unwrap();
        let layout = placement.advice().unwrap();
        let shared = layout.shared_log_stride();
        let word_log = layout.word_log_stride();
        for tile in placement.tiles() {
            for j in 0..1u64 << tile.log_size {
                let local = (tile.local_start + j) as usize;
                let record = tile.global_start + j;
                let word = retained.advice(tile.class_id)[local];
                for bit in 0..64 {
                    let cell = if bit >> shared == 0 || word_log > shared {
                        Some(
                            advice
                                .cell(record, u64::from(layout.word_cell(bit)))
                                .unwrap(),
                        )
                    } else {
                        placement.upper_cell(record, bit - (1 << shared))
                    };
                    assert_eq!(
                        cell.is_some_and(|cell| root_bit(&rows, cell)),
                        word >> bit & 1 == 1
                    );
                }
                let cycle = u64::from(retained.cycles(tile.class_id)[local]);
                let digits = pointer.digits(cycle).unwrap();
                for (chunk, (_, width)) in pointer.packed_chunks().enumerate() {
                    for value in 1..1 << width {
                        let cell = pointer
                            .packed_cell(&packed, record, chunk, value)
                            .unwrap()
                            .unwrap();
                        assert_eq!(root_bit(&rows, cell), value == digits[chunk]);
                    }
                }
            }
        }
    }
}

// keep: (b) public committed_rows clears stale bits in BitZ rectangles of caller-supplied rows
#[test]
fn committed_rows_clears_stale_bitz_rectangle_bits() {
    let prep = advice_population(&[MUL, MULW], ProgramMode::Public);
    let (checked, _, _, family) =
        admit(&prep.preprocessing, &prep.statement, &prep.witness).unwrap();
    let (family, desc) = (family.unwrap(), checked.families());
    let rows_needed = (1usize << desc.log_T()) << desc.placement().log_committed_sheets();
    let mut dirty = vec![[1, 0, 0, 0]; rows_needed];
    let expected = family.committed_rows(&dirty, desc).unwrap();
    let place = desc.integer_placement().unwrap();
    let (advice, packed) = place.record_rects().unwrap();
    let upper = place.upper_rects();
    for span in advice
        .spans()
        .iter()
        .chain(packed.spans())
        .chain(upper.iter().flat_map(|u| u.spans()))
    {
        let r0 = span.rect.row as usize;
        let (c0, cols) = (span.rect.column, 1usize << span.rect.log_columns);
        for row in &mut dirty[r0..r0 + (1usize << span.rect.log_rows)] {
            (c0..c0 + cols).for_each(|c| row[c / 64] |= 1u64 << (c % 64));
        }
    }
    assert_ne!(dirty.as_slice(), &*expected);
    assert_eq!(family.committed_rows(&dirty, desc).unwrap(), expected);
}

#[test]
fn p7_admission_requires_retained_integer_records() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        configuration,
        ProgramMode::Public,
        (),
        &admission,
    );
    let witness = &prepared.witness;
    let unretained = BinaryJoltWitness::from_bits_with_registers(
        witness.layout().clone(),
        prepared.preprocessing.shared_bytecode().clone(),
        Arc::clone(witness.bits()),
        witness.initial_ram().to_vec(),
        witness.final_pc(),
        witness.initial_registers().to_vec(),
    )
    .unwrap();
    assert!(unretained.integer_records().is_none());
    assert!(admit(&prepared.preprocessing, &prepared.statement, &unretained).is_err());
}

#[test]
fn admission_relayout_shares_final_rows_and_preserves_native_indices() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(configuration, 1).unwrap();
    let mut words = all_opcode_words();
    let _ = words.splice(4..4, [asm::auipc(18, 16), asm::ld(19, 18, 0)]);
    words.extend([asm::addi(0, 0, 0); 300]);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let registration = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let prepared = fixture::prepare_elf_configured_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Public,
        &[],
        (),
        MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 4096,
            heap_size: 0x20000,
            program_size: None,
        },
        Some(10),
        &registration,
    );
    let witness = &prepared.witness;
    let (checked, admission) =
        WitnessAdmission::new(&prepared.preprocessing, &prepared.statement, witness).unwrap();
    assert_ne!(checked.layout(), witness.layout());
    let trace = admission.trace(witness).unwrap();
    let native = trace.plane_view().host_bits().unwrap();
    let committed = admission.family().unwrap().1.unwrap();
    assert_eq!(committed.len(), witness.cycle_count());
    assert!(Arc::ptr_eq(
        trace.plane_view().bits.host().unwrap(),
        committed
    ));
    for (selected, original) in native.iter().zip(witness.bits().iter()) {
        assert_eq!(
            checked.layout().inc(selected),
            witness.layout().inc(original)
        );
        assert_eq!(
            checked.layout().bytecode_index(selected),
            witness.layout().bytecode_index(original)
        );
        assert_eq!(
            checked.layout().ram_index(selected),
            witness.layout().ram_index(original)
        );
    }
}

#[test]
fn native_relayout_rows_share_storage_and_preserve_fields() {
    let (_, _, witness) = crate::witness_fixtures::support::counting_loop();
    let trace = match witness.trace() {
        WitnessTraceRef::Narrow(trace) => Some(trace),
        WitnessTraceRef::Wide(_) => None,
    }
    .unwrap();
    let original = witness.layout();
    let selected = original
        .with_read_address_counts(
            (original.bytecode_ra().len() + 1).min(original.log_K_bytecode()),
            (original.ram_ra().len() + 1).min(original.log_K_ram()),
        )
        .unwrap();
    assert_ne!(&selected, original);
    let rows = trace.native_rows(&selected, witness.cycle_count()).unwrap();
    let relaid = trace
        .with_relayout_rows(&selected, Arc::clone(&rows))
        .unwrap()
        .unwrap();
    let recoded = relaid.trace_ref(trace);
    assert!(Arc::ptr_eq(
        recoded.plane_view().bits.host().unwrap(),
        &rows
    ));
    for (recoded, native) in rows.iter().zip(witness.bits().iter()) {
        assert_eq!(selected.inc(recoded), original.inc(native));
        assert_eq!(
            selected.bytecode_index(recoded),
            original.bytecode_index(native)
        );
        assert_eq!(selected.ram_index(recoded), original.ram_index(native));
    }
}

struct NativeGrowth {
    witness: BinaryJoltWitness,
    statement: Statement,
    selected: Layout,
    rows: usize,
}

impl NativeGrowth {
    fn new() -> Self {
        let configuration = Configuration::RV64I.with(Addon::M);
        let mut words = vec![
            asm::auipc(20, 0),
            asm::addi(20, 20, -8),
            asm::addi(2, 0, 3),
            asm::addi(4, 0, 5),
            asm::auipc(18, 16),
            asm::ld(19, 18, 0),
        ];
        for (funct3, count) in [(0, 257), (1, 257), (2, 482)] {
            words.extend(vec![fixture::binary_word(0x33, 1, funct3, 10, 2, 4); count]);
        }
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program = preprocess_with_configuration(
            &elf,
            MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 0x20000,
                ..MemoryConfig::default()
            },
            DecodeMode::Strict,
            configuration,
        )
        .unwrap();
        let mut output = trace_adapt(
            &elf,
            &[],
            &program.memory_config,
            DecodeMode::Strict,
            &program.bytecode,
            &program.image,
            program.entry_pc,
        )
        .unwrap();
        assert!(output.trace.facts.len() <= 1024);
        let stall = *output.trace.facts.last().unwrap();
        output.trace.facts.resize(1024, stall);
        let layout = Layout::new_with_configuration(
            10,
            14,
            MemoryLayout::try_new(&program.memory_config)
                .unwrap()
                .get_lowest_address(),
            configuration,
        )
        .unwrap();
        assert_eq!(
            layout
                .bytecode_ra()
                .iter()
                .map(|c| c.bits())
                .collect::<Vec<_>>(),
            [5, 5]
        );
        let witness = BinaryJoltWitness::from_facts(
            layout,
            StaticBytecode::new(program.bytecode).unwrap(),
            &output.trace.facts,
            program.image,
        )
        .unwrap();
        let counts = witness
            .integer_records()
            .unwrap()
            .counts()
            .map(|n| n as u64);
        assert_eq!(counts.iter().sum::<u64>(), 996);
        let (selected, placement) =
            RecordPlacement::with_native_layout(witness.layout(), 10, &counts, &[]).unwrap();
        assert_eq!(
            selected
                .bytecode_ra()
                .iter()
                .map(|c| c.bits())
                .collect::<Vec<_>>(),
            [2, 2, 2, 2, 2]
        );
        assert_eq!(placement.geometry().log_committed_sheets(), 0);
        Self {
            witness,
            statement: Statement {
                continuation: None,
                device: output.device,
            },
            selected,
            rows: 2048,
        }
    }
}

#[test]
fn growing_relayout_borrows_native_prefix_and_preserves_fields() {
    let fixture = NativeGrowth::new();
    let witness = &fixture.witness;
    let trace = match witness.trace() {
        WitnessTraceRef::Narrow(trace) => Some(trace),
        WitnessTraceRef::Wide(_) => None,
    }
    .unwrap();
    // Admission now fits on one sheet, so add a tail to exercise a grown backing.
    let mut rows = trace.native_rows(&fixture.selected, fixture.rows).unwrap();
    assert!(rows[witness.cycle_count()..]
        .iter()
        .all(|row| *row == [0; 4]));
    Arc::make_mut(&mut rows)[witness.cycle_count()..].fill([u64::MAX; 4]);
    let relaid = trace
        .with_relayout_rows(&fixture.selected, Arc::clone(&rows))
        .unwrap()
        .unwrap();
    let recoded = relaid.trace_ref(trace);
    let native = recoded.plane_view();
    assert!(Arc::ptr_eq(native.bits.host().unwrap(), &rows));
    assert_eq!(native.bits().unwrap().len(), witness.cycle_count());
    assert_eq!(native.bits.len(), witness.cycle_count());
    assert!(native.bits.get(witness.cycle_count()).is_none());
    assert_eq!(rows[witness.cycle_count()], [u64::MAX; 4]);
    for (selected, original) in native
        .host_bits()
        .unwrap()
        .iter()
        .zip(witness.bits().iter())
    {
        let [inc, fixed, ..] = *original;
        let mut expected = [inc, fixed & ((1 << (FIXED_COLUMNS - 64)) - 1), 0, 0];
        fixture
            .selected
            .write_bytecode_index(&mut expected, witness.layout().bytecode_index(original))
            .unwrap();
        fixture
            .selected
            .write_ram_index(&mut expected, witness.layout().ram_index(original))
            .unwrap();
        assert_eq!(*selected, expected);
    }
    let descriptor = rows::fixture(witness.layout().configuration(), 1).unwrap();
    let registration =
        Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        Arc::clone(witness.bytecode()),
        witness.initial_ram().to_vec(),
        MachineConfig {
            program: ProgramMode::Public,
            ..MachineConfig::default()
        },
        (),
        descriptor.digest(),
        &registration,
        witness.bytecode().pc_base(),
    )
    .unwrap();
    // Ladder capacities 320 + 320 + 512 exceed the fixture's 1,024 cycles.
    assert!(matches!(
        WitnessAdmission::new(&preprocessing, &fixture.statement, witness),
        Err(BinaryJoltProverError::Capacity(CapacityError::Resource(
            "live cycles"
        )))
    ));
    let profile = CapacityProfile::from_capacities([
        (RecordType::M(MOpcode::MUL), 257),
        (RecordType::M(MOpcode::MULH), 257),
        (RecordType::M(MOpcode::MULHSU), 482),
    ])
    .unwrap();
    let witness = &fixture
        .witness
        .with_capacity_policy(CapacityPolicy::Profile(profile));
    let (checked, admission) =
        WitnessAdmission::new(&preprocessing, &fixture.statement, witness).unwrap();
    assert_eq!(checked.layout(), &fixture.selected);
    assert_eq!(checked.families().placement().log_committed_sheets(), 0);
    let admitted = admission.trace(witness).unwrap().plane_view();
    let committed = Arc::clone(admission.family().unwrap().1.unwrap());
    assert_eq!(committed.len(), witness.cycle_count());
    assert!(Arc::ptr_eq(admitted.bits.host().unwrap(), &committed));
    assert_eq!(admitted.bits.len(), witness.cycle_count());
    let (owned, admission) = admission.share_family_rows(witness.clone()).unwrap();
    let native = admission.trace(&owned).unwrap().plane_view();
    assert!(Arc::ptr_eq(owned.bits(), &committed));
    assert!(Arc::ptr_eq(native.bits.host().unwrap(), &committed));
    assert_eq!(native.bits().unwrap().len(), witness.cycle_count());
    assert!(native.bits.get(witness.cycle_count()).is_none());
    let b = BinaryJoltBackend::optimized();
    let owned_proof = super::prove_owned::<WhirBits>(
        &preprocessing,
        &fixture.statement,
        witness.clone(),
        &b,
        &CpuBackend,
        |_| {},
    )
    .unwrap();
    let proof = super::prove::<WhirBits>(&preprocessing, &fixture.statement, witness, &b).unwrap();
    for p in [&owned_proof, &proof] {
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &fixture.statement,
            p,
            ByteAdmission::Integer,
            Single::default(),
        ))
        .unwrap();
    }
}

#[test]
fn matching_layout_stages_borrow_the_native_prefix_of_growth() {
    let fixture = NativeGrowth::new();
    let witness = &fixture.witness;
    let trace = match witness.trace() {
        WitnessTraceRef::Narrow(trace) => Some(trace),
        WitnessTraceRef::Wide(_) => None,
    }
    .unwrap();
    let canonical = trace
        .native_rows(&fixture.selected, witness.cycle_count())
        .unwrap();
    let relaid = trace
        .with_relayout_rows(&fixture.selected, canonical)
        .unwrap()
        .unwrap();
    let matching = relaid.trace_ref(trace);
    assert!(matching.relayout(&fixture.selected).unwrap().is_none());
    let mut committed = matching
        .native_rows(&fixture.selected, fixture.rows)
        .unwrap();
    Arc::make_mut(&mut committed)[witness.cycle_count()..].fill([u64::MAX; 4]);
    let stages = matching.with_native_prefix(&committed).unwrap();
    let native = stages.plane_view();
    assert!(Arc::ptr_eq(native.bits.host().unwrap(), &committed));
    assert_eq!(native.bits().unwrap().len(), witness.cycle_count());
    assert!(native.bits.get(witness.cycle_count()).is_none());
    assert_eq!(
        native.host_bits().unwrap(),
        matching.plane_view().host_bits().unwrap()
    );
    assert!(matching.with_native_prefix(&Arc::from([[0; 4]])).is_err());
}
