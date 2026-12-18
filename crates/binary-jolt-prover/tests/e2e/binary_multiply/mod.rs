//! Carryless and GF(2^128) multiplication, from RV64 instructions to committed records.
use crate::{
    asm,
    bitz::support::{
        checked, execution,
        guest::{finish, immediate},
        header, prove, MODES,
    },
    execute::run_in_pool,
    fixture::{self, Prepared},
    wire,
};
use binary_jolt_arith::{
    family::binary::{CarrylessRecord, GfRecord},
    family::work::WorkScope,
    Addon, Configuration, Mode,
};
use binary_jolt_isa::Stride;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    family,
    plane::{BinaryJoltWitness, WitnessTraceRef},
    prover::{family_commitment, prove_with_transcript},
    stages::link::binary::BinaryRecordTable,
};
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::{
    admission::Admission,
    error::BinaryJoltVerifierError,
    key::KeyError,
    program::{ProgramError, ProgramMode, PublicProgram},
    stages::link::{binary::BinaryRecordShape, pointer::PointerLayout},
    statement::CheckedInputs,
    transcript::RecordedTranscript,
    whir::WhirBits,
};
use jolt_field::F128;
use jolt_transcript::{Encoding, TranscriptEvent};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

mod cutover;
mod packed_writes;
mod router_tests;
mod virtual_operands;

fn prepare<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    configuration: Configuration,
    mode: ProgramMode,
) -> Prepared<S> {
    fixture::prepare_with_scheme(
        configuration,
        mode,
        (),
        &Admission::fixture::<S>(configuration, mode),
    )
}

fn single_record(kind: u16, mode: ProgramMode) -> Prepared {
    let elf = build_elf64(&fixture::single_record_words(kind), &[], StrtabOrder::GnuLd);
    fixture::prepare_elf(&elf, fixture::family_configuration(kind), mode, &[])
}

// keep: (b) admitting a native statement searches the retained binary layout once
#[test]
fn native_statement_codecs_search_the_retained_layout_once() {
    let prepared = fixture::prepare(Configuration::RV64I.with(Addon::Zbc), ProgramMode::Public);
    let proof = prove(&prepared);
    {
        let work = WorkScope::new();
        let _ = checked(&prepared, &proof);
        assert_eq!(work.retained_layout_searches(), 1, "header admission");
    }
    let work = WorkScope::new();
    execution(&prepared, &proof).unwrap();
    assert_eq!(work.retained_layout_searches(), 1, "verification");
}

// keep: (e) every flavour proves in both modes, and every link, record and round value is bound
#[test]
fn binary_families_prove_and_bind_every_wire_value() {
    let mut portless = false;
    for configuration in fixture::configurations() {
        portless |= if configuration.m() {
            cutover::family_case::<WhirBits>(configuration)
        } else {
            cutover::family_case::<TransparentBits>(configuration)
        };
    }
    assert!(portless);
}

// keep: (d) the carryless transcript absorbs the shared increment in order
#[test]
fn whir_opens_all_addon_bytecode_with_m_and_misaligned_accesses() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Zbc)
        .with(Addon::Xgf128);
    for mode in MODES {
        let prepared = prepare::<WhirBits>(configuration, mode);
        let (proof, items, recorded) = crate::bitz::support::recorded(&prepared);
        let cycle = cutover::cycles(&prepared, &proof);
        let inc = cycle.values.inc.unwrap();
        let cells = cutover::gather_cells(&items, &cycle, configuration);
        let outputs = cells
            .into_iter()
            .map(|at| wire::values(&proof, at..at + 16)[0])
            .collect::<Vec<_>>();
        assert_eq!(outputs[9], inc);
        assert_eq!(outputs[18], inc);
        let expected = outputs
            .into_iter()
            .map(|value| TranscriptEvent::Absorb(value.encode().as_ref().to_vec()))
            .collect::<Vec<_>>();
        assert!(recorded
            .events()
            .windows(expected.len())
            .any(|window| window == expected));
        execution(&prepared, &proof).unwrap();
    }
}

// keep: (a) compiled native and software guests produce the same frozen outputs
#[test]
fn compiled_rust_binary_multiply_guests_and_software_baselines_prove() {
    let carryless = Configuration::RV64I.with(Addon::Zbc);
    let gf = Configuration::RV64I.with(Addon::Xgf128);
    let both = carryless.with(Addon::Xgf128);
    let cases: [(&str, &[u8], Configuration, u64); 6] = [
        (
            "carryless",
            include_bytes!("../../fixtures/real/carryless-multiply.elf"),
            carryless,
            0x8000_0000_0000_0003,
        ),
        (
            "gf128",
            include_bytes!("../../fixtures/real/gf128-multiply.elf"),
            gf,
            0xa3a,
        ),
        (
            "both",
            include_bytes!("../../fixtures/real/binary-multiply.elf"),
            both,
            0xa3a,
        ),
        (
            "both-with-m",
            include_bytes!("../../fixtures/real/binary-multiply-m.elf"),
            both.with(Addon::M),
            0xa3a,
        ),
        (
            "software-carryless",
            include_bytes!("../../fixtures/real/software-carryless-multiply.elf"),
            Configuration::RV64I,
            0x8000_0000_0000_0003,
        ),
        (
            "software-gf128",
            include_bytes!("../../fixtures/real/software-gf128-multiply.elf"),
            Configuration::RV64I,
            0xa3a,
        ),
    ];
    for (name, elf, configuration, output) in cases {
        if configuration.m() {
            cutover::compiled_case::<WhirBits>(name, elf, configuration, output);
        } else {
            cutover::compiled_case::<TransparentBits>(name, elf, configuration, output);
        }
    }
}

// keep: (c) compact records require one class and an unambiguous cycle pointer
#[test]
fn record_checks_detect_invalid_classes_and_wrong_cycle_pointers() {
    let gf = BinaryRecordShape::new(1, 1, PointerLayout::new(6).unwrap()).unwrap();
    let mut record = GfRecord::new(3, 0, [3, 5], 0).unwrap();
    let mut placed = BinaryRecordTable::gf(&[record], &gf).unwrap();
    assert_eq!(placed.cycle(0, &gf).unwrap(), 3);
    assert_eq!(placed.cycle(1, &gf).unwrap(), 0);
    assert_eq!(placed.inc_hi(0).unwrap(), 0);
    placed.groups[0].set(0, 63, true).unwrap();
    assert_eq!(placed.inc_hi(0).unwrap(), 1 << 63);
    let pointer = gf.pointer().chunks()[0].columns.start;
    placed.groups[1].set(0, pointer, true).unwrap();
    assert!(placed.cycle(0, &gf).is_err());
    record.class_mask |= 2;
    assert!(BinaryRecordTable::gf(&[record], &gf).is_err());
    record.class_mask = 0;
    assert!(BinaryRecordTable::gf(&[record], &gf).is_err());

    let shape = BinaryRecordShape::new(4, 1, PointerLayout::new(6).unwrap()).unwrap();
    let mut call = CarrylessRecord::new(3, 1, 3, 5).unwrap();
    let mut table = BinaryRecordTable::carryless(&[call], &shape).unwrap();
    assert_eq!(table.groups.len(), 2);
    assert_eq!(table.groups[0].width(), 64);
    assert_eq!(table.word(0).unwrap(), 15);
    assert_eq!(table.cycle(0, &shape).unwrap(), 3);
    assert_eq!(table.cycle(1, &shape).unwrap(), 0);
    table.groups[1]
        .set(0, shape.pointer().chunks()[0].columns.start, true)
        .unwrap();
    assert!(table.cycle(0, &shape).is_err());
    for invalid in [0, 3, 8] {
        call.class_mask = invalid;
        assert!(BinaryRecordTable::carryless(&[call], &shape).is_err());
    }
}

// keep: (c) the committed plane agrees with every bit of each placed group
#[test]
fn binary_records_are_written_to_each_separately_placed_group() {
    for configuration in fixture::configurations() {
        if configuration.m() {
            cutover::placement_case::<WhirBits>(configuration);
        } else {
            cutover::placement_case::<TransparentBits>(configuration);
        }
    }
}

// keep: (d) the edge vectors pin polynomial products on a padded trace
#[test]
fn binary_edge_vectors_prove_at_log_t_ten_in_both_program_modes() {
    let cases = [
        (0, u128::MAX, 0),
        (1, 1, 1),
        (1_u128 << 127, 2, 1_u128 << 127),
        (u128::MAX, u128::MAX, u128::MAX),
        (
            0x8123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0x9e37_79b9_7f4a_7c15_d1b5_4a32_d192_ed03,
            0x243f_6a88_85a3_08d3_1319_8a2e_0370_7344,
        ),
    ];
    for (kind, expected) in [(1, 0x6655_5e80_6a8b_897a_u64), (4, 0xb875_702a_2110_34af)] {
        let mut words = vec![
            asm::auipc(20, 0),
            asm::addi(20, 20, -8),
            asm::addi(22, 0, 0),
        ];
        for (a, b, c) in cases {
            immediate(&mut words, 2, a as u64);
            immediate(&mut words, 4, b as u64);
            if kind == 1 {
                immediate(&mut words, 3, (a >> 64) as u64);
                immediate(&mut words, 5, (b >> 64) as u64);
                for flavour in 0..3 {
                    if flavour == 1 {
                        immediate(&mut words, 8, c as u64);
                        immediate(&mut words, 9, (c >> 64) as u64);
                    }
                    words.push(fixture::binary_word(0xb, 0x60, flavour, 8, 2, 4));
                    words.extend([asm::xor(22, 22, 8), asm::xor(22, 22, 9)]);
                }
            } else {
                for funct3 in [1, 3, 2] {
                    words.push(fixture::binary_word(0x33, 5, funct3, 8, 2, 4));
                    words.push(asm::xor(22, 22, 8));
                }
            }
        }
        assert!(words.len() < 900);
        words.resize(900, asm::addi(0, 0, 0));
        finish(&mut words, 22);
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        for mode in MODES {
            let prepared = fixture::prepare_elf_with_scheme::<WhirBits>(
                &elf,
                fixture::family_configuration(kind),
                mode,
                &[],
                (),
                &Admission::fixture::<WhirBits>(fixture::family_configuration(kind), mode),
            );
            assert_eq!(
                prepared.witness.trace_exponent().unwrap(),
                TraceExponent::literal::<10>()
            );
            // Frozen outputs use polynomial convolution and long division by x^128+x^7+x^2+x+1.
            assert_eq!(prepared.statement.device.outputs, expected.to_le_bytes());
            let proof = prove(&prepared);
            execution(&prepared, &proof).unwrap();
        }
    }
}

// keep: (d) scaled guest outputs match the vectors even with the binary families disabled
#[test]
fn scaled_binary_guests_match_frozen_vectors_and_family_free_controls_prove() {
    use std::path::PathBuf;

    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/real");
    for (realistic, expected, controls) in [
        (
            false,
            [
                0x9120_91b5_fb4b_0d2c_u64,
                0xd4cc_157a_c4c6_d281,
                0x92e0_b922_139a_a129,
                0xeecc_f3da_70d0_8dff,
            ],
            [0x9471_2742_ea7d_cbb6_u64, 0x8710_e39d_80bf_9fff],
        ),
        (
            true,
            [
                0xd295_af0d_9ca9_99b6,
                0x1996_abb9_7a31_f577,
                0x7966_ecd1_3851_6ee3,
                0xf8f8_73c8_ef25_7d4c,
            ],
            [0x8022_4282_c291_0573, 0x741e_5108_f235_81a2],
        ),
    ] {
        let input = 7 | (u64::from(realistic) << 63);
        for (index, workload) in ["carryless", "horner", "inner", "mixed"]
            .into_iter()
            .enumerate()
        {
            let configuration = match workload {
                "carryless" => Configuration::RV64I.with(Addon::Zbc),
                "mixed" => Configuration::RV64I
                    .with(Addon::M)
                    .with(Addon::Zbc)
                    .with(Addon::Xgf128),
                _ => Configuration::RV64I.with(Addon::Xgf128),
            };
            let mut native_log_t = None;
            for (suffix, configuration, output) in [
                ("", configuration, expected[index]),
                ("-software", Configuration::RV64I, expected[index]),
                (
                    "-control",
                    configuration,
                    controls[usize::from(workload == "mixed")],
                ),
            ] {
                let elf = std::fs::read(directory.join(format!("binperf-{workload}{suffix}.elf")))
                    .unwrap();
                let padded = if suffix == "-control" {
                    native_log_t
                } else {
                    None
                };
                let run = if configuration.m() {
                    cutover::scaled_case::<WhirBits>
                } else {
                    cutover::scaled_case::<TransparentBits>
                };
                let log_t = run(
                    (workload, suffix, realistic),
                    &elf,
                    configuration,
                    output,
                    input,
                    padded,
                );
                if suffix.is_empty() {
                    native_log_t = Some(log_t);
                }
            }
        }
    }
}

// keep: (e) one record binds its zero-round check, both destinations and its exact output count
#[test]
fn single_records_bind_their_destinations_presence_and_output_dimensions() {
    use binary_jolt_verifier::admission::descriptor::envelope::REGISTERED_PREFIX_BYTES;
    use std::sync::Arc;

    for (kind, mode) in [1, 4]
        .into_iter()
        .flat_map(|kind| MODES.map(|mode| (kind, mode)))
    {
        let case = format!("kind {kind}, mode {mode:?}");
        let prepared = single_record(kind, mode);
        let (proof, items) = wire::capture(|| prove(&prepared));
        execution(&prepared, &proof).unwrap();
        assert_eq!(header(&prepared, &proof).exponents(), [1]);
        let checked = checked(&prepared, &proof);
        assert_eq!(checked.families().binary().len(), 1);
        let shapes =
            binary_jolt_verifier::stages::link::binary::shapes(checked.families()).unwrap();
        assert_eq!(shapes.len(), 1);
        assert_eq!(shapes[0].rounds(), 0);

        let columns = usize::from(checked.static_geometry().is_some()) * 256;
        let start = wire::ranges(&items, "memory.bytecode", "output")
            .nth(1 + columns)
            .unwrap()
            .start;
        let end = start + 16 * shapes[0].record_outputs();
        for altered in [
            [&proof[..start], &proof[end..]].concat(),
            [&proof[..end], &proof[start..]].concat(),
            [&proof[..end - 16], &proof[end..]].concat(),
            [&proof[..end], &[0; 16], &proof[end..]].concat(),
        ] {
            assert!(execution(&prepared, &altered).is_err(), "{case}");
        }
        let mut empty = proof.clone();
        let exponent = REGISTERED_PREFIX_BYTES + 2;
        assert_eq!(empty[exponent], 1);
        empty[exponent] = 0;
        assert!(execution(&prepared, &empty).is_err(), "{case}");
        if kind == 1 {
            let mut changed = proof.clone();
            let high = wire::ranges(&items, "memory.value", "output")
                .nth(4)
                .unwrap()
                .start;
            changed[high] ^= 1;
            assert!(
                execution(&prepared, &changed).is_err(),
                "{case}, high destination"
            );
        }

        let mut bits = prepared.witness.bits().to_vec();
        // Inc is the first committed word; replay propagates this false destination.
        bits[4][0] ^= 1;
        let mut forged = prepared;
        let honest = binary_tables(&forged);
        forged.witness = BinaryJoltWitness::from_bits(
            forged.witness.layout().clone(),
            forged.preprocessing.shared_bytecode().clone(),
            Arc::from(bits),
            forged.witness.initial_ram().to_vec(),
            forged.witness.final_pc(),
        )
        .unwrap();
        for (honest, table) in honest.iter().zip(&binary_tables(&forged)) {
            assert_eq!(honest.groups, table.groups);
        }
        // Commit the changed trace and regenerate every router, record and opening message.
        let proof = prove(&forged);
        assert!(
            execution(&forged, &proof).is_err(),
            "{case}, low destination"
        );
    }
}

fn binary_tables(prepared: &Prepared) -> Vec<BinaryRecordTable> {
    let (_, family) = family_commitment(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )
    .unwrap();
    family.unwrap().0.binary_tables().to_vec()
}

// keep: (a) an absent family proves without emitting a record
#[test]
fn genuinely_empty_binary_families_prove_in_both_program_modes() {
    let elf = build_elf64(
        &[
            asm::auipc(20, 0),
            asm::addi(20, 20, -8),
            asm::jolt_success(),
        ],
        &[],
        StrtabOrder::GnuLd,
    );
    for kind in [1, 4] {
        for mode in MODES {
            let prepared =
                fixture::prepare_elf(&elf, fixture::family_configuration(kind), mode, &[]);
            let proof = prove(&prepared);
            assert_eq!(header(&prepared, &proof).exponents(), [0]);
            assert_eq!(checked(&prepared, &proof).families().binary().len(), 0);
            execution(&prepared, &proof).unwrap();
        }
    }
}

// keep: (e) a synthetic expansion PC cannot serve as a valid instruction boundary
#[test]
fn pair_continuation_headers_reject_the_former_expansion_pc() {
    for mode in MODES {
        let prepared = single_record(1, mode);
        let origin = prepared
            .witness
            .bytecode()
            .rows()
            .iter()
            .find(|row| Stride::FULL.is_text_pc(row.pc) && row.mode == Some(Mode::Gf(0)))
            .unwrap();
        let bytecode = prepared.witness.bytecode();
        let expansion_pc = bytecode.pc_base() + 4 * bytecode.extent() + 1;
        assert_eq!(bytecode.index_of_pc(expansion_pc), None);
        assert_eq!(origin.pc_plus_imm, origin.pc);
        assert_eq!(origin.fall_through_pc, origin.pc + 4);
        let log_ram = prepared.witness.layout().log_K_ram() as u8;
        assert!(matches!(
            CheckedInputs::of_header(
                prepared.preprocessing.verifier(),
                &prepared.statement,
                prepared.witness.trace_exponent().unwrap(), log_ram,
                &[1],
                expansion_pc,
            ),
            Err(BinaryJoltVerifierError::FinalPcMisaligned { final_pc })
                if final_pc == expansion_pc
        ));
        assert!(matches!(
            PublicProgram::new(
                prepared.preprocessing.bytecode(),
                prepared.preprocessing.image(),
                expansion_pc
            ),
            Err(ProgramError::Key(KeyError::PcAlignment))
        ));
        let _ = CheckedInputs::of_header(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            prepared.witness.trace_exponent().unwrap(),
            log_ram,
            &[1],
            origin.fall_through_pc,
        )
        .unwrap();
    }
}

// keep: (a) a register pair can end on the final cycle
#[test]
fn pair_on_the_last_cycle_proves_in_both_modes() {
    for mode in MODES {
        let prepared = fixture::prepare_pair_at_trace_end(mode);
        assert_eq!(prepared.witness.cycle_count(), 8);
        let proof = prove(&prepared);
        execution(&prepared, &proof).unwrap();
    }
}
