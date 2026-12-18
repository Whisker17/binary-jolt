#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "invalid fixtures fail their enclosing test"
)]
use super::{count_records, exponents_from_counts, FamilyCallCounts, PortRecord, StraddleRead};
use crate::error::BinaryJoltProverError;
use crate::family::{calls, scan, FamilyWitness};
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, CycleReader, WitnessTrace};
use crate::stages::link::binary::BinaryRecordTable;
use crate::witness_fixtures::asm;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{
    Addon, Bytecode, BytecodeRow, Configuration, CycleFacts, Layout, Mode, Variant,
};
use binary_jolt_isa::{BigintFlavour, DecodeMode, KeccakCall, PortCall};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::stages::link::binary::shapes;
use binary_jolt_verifier::statement::FamilyDescriptor;
use common::jolt_device::MemoryConfig;
use jolt_field::F128;
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn fixture() -> BinaryJoltWitness {
    let configuration = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(2, 5, 0, configuration).unwrap();
    let bytecode = Arc::new(Bytecode::with_rows_for_test(
        vec![
            BytecodeRow {
                variant: Some(Variant::ADVICE),
                mode: Some(Mode::Mul(MOpcode::MUL)),
                ..BytecodeRow::default()
            },
            BytecodeRow {
                variant: Some(Variant::ADVICE),
                mode: Some(Mode::Mul(MOpcode::MULH)),
                pc: 4,
                ..BytecodeRow::default()
            },
            BytecodeRow {
                variant: Some(Variant::ADD),
                pc: 8,
                ..BytecodeRow::default()
            },
            BytecodeRow {
                variant: Some(Variant::ADD),
                pc: 12,
                ..BytecodeRow::default()
            },
        ],
        &layout,
    ));
    let facts: Vec<_> = (0..16)
        .map(|cycle| CycleFacts {
            bytecode_index: cycle % 4,
            ..CycleFacts::default()
        })
        .collect();
    BinaryJoltWitness::from_facts(
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        &facts,
        vec![],
    )
    .unwrap()
}

// keep: (a) the census counts retained M records while the exponent slot stays zero
#[test]
fn witness_census_matches_m_call_scan() {
    let witness = fixture();
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("narrow fixture");
    };
    let reader = CycleReader::new(witness.view(), &packed.trace);
    assert_eq!(scan(&reader).unwrap().counts(), FamilyCallCounts::default());
    assert_eq!(calls(&reader).unwrap().len(), 8);
    let expected = FamilyCallCounts {
        m: 8,
        ..FamilyCallCounts::default()
    };
    assert_eq!(
        scan(&reader).unwrap().into_counts(&witness).unwrap(),
        expected
    );
    assert_eq!(FamilyCallCounts::of_witness(&witness), expected);
    let families = FamilyEntry::of(witness.layout.configuration());
    assert_eq!(exponents_from_counts(expected, &families), [0]);
}

// keep: (a) the diagnostic scan reports the first missing M operand row
#[test]
fn m_call_scan_reports_first_missing_operands() {
    let witness = fixture();
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("narrow fixture");
    };
    let mut common = witness.view();
    common.cycle_count = 7;
    let reader = CycleReader::new(common, &packed.trace);
    let cpu = calls(&reader).err().unwrap();
    assert!(matches!(
        cpu,
        BinaryJoltProverError::CycleIndex { cycle: 8, rows: 7 }
    ));
}

// keep: (a) replay retains the source cycles and per-family order of alternating port calls
#[test]
fn alternating_memory_port_calls_replay_with_local_ordinals() {
    let elf = build_elf64(
        &[
            asm::addi(10, 0, 1),
            asm::slli(10, 10, 31),
            asm::addi(10, 10, 1024),
            asm::addi(11, 10, 256),
            asm::addi(12, 10, 512),
            BigintFlavour::from_slot(0, false).unwrap().word(),
            0xc200_000b,
            BigintFlavour::from_slot(1, false).unwrap().word(),
            0xc200_000b,
            asm::jolt_success(),
        ],
        &[],
        StrtabOrder::GnuLd,
    );
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: None,
    };
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    let output = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    let execution = output.trace;
    let layout = Layout::new_with_configuration(
        program.bytecode.log_K(),
        usize::from(execution.log_K_ram),
        program.bytecode.lowest_address(),
        configuration,
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_facts_with_ports(
        layout,
        StaticBytecode::new(Arc::new(program.bytecode)).unwrap(),
        &execution.facts,
        program.image,
        &output.device.memory_layout,
        &execution.ports,
        &execution.straddles,
    )
    .unwrap();
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("narrow fixture");
    };
    let common = witness.view();
    let reader = CycleReader::new(common, &packed.trace);
    let positions = common.precompile_cycles().unwrap();
    assert_eq!(
        positions
            .bigint_calls()
            .iter()
            .copied()
            .enumerate()
            .collect::<Vec<_>>(),
        [(0, 5), (1, 7)]
    );
    assert_eq!(
        positions
            .keccak_calls()
            .iter()
            .copied()
            .enumerate()
            .collect::<Vec<_>>(),
        [(0, 6), (1, 8)]
    );
    assert_eq!(positions.tagged_lanes().next(), None);
    assert!(!configuration.register_names().any(|name| name == 33));
    assert_eq!(
        witness
            .port_calls()
            .iter()
            .map(|record| (record.cycle, record.call))
            .collect::<Vec<_>>(),
        [
            (
                5,
                PortCall::Bigint(BigintFlavour::from_slot(0, false).unwrap())
            ),
            (6, PortCall::Keccak(KeccakCall::KeccakF)),
            (
                7,
                PortCall::Bigint(BigintFlavour::from_slot(1, false).unwrap())
            ),
            (8, PortCall::Keccak(KeccakCall::KeccakF)),
        ]
    );
    let calls = scan(&reader)
        .unwrap()
        .with_ports(&reader, witness.port_calls())
        .unwrap();
    assert_eq!(calls.counts().keccak, [0, 2]);
    let counts = FamilyCallCounts::of_witness(&witness);
    assert_eq!((counts.keccak, counts.bigint), ([0, 2], 2));
}

// keep: (c) the count builder visits each live record once and adds repeated cycles in characteristic two
#[test]
fn straddle_counts_visit_the_sparse_records_only() {
    let record = |cycle| PortRecord {
        flavour: Some(0),
        cycle,
        bases: Vec::new(),
        words: Vec::new(),
    };
    let records = [record(3), record(1 << 20), record(3)];
    let reads = [1, 2, 0].map(|ordinal| StraddleRead {
        ordinal,
        old: [0; 2],
        source: 0,
    });
    let mut visits = 0;
    let counts = count_records(records.iter().inspect(|_| visits += 1), &reads).unwrap();
    assert_eq!(visits, records.len());
    assert_eq!(
        counts.entries_in(0..(1 << 21)).collect::<Vec<_>>(),
        [(1 << 20, F128::from_raw(1))]
    );
}

// keep: (b) diagnostic scan preserves live GF records on a padded domain (DEL8 rev-rs-del8)
#[test]
fn scan_preserves_live_binary_records_on_padded_domain() {
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    // xgf128.mul rd=x4, rs1=x2, rs2=x6: rs1=0x0f, rs2=0x09 => GF(2)[x] product 0x77 = 119.
    let gf_mul = 0xc061_020b_u32;
    let elf = build_elf64(
        &[
            asm::addi(2, 0, 0x0f),
            asm::addi(6, 0, 0x09),
            gf_mul,
            asm::jolt_success(),
        ],
        &[],
        StrtabOrder::GnuLd,
    );
    let config = MemoryConfig {
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 4096,
        program_size: Some(4096),
    };
    let program =
        preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
    let output = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    let layout = Layout::new_with_configuration(
        program.bytecode.log_K(),
        usize::from(output.trace.log_K_ram),
        program.bytecode.lowest_address(),
        configuration,
    )
    .unwrap();
    let records = output.trace.precompile_records.clone().unwrap();
    assert_eq!(records.gf.len(), 1);
    let call = records.gf[0];
    assert_eq!(output.trace.facts[call.cycle as usize].rd_post_value, 0x77);
    assert_eq!(call.high_increment(), 0);
    let witness = BinaryJoltWitness::from_captured_facts(
        layout.clone(),
        StaticBytecode::new(program.bytecode).unwrap(),
        &output.trace.facts,
        vec![],
        &output.device.memory_layout,
        &output.trace.ports,
        &output.trace.straddles,
        Some(records.clone()),
        Some(&output.trace.gf_pairs),
    )
    .unwrap();
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("narrow fixture");
    };
    let reader = CycleReader::new(witness.view(), &packed.trace);
    let scanned = scan(&reader).unwrap();
    // Padded domain size byte 4 => 8 records for 1 live GF call.
    let descriptor = FamilyDescriptor::new(
        &layout,
        usize::from(output.trace.log_T()),
        &FamilyEntry::of(configuration),
        &[4],
    )
    .unwrap();
    let family = FamilyWitness::new(&scanned, &descriptor).unwrap().unwrap();
    let shape = &shapes(&descriptor).unwrap()[0];
    let expected = BinaryRecordTable::gf(&records.gf, shape).unwrap();
    assert_eq!(family.binary_tables(), std::slice::from_ref(&expected));
}
