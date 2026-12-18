use binary_jolt_arith::{integer::MOpcode, Addon, Configuration, Mode};
use binary_jolt_isa::{decode_elf, decode_instruction, DecodeMode};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_tracer::SourceTracerBackend;
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
#[cfg(feature = "prover")]
use gf128_guest_contract::evaluate_gkr_accumulator;
use gf128_guest_contract::{
    evaluate, evaluate_gkr, evaluate_lease, evaluate_operation, Operation, Workload, INPUT_BYTES,
    OUTPUT_BYTES, RESULT_COUNT,
};
use jolt_algebra::{Ring, F128};
use jolt_program::{
    execution::{JoltProgram, TraceInputs},
    ProgramError,
};
use object::{File, Object, ObjectSection, SectionKind};
use serde_json::Value;
use std::{env, fs, path::Path, process::Command};

const WITHOUT_GF: Configuration = Configuration::RV64I.with(Addon::M);
const WITH_GF: Configuration = WITHOUT_GF.with(Addon::Xgf128);

fn artifact(variable: &str) -> Vec<u8> {
    fs::read(
        env::var_os(variable)
            .unwrap_or_else(|| panic!("{variable} must point to a built artifact; see README.md")),
    )
    .unwrap()
}

// keep: (b) the linked guest executes exactly the fixture M instructions
#[test]
fn node_executes_only_the_program_opcodes() {
    let helper = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../crates/binary-jolt-keccak/rv-census/test/linker_test.py");
    let fixture = Command::new("python3")
        .arg("-B")
        .arg(helper)
        .arg("--emit-fixture")
        .output()
        .unwrap();
    assert!(
        fixture.status.success(),
        "{}",
        String::from_utf8_lossy(&fixture.stderr)
    );

    let elf = fixture.stdout;
    let object = File::parse(&*elf).unwrap();
    assert!(object.symbol_by_name("__node_pad_and_finish").is_none());
    let profile = WITHOUT_GF.source_profile();
    let image = decode_elf(&elf, &profile).unwrap();
    let program = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_untrusted_advice_size: 0,
        max_trusted_advice_size: 0,
        stack_size: 0x2000,
        heap_size: 0x10000,
        program_size: Some(image.program_end - RAM_START_ADDRESS),
    };
    let run = SourceTracerBackend::with_row_capacity(512)
        .with_profile(profile)
        .trace(&program, TraceInputs::new(vec![], vec![], vec![], memory))
        .unwrap();
    // The trace stops before the `jolt.success` row, so it has no halt row.
    assert!(!run.device.panic && run.device.outputs.is_empty());

    let mut total = [0; MOpcode::ALL.len()];
    for row in run.trace {
        let kind = image.instructions[row.instruction_index() as usize].kind();
        if let Some(op) = MOpcode::ALL.into_iter().find(|op| op.source_kind() == kind) {
            total[op as usize] += 1;
        }
    }
    assert_eq!(total, [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
}

fn inspect(elf: &[u8]) -> [usize; 3] {
    let object = File::parse(elf).unwrap();
    let with_gf = WITH_GF.source_profile();
    let without_gf = WITHOUT_GF.source_profile();
    let mut counts = [0; 3];
    for section in object.sections().filter(|s| s.kind() == SectionKind::Text) {
        let bytes = section.data().unwrap();
        let (words, trailing) = bytes.as_chunks::<4>();
        assert!(trailing.is_empty(), "unaligned compiler text");
        for (index, bytes) in words.iter().enumerate() {
            let word = u32::from_le_bytes(*bytes);
            let pc = section.address() + 4 * index as u64;
            // `noreturn` halts leave unreachable compiler UNIMP traps behind them.
            if word == 0xc000_1073 {
                continue;
            }
            decode_instruction(word, pc, false, &with_gf).unwrap();
            if word & 0xfe00_007f == 0xc000_000b {
                let flavour = ((word >> 12) & 7) as usize;
                counts[flavour] += 1;
                assert!(matches!(
                    decode_instruction(word, pc, false, &without_gf),
                    Err(ProgramError::IllegalSourceInstruction(_))
                ));
            }
        }
    }
    counts
}

struct Run {
    fields: Vec<u128>,
    opcodes: [usize; 3],
    cycles: usize,
}

fn execute(elf: &[u8], a: u128, b: u128, calls: Workload) -> Run {
    let services = matches!(calls, Workload::Services);
    let configuration = WITH_GF.with(Addon::Zicclsm);
    let config = MemoryConfig {
        max_input_size: INPUT_BYTES as u64,
        max_output_size: OUTPUT_BYTES as u64,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0x20_1000,
        heap_size: if services { 0x20_0000 } else { 0x1_0000 },
        program_size: None,
    };
    // Every guest holds unreachable compiler UNIMP traps.
    let decode = DecodeMode::DataHoles;
    let program = preprocess_with_configuration(elf, config, decode, configuration).unwrap();
    let mode = calls.mode();
    let input: Vec<_> = a
        .to_le_bytes()
        .into_iter()
        .chain(b.to_le_bytes())
        .chain(mode.to_le_bytes())
        .collect();
    let output = trace_adapt(
        elf,
        &input,
        &program.memory_config,
        decode,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    let mut opcodes = [0; 3];
    for fact in output
        .trace
        .facts
        .iter()
        .take(output.dimensions.trace_length)
    {
        let row = &program.bytecode.rows()[fact.bytecode_index as usize];
        if let Some(Mode::Gf(flavour)) = row.mode {
            opcodes[usize::from(flavour)] += 1;
        }
    }
    let (fields, trailing) = output.device.outputs.as_chunks::<16>();
    assert!(trailing.is_empty(), "partial field output");
    let fields = fields
        .iter()
        .map(|bytes| u128::from_le_bytes(*bytes))
        .collect();
    Run {
        fields,
        opcodes,
        cycles: output.dimensions.trace_length,
    }
}

#[test]
fn std_guest_field_contract_and_instruction_census() {
    let accelerated_elf = artifact("GF128_ACCELERATED_ELF");
    let software_elf = artifact("GF128_SOFTWARE_ELF");
    assert_eq!(evaluate_lease().unwrap(), 42);
    for elf in [&accelerated_elf, &software_elf] {
        let runtime = execute(elf, 0, 0, Workload::Lease);
        assert_eq!(runtime.fields, [42]);
        println!("fq_lease cycles={} value=42", runtime.cycles);
    }
    let static_counts = inspect(&accelerated_elf);
    assert!(static_counts.into_iter().all(|count| count > 0));
    assert_eq!(inspect(&software_elf), [0; 3]);
    // Frozen products/squares from the independently exported Akita vectors in
    // crates/jolt-algebra/tests/binary_vectors.rs, including the high basis bit.
    let vectors = [
        (0, u128::MAX, 0, 0),
        (
            1 << 127,
            0xe332_4d1c_3b98_e6a5_02a5_0d15_1799_69f6,
            0x985c_b6a4_b75c_f1fd_2ffe_d4f0_553d_6f4e,
            0xc000_0000_0000_0000_0000_0000_0000_1067,
        ),
        (
            u128::MAX,
            0x8e9f_27a7_5582_f194_7833_1bfe_4552_de28,
            0x27b0_fe28_ebd2_5ac3_071d_62e2_ed80_aee4,
            0x5555_5555_5555_5555_5555_5555_5555_402f,
        ),
    ];
    for (a, b, product, square) in vectors {
        let native = evaluate(a, b);
        assert_eq!((native[0], native[1]), (product, square));
        assert_eq!(native[4], 0);
        assert_eq!(native[5], a ^ b);
        assert_eq!(native[6], a);
        assert_eq!(native[7], 0);
        assert_eq!(native[8], a);
        assert_eq!(native[9], 0);
        assert_eq!(native[11], 0);
        assert_eq!(native[12], a ^ b);
        assert_eq!(native[13], native[3] ^ b);
        let a_field = F128::from_raw(a);
        let b_field = F128::from_raw(b);
        let word = F128::from_raw(b as u64 as u128);
        assert_eq!(native[2], (a_field * word).to_raw());
        assert_eq!(native[3], product ^ a ^ (b_field * word).to_raw());
        let gkr_native = evaluate_gkr(a, b);
        assert_eq!(gkr_native, [product, square, 0, 0, native[10]]);
        let gkr_accelerated = execute(&accelerated_elf, a, b, Workload::Gkr);
        let gkr_software = execute(&software_elf, a, b, Workload::Gkr);
        assert_eq!(gkr_accelerated.fields, gkr_native);
        assert_eq!(gkr_software.fields, gkr_native);
        assert!(gkr_accelerated.opcodes[0] > 0);
        assert_eq!(gkr_software.opcodes, [0; 3]);
        println!(
            "gkr input={a:032x},{b:032x} dynamic_fmul_fmacc_fhorner={:?} accelerated_cycles={} software_cycles={}",
            gkr_accelerated.opcodes, gkr_accelerated.cycles, gkr_software.cycles
        );
        #[cfg(feature = "prover")]
        {
            let accumulator_native = evaluate_gkr_accumulator(a, b);
            assert_eq!(accumulator_native, [product, product ^ square, square]);
            let accumulator_accelerated = execute(&accelerated_elf, a, b, Workload::GkrAccumulator);
            let accumulator_software = execute(&software_elf, a, b, Workload::GkrAccumulator);
            assert_eq!(accumulator_accelerated.fields, accumulator_native);
            assert_eq!(accumulator_software.fields, accumulator_native);
            assert!(accumulator_accelerated.opcodes[1] > 0);
            assert_eq!(accumulator_software.opcodes, [0; 3]);
            println!(
                "gkr_accumulator input={a:032x},{b:032x} dynamic_fmul_fmacc_fhorner={:?} accelerated_cycles={} software_cycles={}",
                accumulator_accelerated.opcodes, accumulator_accelerated.cycles, accumulator_software.cycles
            );
        }
        let abi = execute(&accelerated_elf, a, b, Workload::DirectAbi);
        let accelerated = execute(&accelerated_elf, a, b, Workload::Library);
        let software = execute(&software_elf, a, b, Workload::Library);
        assert_eq!(&accelerated.fields[..RESULT_COUNT], &native);
        assert_eq!(&software.fields[..RESULT_COUNT], &native);
        assert_eq!(software.opcodes, [0; 3]);
        assert!(accelerated.opcodes[0] > 0);
        assert!(accelerated.opcodes[1] > 0);
        assert_eq!(accelerated.opcodes[2], 0);
        let direct = [
            product,
            a ^ product,
            1 ^ product,
            square,
            a ^ product,
            a ^ product,
            (a_field.square() + b_field).to_raw(),
            square ^ b ^ 1,
            square ^ b ^ 1 ^ product,
        ];
        assert_eq!(accelerated.fields.len(), RESULT_COUNT);
        assert_eq!(abi.fields, direct);
        assert_eq!(abi.opcodes, [2, 11, 3]);
        assert_eq!(a_field * b_field, F128::from_raw(product));
        println!(
            "input={a:032x},{b:032x} static_fmul_fmacc_fhorner={static_counts:?} library_dynamic_fmul_fmacc_fhorner={:?} accelerated_cycles={} software_cycles={}",
            accelerated.opcodes, accelerated.cycles, software.cycles
        );
        let accelerated_control = execute(
            &accelerated_elf,
            a,
            b,
            Workload::Operation(Operation::Control),
        );
        let software_control =
            execute(&software_elf, a, b, Workload::Operation(Operation::Control));
        assert_eq!(accelerated_control.fields, [a]);
        assert_eq!(software_control.fields, [a]);
        assert_eq!(accelerated_control.opcodes, [0; 3]);
        assert_eq!(software_control.opcodes, [0; 3]);
        for (operation, expected, expected_opcodes) in [
            (Operation::Multiply, product, [1, 0, 0]),
            (Operation::Square, square, [1, 0, 0]),
            (Operation::WordMultiply, native[2], [1, 0, 0]),
            (Operation::Accumulate, a ^ product, [0, 1, 0]),
        ] {
            assert_eq!(evaluate_operation(operation, a, b), expected);
            let accelerated = execute(&accelerated_elf, a, b, Workload::Operation(operation));
            let software = execute(&software_elf, a, b, Workload::Operation(operation));
            assert_eq!(accelerated.fields, [expected]);
            assert_eq!(software.fields, [expected]);
            assert_eq!(accelerated.opcodes, expected_opcodes);
            assert_eq!(software.opcodes, [0; 3]);
            println!(
                "input={a:032x},{b:032x} operation={operation:?} dynamic_fmul_fmacc_fhorner={:?} accelerated_total_cycles={} accelerated_control_cycles={} accelerated_delta_including_dispatch={} software_total_cycles={} software_control_cycles={} software_delta_including_dispatch={}",
                accelerated.opcodes,
                accelerated.cycles,
                accelerated_control.cycles,
                accelerated.cycles as i128 - accelerated_control.cycles as i128,
                software.cycles,
                software_control.cycles,
                software.cycles as i128 - software_control.cycles as i128,
            );
        }
    }
}

#[path = "../runtime_workload.rs"]
mod runtime_workload;

fn runtime_manifest_matches(elf: &[u8], manifest: &Value) -> bool {
    use sha2::{Digest, Sha256};
    let hash = format!("{:x}", Sha256::digest(elf));
    if manifest["elf_sha256"].as_str() != Some(hash.as_str()) {
        return false;
    }
    let object = File::parse(elf).unwrap();
    let text: Vec<_> = object
        .sections()
        .filter(|s| s.kind() == SectionKind::Text)
        .collect();
    assert_eq!(text.len(), 1);
    let section = &text[0];
    assert_eq!(section.address() % 4, 0);
    let (words, trailing) = section.data().unwrap().as_chunks::<4>();
    assert!(trailing.is_empty());
    // The inventory records UNIMP holes and the `ebreak` failure halt.
    let profile = WITH_GF.source_profile();
    let mut sites = Vec::new();
    for (index, bytes) in words.iter().enumerate() {
        let word = u32::from_le_bytes(*bytes);
        let pc = section.address() + 4 * index as u64;
        if word == 0x0010_0073 {
            sites.push(pc);
        } else if decode_instruction(word, pc, false, &profile).is_err() {
            assert_eq!(
                word, 0xc000_1073,
                "only inspected compiler UNIMP traps may be holes"
            );
            sites.push(pc);
        }
    }
    assert!(!sites.is_empty());
    let expected: Vec<_> = manifest["sites"]
        .as_array()
        .unwrap()
        .iter()
        .map(|site| site["address"].as_u64().unwrap())
        .collect();
    sites == expected
}

#[test]
fn canonical_services_run_without_entropy_or_spawned_threads() {
    let native = runtime_workload::evaluate().unwrap();
    // The Epoch 1 snapshot instance starts directly with the word 42.
    assert_eq!(
        &native[..4],
        &[
            0x57b5_5bc4_6119_c661_8b6b_6a9e_9250_0d9d,
            0x6e61_dab7_feef_272b_fe25_c982_565f_b250,
            1,
            1,
        ]
    );
    let elf = artifact("GF128_RUNTIME_ELF");
    let manifest: Value = serde_json::from_slice(&artifact("GF128_RUNTIME_MANIFEST")).unwrap();
    assert!(runtime_manifest_matches(&elf, &manifest));
    let mut changed = elf.clone();
    let last = changed.len() - 1;
    changed[last] ^= 1;
    assert!(!runtime_manifest_matches(&changed, &manifest));
    let run = execute(&elf, 0, 0, Workload::Services);
    assert_eq!(&run.fields[..4], &native[..4]);
    assert_eq!(&run.fields[4..], &[1, 42, 0]);
    println!("canonical_services dynamic_fmul_fmacc_fhorner={:?} cycles={} rayon_threads={} entropy_bytes={} transcript={:032x?}", run.opcodes, run.cycles, run.fields[4], run.fields[6], &run.fields[..2]);
}
