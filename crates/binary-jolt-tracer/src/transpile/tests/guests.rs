use super::*;

fn committed_guests() -> Vec<(&'static str, BinaryJoltProgram, TraceInputs, u64)> {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../binary-jolt-prover/tests/fixtures/real");
    [
        ("input-loop", 7_u64, 21_u64),
        ("byte-checksum", 0, 2016),
        ("recursion", 6, 22),
    ]
    .into_iter()
    .map(|(name, input, expected)| {
        let elf = std::fs::read(fixtures.join(format!("{name}.elf"))).unwrap();
        let image = decode_elf(&elf, &Configuration::RV64I.source_profile()).unwrap();
        let program = BinaryJoltProgram::from_elf_bytes_with_profile(
            elf,
            Configuration::RV64I.source_profile(),
        );
        let inputs = TraceInputs::new(
            input.to_le_bytes().to_vec(),
            Vec::new(),
            Vec::new(),
            MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 4096,
                program_size: Some(image.program_end - ENTRY),
            },
        );
        (name, program, inputs, expected)
    })
    .collect()
}

#[test]
fn transpile_committed_rv64i_guest_elfs() {
    for (name, program, inputs, expected) in committed_guests() {
        let output = compare(&program, &inputs);
        assert_eq!(output.device.outputs, expected.to_le_bytes(), "{name}");
        assert!(!output.device.panic, "{name}");
    }
}

// Every v1 window byte must stay identical: the windows are what the prover
// consumes. The digest was recorded before the expanded-row
// mode existed. The generated C text is not pinned, so a change that keeps
// the windows may reshape it freely.
#[test]
fn transpile_rv64i_v1_windows_match_recorded_digest() {
    let mut windows = Hasher::new();
    for (_, program, inputs, _) in committed_guests() {
        let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
        let layout = MemoryLayout::new(&inputs.memory_config);
        let ram_words =
            ((layout.heap_end - layout.get_lowest_address()) as usize / 8).next_power_of_two();
        let config = TraceLogConfig::with_geometry(1 << 14, ram_words, 1024, 2).unwrap();
        stream_config(&native, &program, &inputs, config, |window| {
            for segment in window.segments() {
                windows.update(segment);
            }
        })
        .unwrap();
    }
    assert_eq!(
        windows.finalize().to_hex().as_str(),
        "301d047e889e2182640ce3caa0a3f12fc6986ee6cd1a6906b4faa4b7e56d85f2"
    );
}

fn compare_bench_guest(name: &str, iterations: u64) {
    let elf = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../binary-jolt-prover/benches/guests")
            .join(name)
            .join("guest.elf"),
    )
    .unwrap();
    let image = decode_elf(&elf, &Configuration::RV64I.source_profile()).unwrap();
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, Configuration::RV64I.source_profile());
    // The device-trace bench layout: the heap fills the fixed20 RAM domain.
    let mut config = MemoryConfig {
        max_input_size: 16,
        max_output_size: 32,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65536,
        heap_size: 0,
        program_size: Some(image.program_end - ENTRY),
    };
    let layout = MemoryLayout::new(&config);
    config.heap_size = layout.get_lowest_address() + (8 << 20) - layout.heap_end;
    let inputs = TraceInputs::new(
        [iterations.to_le_bytes(), 5_u64.to_le_bytes()].concat(),
        Vec::new(),
        Vec::new(),
        config,
    );
    let output = compare(&program, &inputs);
    assert!(output.trace.len() > 1 << 14);
    assert!(!output.device.panic);
}

#[test]
fn transpile_sha256_chain_bench_guest() {
    compare_bench_guest("sha256-chain", 6);
}

#[test]
fn transpile_keccak_chain_bench_guest() {
    compare_bench_guest("keccak-chain", 3);
}

#[test]
fn transpile_merge_sort_bench_guest() {
    compare_bench_guest("merge-sort", 1);
}
