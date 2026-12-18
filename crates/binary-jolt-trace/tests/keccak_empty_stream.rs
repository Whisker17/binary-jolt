#![cfg(feature = "trace-timing")]
#![expect(
    clippy::unwrap_used,
    reason = "real guest setup and bounded tracing must succeed"
)]

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::{DecodeMode, PortCycle};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_tracer::measure_source;
use common::jolt_device::MemoryConfig;
use rayon::ThreadPoolBuilder;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(
    dead_code,
    reason = "shared ISA encoder covers other instruction suites"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

#[test]
fn enabled_unused_keccak_preserves_bounded_source_chunks_with_both_alignment_modes() {
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: None,
    };
    for straddle in [false, true] {
        let words = [
            asm::addi(10, 0, 1),
            asm::slli(10, 10, 31),
            asm::addi(10, 10, 1024),
            asm::addi(11, 0, 0x5a5),
            asm::sd(10, 11, if straddle { 7 } else { 0 }),
            asm::lui(6, 32),
            asm::addi(6, 6, 1),
            asm::addi(6, 6, -1),
            asm::bne(6, 0, -4),
            asm::jolt_success(),
        ];
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        for enabled in [false, true] {
            let mut configuration = Configuration::RV64I;
            if straddle {
                configuration = configuration.with(Addon::Zicclsm);
            }
            if enabled {
                configuration = configuration.with(Addon::Xkeccak);
            }
            let program =
                preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration)
                    .unwrap();
            assert_eq!(program.bytecode.configuration(), configuration);
            assert!(program.bytecode.rows().iter().all(|row| row.call.is_none()));
            for threads in [1, 2] {
                let pool = ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (output, metrics) = pool.install(|| {
                    measure_source(|| {
                        trace_adapt(
                            &elf,
                            &[],
                            &program.memory_config,
                            DecodeMode::Strict,
                            &program.bytecode,
                            &program.image,
                            program.entry_pc,
                        )
                    })
                });
                let output = output.unwrap();
                assert_eq!(output.trace.ports, [] as [PortCycle; 0]);
                assert_eq!(output.trace.unaligned_accesses, u64::from(straddle));
                // Zicclsm records a fused straddle without adding slow-path cycles.
                assert_eq!(output.trace.straddles.len(), usize::from(straddle));
                assert_eq!(output.trace.slow_path_cycles, 0);
                assert_eq!(
                    output.trace.final_pc(),
                    program.entry_pc + 4 * (words.len() as u64 - 1)
                );
                assert!(output.dimensions.trace_length > 1 << 18);
                assert!(
                    metrics.sink_chunks >= 2,
                    "{configuration:?}, threads={threads}: {metrics:?}"
                );
                assert!(metrics.max_sink_rows <= 1 << 18, "{metrics:?}");
                assert!(metrics.max_sink_rows < output.dimensions.trace_length as u64);
                assert_eq!(metrics.rows_emitted, output.dimensions.trace_length as u64);
            }
        }
    }
}
