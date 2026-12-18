use super::*;
use binary_jolt_arith::Addon;
use jolt_program::error::ProgramError;
use jolt_program::execution::JoltProgram;

#[test]
fn transpile_rv64im_profile_preserves_frozen_results_and_trace_log() {
    // ISA results in MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM/REMU/MULW/
    // DIVW/DIVUW/REMW/REMUW order. These also pin signed overflow and div0.
    let vectors: &[(u64, u64, [u64; 13])] = &[
        (
            0x8000_0000_0000_0000,
            u64::MAX,
            [
                0x8000_0000_0000_0000,
                0,
                0x8000_0000_0000_0000,
                0x7fff_ffff_ffff_ffff,
                0x8000_0000_0000_0000,
                0,
                0,
                0x8000_0000_0000_0000,
                0,
                0,
                0,
                0,
                0,
            ],
        ),
        (
            0x8000_0000,
            u64::MAX,
            [
                0xffff_ffff_8000_0000,
                u64::MAX,
                0x7fff_ffff,
                0x7fff_ffff,
                0xffff_ffff_8000_0000,
                0,
                0,
                0x8000_0000,
                0xffff_ffff_8000_0000,
                0xffff_ffff_8000_0000,
                0,
                0,
                0xffff_ffff_8000_0000,
            ],
        ),
        (
            u64::MAX,
            0,
            [
                0,
                0,
                0,
                0,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                0,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
            ],
        ),
        (
            0x8765_4321_fedc_ba98,
            0x8123_4567_0123_4567,
            [
                0x385c_ec6f_23e2_0b28,
                0x3bc4_25d8_1483_4b64,
                0xc329_68fa_1360_05fc,
                0x444c_ae61_1483_4b63,
                0,
                1,
                0x8765_4321_fedc_ba98,
                0x0641_fdba_fdb9_7531,
                0x23e2_0b28,
                u64::MAX,
                0xe0,
                u64::MAX,
                0x78,
            ],
        ),
    ];
    let encodings = [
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
    ];
    let mut f = Fixture::new();
    f.inputs.inputs = vectors
        .iter()
        .flat_map(|(a, b, _)| [*a, *b])
        .flat_map(u64::to_le_bytes)
        .collect();
    f.inputs.memory_config.max_input_size = f.inputs.inputs.len() as u64;
    let layout = f.layout();
    f.address(30, layout.input_start);
    f.address(31, layout.output_start);
    let mut expected_words = Vec::new();
    for (vector, (_, _, expected)) in vectors.iter().enumerate() {
        for (kind, &(op, f3)) in encodings.iter().enumerate() {
            for rd in [10, 0, 2, 3] {
                f.words.extend([
                    immediate(3, 3, 2, 30, 16 * vector as i32),
                    immediate(3, 3, 3, 30, 16 * vector as i32 + 8),
                    register(op, f3, 1, rd, 2, 3),
                    store(3, 31, rd, 8 * expected_words.len() as i32),
                ]);
                expected_words.push(if rd == 0 { 0 } else { expected[kind] });
            }
        }
    }
    f.words.push(HALT);
    let mut program = f.program();
    // Declaring only RV64I must still reject the same M-containing ELF.
    assert!(matches!(
        TranspiledProgram::compile(&program, DecodeMode::Strict),
        Err(TranspileError::Trace(SourceExecutionError::Trace(
            TraceError::Program(ProgramError::IllegalSourceInstruction(Kind::MUL))
        )))
    ));
    program.set_profile(Configuration::RV64I.with(Addon::M).source_profile());
    let reference = SourceTracerBackend::default()
        .with_profile(program.profile())
        .trace(&program, f.inputs.clone())
        .unwrap();
    assert_eq!(reference.device.output_words_le(), expected_words);
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    compare_metadata(
        &native.execute(&program, f.inputs.clone()).unwrap(),
        &reference,
    );
    let mut window = vec![MaybeUninit::uninit(); reference.trace.len()];
    poison_rows(&mut window);
    let emitted = native
        .emit_into(&program, f.inputs.clone(), &mut window)
        .unwrap();
    compare_metadata(&emitted, &reference);
    compare_rows(&initialized_rows(&window, emitted.trace), &reference.trace);
    compare_trace_log(&native, &program, &f.inputs, &reference);
}

#[test]
fn transpile_rejects_profile_downgrade_before_execution_or_trace_publication() {
    let mut f = Fixture::new();
    f.words.extend([
        immediate(0x13, 0, 1, 0, 7),
        immediate(0x13, 0, 2, 0, 3),
        register(0x33, 0, 1, 3, 1, 2),
        HALT,
    ]);
    let mut program = f.program();
    program.set_profile(Configuration::RV64I.with(Addon::M).source_profile());
    let native = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    native.compact_trace_program(&program).unwrap();
    let mut downgraded = program.clone();
    downgraded.set_profile(Configuration::RV64I.source_profile());
    let mut window = vec![MaybeUninit::uninit(); 8];
    assert!(matches!(
        native.execute(&downgraded, f.inputs.clone()),
        Err(TranspileError::Identity)
    ));
    assert!(matches!(
        native.emit_into(&downgraded, f.inputs.clone(), &mut window),
        Err(TranspileError::Identity)
    ));
    assert!(matches!(
        native.compact_trace_program(&downgraded),
        Err(TranspileError::Identity)
    ));
    assert!(matches!(
        stream(&native, &downgraded, &f.inputs, 8, |_| panic!(
            "a profile mismatch must not publish a trace-log window"
        )),
        Err(TranspileError::Identity)
    ));
    downgraded.set_profile(
        Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zbc)
            .source_profile(),
    );
    assert!(matches!(
        native.compact_trace_program(&downgraded),
        Err(TranspileError::Identity)
    ));
    assert!(matches!(
        stream(&native, &downgraded, &f.inputs, 8, |_| panic!(
            "a same-base profile mismatch must not publish a trace-log window"
        )),
        Err(TranspileError::Identity)
    ));

    let foreign = JoltProgram::from_elf_bytes(program.elf_bytes().to_vec());
    let config = TraceLogConfig::with_geometry(8, 64, 1024, 2).unwrap();
    let mut a = vec![0; config.slot_bytes()];
    let mut b = vec![0; config.slot_bytes()];
    assert!(matches!(
        native.timed_trace_log_observed(
            &downgraded,
            f.inputs.clone(),
            config,
            [&mut a, &mut b],
            |_| panic!("an observed same-base mismatch must not publish a trace-log window"),
            None,
        ),
        Err(TranspileError::ProgramProfile(_))
    ));
    assert!(matches!(
        native.timed_trace_log_observed(
            &foreign,
            f.inputs,
            config,
            [&mut a, &mut b],
            |_| panic!("a nonproduction profile must not publish a trace-log window"),
            None,
        ),
        Err(TranspileError::ProgramProfile(_))
    ));
}
