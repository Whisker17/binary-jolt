//! The explicitly expanded trace-log ABI. Expected rows come from the source
//! tracer's second-word events and the test's legacy row counts.

use binary_jolt_arith::Configuration;
use binary_jolt_isa::SecondWord;
use common::constants::STACK_CANARY_SIZE;

use super::*;
use crate::transpile::{StraddleRows, MAX_OVERSHOOT};

mod fused;

/// Canonical extra rows per straddle: LOADn_X0 4; LH, LHU and SH 7; SW 11;
/// LD 12; LW and LWU 13; SD 19.
const ZICCLSM: StraddleRows = StraddleRows {
    load: [0, 7, 13, 12],
    load_x0: [0, 4, 4, 4],
    store: [0, 7, 11, 19],
};

const LB: u32 = 0;
const LH: u32 = 1;
const LW: u32 = 2;
const LD: u32 = 3;
const LBU: u32 = 4;
const LHU: u32 = 5;
const LWU: u32 = 6;
const SB: u32 = 0;
const SH: u32 = 1;
const SW: u32 = 2;
const SD: u32 = 3;

fn load(funct3: u32, rd: u8, rs1: u8, offset: i32) -> u32 {
    immediate(0x03, funct3, rd, rs1, offset)
}

fn add(rd: u8, rs1: u8, rs2: u8) -> u32 {
    register(0x33, 0, 0, rd, rs1, rs2)
}

fn addi(rd: u8, rs1: u8, value: i32) -> u32 {
    immediate(0x13, 0, rd, rs1, value)
}

struct Oracle {
    output: TraceOutput<Vec<SourceTraceRow>>,
    seconds: Vec<SecondWord>,
    /// The expanded start of each source row, then the expanded row count.
    starts: Vec<u64>,
}

fn oracle(program: &BinaryJoltProgram, inputs: &TraceInputs) -> Oracle {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let (output, seconds) = pool
        .install(|| {
            SourceTracerBackend::default()
                .with_misaligned_accesses(true)
                .trace_with_second_words(program, inputs.clone())
        })
        .unwrap();
    let image = decode_elf(program.elf_bytes(), &program.profile()).unwrap();
    let mut starts = Vec::with_capacity(output.trace.len() + 1);
    let mut next_second = seconds.iter().peekable();
    let mut start = 0;
    for (row, source) in output.trace.iter().enumerate() {
        starts.push(start);
        start += 1;
        if next_second
            .next_if(|second| second.row == row as u64)
            .is_some()
        {
            let instruction = &image.instructions[source.instruction_index() as usize];
            let kind = instruction.kind();
            let extra = match kind {
                Kind::LH | Kind::LHU | Kind::LW | Kind::LWU | Kind::LD
                    if instruction.row().operands.rd == Some(0) =>
                {
                    4
                }
                Kind::LH | Kind::LHU | Kind::SH => 7,
                Kind::LW | Kind::LWU => 13,
                Kind::LD => 12,
                Kind::SW => 11,
                Kind::SD => 19,
                _ => panic!("unexpected second word for {kind:?}"),
            };
            start += extra;
        }
    }
    assert!(next_second.next().is_none());
    starts.push(start);
    Oracle {
        output,
        seconds,
        starts,
    }
}

fn ram_words(inputs: &TraceInputs) -> usize {
    let layout = MemoryLayout::new(&inputs.memory_config);
    ((layout.heap_end - layout.get_lowest_address()) as usize / 8).next_power_of_two()
}

fn expanded(inputs: &TraceInputs, rows: usize, chunk: usize, chunks: usize) -> TraceLogConfig {
    TraceLogConfig::with_expanded_geometry(rows, ram_words(inputs), chunk, chunks).unwrap()
}

/// Initial canonical RAM, its lowest address and the initial registers.
fn initial(program: &BinaryJoltProgram, inputs: &TraceInputs) -> (Vec<u64>, u64, [u64; 32]) {
    let mut emulator = create_emulator(
        program.elf_bytes(),
        None,
        &inputs.inputs,
        &inputs.untrusted_advice,
        &inputs.trusted_advice,
        &inputs.memory_config,
        None,
    );
    let cpu = emulator.get_mut_cpu();
    let layout = cpu.mmu.jolt_device.as_ref().unwrap().memory_layout.clone();
    let lowest = layout.get_lowest_address();
    let ram_len = cpu.mmu.memory.memory.data.get_num_doublewords();
    let ram = (0..ram_words(inputs))
        .map(|i| {
            let address = lowest + i as u64 * 8;
            if address >= ENTRY && (address - ENTRY) / 8 >= ram_len as u64 {
                0
            } else {
                cpu.mmu.load_doubleword_raw(address)
            }
        })
        .collect();
    (ram, lowest, std::array::from_fn(|i| cpu.x[i] as u64))
}

/// Checks every published version 2 window against the oracle: the header,
/// each boundary's row, registers, PC, RAM-zero word and log offset, the lane
/// count, and the old words with each straddle's second word after its first.
/// No published window passes the padded row count. A complete run must also
/// match the final RAM, dimensions, device and row count.
fn check_log(
    native: &TranspiledProgram,
    program: &BinaryJoltProgram,
    inputs: &TraceInputs,
    oracle: &Oracle,
    config: TraceLogConfig,
) -> Result<TraceOutput<TraceLogSummary>, TranspileError> {
    let rows = &oracle.output.trace;
    let starts = &oracle.starts;
    let n = rows.len();
    let total = starts[n];
    let chunk = config.chunk_rows() as u64;
    let limit = config.padded_rows() as u64;
    let mut second = vec![None; n];
    for word in &oracle.seconds {
        second[word.row as usize] = Some(*word);
    }
    let (mut ram, lowest, mut registers) = initial(program, inputs);
    let mut cursor = 0;
    let mut next = 0;
    let mut words = 0_u64;
    let mut previous = None;
    let mut windows = 0;
    // The first source row starting at or past `row`, or `n` past the end.
    let first = |row: u64| starts.partition_point(|&start| start < row).min(n);
    let result = stream_config(native, program, inputs, config, |window| {
        let header = window.header;
        assert!(header.expanded);
        assert_eq!(
            (header.first_row, header.chunk_rows, header.first_chunk),
            (cursor, chunk, cursor / chunk)
        );
        assert_eq!(header.log_base, words);
        if let Some(last) = previous.take() {
            assert_eq!(window.boundary(0), Some(last));
        }
        let nominal = ((header.first_chunk + config.window_chunks() as u64) * chunk).min(limit);
        let end = first(nominal);
        let mut boundary = |target: usize,
                            next: &mut usize,
                            words: &mut u64,
                            log: &mut Vec<u64>|
         -> RegisterBoundary {
            while *next < target {
                let row = &rows[*next];
                if !matches!(row.ram_access(), RamAccess::NoOp) {
                    log.push(row.ram_pre_value());
                    *words += 1;
                    ram[((row.ram_address() - lowest) / 8) as usize] = row.ram_post_value();
                }
                if let Some(word) = second[*next] {
                    log.push(word.pre_value);
                    *words += 1;
                    ram[((row.ram_address() + 8 - lowest) / 8) as usize] = word.post_value;
                }
                if let Some(write) = row.registers().rd {
                    registers[write.register as usize] = write.post_value;
                }
                *next += 1;
            }
            RegisterBoundary {
                registers: registers[1..].try_into().unwrap(),
                pc: rows
                    .get(target)
                    .map_or(rows[n - 1].next_pc(), |row| row.pc()),
                ram_zero: ram[0],
                memory_count: *words,
                row: Some(starts[target]),
            }
        };
        let mut log = Vec::new();
        let mut lanes = 0;
        loop {
            let grid = (header.first_chunk + lanes) * chunk;
            let start = first(grid);
            if grid >= nominal || start >= end {
                break;
            }
            let expected = boundary(start, &mut next, &mut words, &mut log);
            assert_eq!(
                window.boundary(lanes as usize),
                Some(expected),
                "lane {lanes}"
            );
            assert!(starts[start] - grid <= MAX_OVERSHOOT);
            lanes += 1;
        }
        assert_eq!(header.chunks, lanes);
        let last = boundary(end, &mut next, &mut words, &mut log);
        assert!(last.row.unwrap() <= limit, "window passes the row limit");
        assert_eq!(header.rows, last.row.unwrap() - cursor);
        assert_eq!(window.boundary(lanes as usize), Some(last.clone()));
        assert_eq!(window.old_words().collect::<Vec<_>>(), log);
        assert_eq!(header.log_count, log.len() as u64);
        cursor = last.row.unwrap();
        previous = Some(last);
        windows += 1;
    });
    let output = result?;
    assert_eq!(cursor, total);
    assert_eq!(output.trace.rows, total);
    assert_eq!(output.trace.windows, windows);
    assert_eq!(output.trace.memory_instructions, words);
    assert_eq!(output.trace.final_ram, ram);
    assert_eq!(output.dimensions, oracle.output.dimensions);
    assert_eq!(output.device, oracle.output.device);
    assert_eq!(output.advice_tape, oracle.output.advice_tape);
    Ok(output)
}

/// The expanded translation's execute and emit entry points against the
/// misaligned source tracer.
fn check_source(native: &TranspiledProgram, program: &BinaryJoltProgram, inputs: &TraceInputs) {
    let expected = &oracle_source(program, inputs);
    compare_metadata(&native.execute(program, inputs.clone()).unwrap(), expected);
    let mut window = vec![MaybeUninit::uninit(); expected.trace.len()];
    poison_rows(&mut window);
    let emitted = native
        .emit_into(program, inputs.clone(), &mut window)
        .unwrap();
    compare_metadata(&emitted, expected);
    compare_rows(&initialized_rows(&window, emitted.trace), &expected.trace);
}

fn oracle_source(
    program: &BinaryJoltProgram,
    inputs: &TraceInputs,
) -> TraceOutput<Vec<SourceTraceRow>> {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| {
        SourceTracerBackend::default()
            .with_misaligned_accesses(true)
            .trace(program, inputs.clone())
    })
    .unwrap()
}

fn compile(program: &BinaryJoltProgram) -> TranspiledProgram {
    TranspiledProgram::compile_with(program, DecodeMode::Strict, Some(ZICCLSM)).unwrap()
}

/// Every width at every offset, in fast RAM near the heap top and through the
/// callback in the output region, with loads into x0, byte accesses and a
/// changing stored value.
fn mixed(iterations: u64) -> Fixture {
    let mut f = Fixture::new();
    let layout = f.layout();
    f.address(31, layout.heap_end - 40);
    f.address(30, layout.output_start + 3);
    f.address(7, 0x7654_3211);
    f.address(3, iterations);
    f.words.push(addi(2, 0, 0));
    let top = f.words.len();
    f.words.extend([
        add(5, 31, 2),
        add(4, 30, 2),
        load(LH, 6, 5, 1),
        load(LHU, 8, 5, 7),
        load(LW, 9, 5, 5),
        load(LWU, 10, 5, 6),
        load(LD, 11, 5, 3),
        load(LH, 0, 5, 7),
        load(LW, 0, 5, 6),
        load(LD, 0, 5, 1),
        load(LHU, 0, 5, 3),
        load(LWU, 0, 5, 5),
        store(SH, 5, 11, 7),
        store(SW, 5, 9, 6),
        store(SD, 5, 7, 3),
        store(SB, 5, 6, 9),
        load(LB, 12, 5, 2),
        load(LBU, 13, 5, 8),
        store(SD, 4, 11, 5),
        load(LD, 14, 4, 2),
        store(SW, 4, 7, 7),
        load(LH, 15, 4, 3),
        load(LHU, 16, 4, 5),
        load(LWU, 17, 4, 6),
        load(LW, 0, 4, 7),
        add(7, 7, 11),
        addi(7, 7, 0x35),
        addi(2, 2, 1),
        immediate(0x13, 7, 2, 2, 15),
        addi(3, 3, -1),
    ]);
    let back = (top as i64 - f.words.len() as i64) * INSTRUCTION_BYTES as i64;
    f.words.extend([branch(1, 3, 0, back as i32), HALT]);
    f
}

#[test]
fn zicclsm_straddle_rows_equal_canonical_chain_lengths() {
    let mut f = Fixture::new();
    f.address(5, f.layout().heap_end - 0x100);
    f.address(6, 0x1234_5679);
    // (instruction, store, x0, width, canonical extra rows)
    let forms = [
        (load(LH, 6, 5, 7), false, false, 2, 7),
        (load(LHU, 6, 5, 7), false, false, 2, 7),
        (load(LW, 6, 5, 5), false, false, 4, 13),
        (load(LWU, 6, 5, 6), false, false, 4, 13),
        (load(LD, 6, 5, 1), false, false, 8, 12),
        (load(LH, 0, 5, 7), false, true, 2, 4),
        (load(LHU, 0, 5, 7), false, true, 2, 4),
        (load(LW, 0, 5, 5), false, true, 4, 4),
        (load(LWU, 0, 5, 7), false, true, 4, 4),
        (load(LD, 0, 5, 3), false, true, 8, 4),
        (store(SH, 5, 6, 7), true, false, 2, 7),
        (store(SW, 5, 6, 6), true, false, 4, 11),
        (store(SD, 5, 6, 1), true, false, 8, 19),
    ];
    let first = f.words.len();
    f.words.extend(forms.iter().map(|form| form.0));
    f.words.push(HALT);
    let program = f.program();
    let truth = oracle(&program, &f.inputs);
    let config = expanded(&f.inputs, 1024, 1024, 1);
    check_log(&compile(&program), &program, &f.inputs, &truth, config).unwrap();
    assert_eq!(truth.seconds.len(), forms.len());
    for (offset, &(_, store, x0, width, canonical)) in forms.iter().enumerate() {
        let row = first + offset;
        assert_eq!(truth.seconds[offset].row, row as u64);
        let body = truth.starts[row + 1] - truth.starts[row] - 1;
        assert_eq!(body, canonical, "form {offset}");
        assert_eq!(u64::from(ZICCLSM.rows(store, x0, width)), canonical);
    }
    assert_eq!(forms.iter().map(|form| form.4).max(), Some(MAX_OVERSHOOT));
}

#[test]
fn zicclsm_logs_match_expanded_rows_and_second_words() {
    let f = mixed(150);
    let program = f.program();
    let truth = oracle(&program, &f.inputs);
    assert!(truth.seconds.len() > 500);
    let native = compile(&program);
    assert_eq!(native.straddles(), Some(ZICCLSM));
    check_source(&native, &program, &f.inputs);
    let rows = (truth.starts[truth.output.trace.len()] as usize).next_power_of_two();
    for (chunk, chunks) in [
        (1024, 1),
        (1024, 2),
        (2048, 1),
        (2048, 3),
        (2057, 1),
        (2057, 2),
    ] {
        let output = check_log(
            &native,
            &program,
            &f.inputs,
            &truth,
            expanded(&f.inputs, rows, chunk, chunks),
        )
        .unwrap();
        assert!(output.trace.windows > 1, "chunk {chunk} x {chunks}");
    }
    // The RV64I translation refuses the first misaligned access, and each
    // translation refuses the other's log version.
    let rv64i = TranspiledProgram::compile(&program, DecodeMode::Strict).unwrap();
    assert!(matches!(
        stream_config(
            &rv64i,
            &program,
            &f.inputs,
            expanded(&f.inputs, rows, 1024, 1),
            |_| {}
        ),
        Err(TranspileError::TraceLog(_))
    ));
    assert!(matches!(
        stream_config(
            &native,
            &program,
            &f.inputs,
            TraceLogConfig::with_geometry(rows, ram_words(&f.inputs), 1024, 1).unwrap(),
            |_| {}
        ),
        Err(TranspileError::TraceLog(_))
    ));
}

/// Each canonical straddle form once, at `x31 + offset` with `x31` aligned:
/// (name, instruction, canonical extra rows). Every x0 load shares the
/// shortest body.
fn sweep_forms() -> [(&'static str, u32, u64); 13] {
    [
        ("LH", load(LH, 6, 31, 7), 7),
        ("LHU", load(LHU, 6, 31, 7), 7),
        ("LW", load(LW, 6, 31, 5), 13),
        ("LWU", load(LWU, 6, 31, 6), 13),
        ("LD", load(LD, 6, 31, 1), 12),
        ("LH x0", load(LH, 0, 31, 7), 4),
        ("LHU x0", load(LHU, 0, 31, 7), 4),
        ("LW x0", load(LW, 0, 31, 5), 4),
        ("LWU x0", load(LWU, 0, 31, 6), 4),
        ("LD x0", load(LD, 0, 31, 3), 4),
        ("SH", store(SH, 31, 7, 7), 7),
        ("SW", store(SW, 31, 7, 6), 11),
        ("SD", store(SD, 31, 7, 1), 19),
    ]
}

/// The two swept bases: native fast RAM, and the output region, which the
/// trace log reaches only through the callback. Both are word aligned.
fn sweep_bases() -> [(&'static str, u64); 2] {
    let mut f = Fixture::new();
    f.inputs.memory_config.max_input_size = 24;
    let layout = f.layout();
    let output = (layout.output_start + 0x100) & !7;
    assert!(output >= layout.output_start && output + 16 <= layout.output_end);
    [("native", layout.heap_end - 0x200), ("callback", output)]
}

/// Old words of the two swept words: distinct and nonzero in every byte, so a
/// swapped or misplaced second word changes the log.
const SWEPT: [u64; 2] = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];

/// The straddle at `base` after a counted loop, and the rows that precede the
/// loop's first count: `lead + parity + 2*count` rows precede the straddle.
fn sweep(base: u64, straddle: u32, post_loop: bool) -> (Fixture, u64) {
    let mut f = Fixture::new();
    f.inputs.memory_config.max_input_size = 24;
    let layout = f.layout();
    for (index, word) in SWEPT.into_iter().enumerate() {
        f.address(26, word >> 32);
        f.words.push(immediate(0x13, 1, 26, 26, 32));
        f.address(25, word & 0xffff_ffff);
        f.words.push(add(26, 26, 25));
        f.address(31, base);
        f.words.push(store(SD, 31, 26, 8 * index as i32));
    }
    f.address(7, 0x0123_4567);
    f.address(28, layout.input_start);
    // Three input loads and the parity branch precede the optional skip.
    let lead = f.words.len() as u64 + 4;
    f.words.extend([
        load(LD, 3, 28, 0),
        load(LD, 29, 28, 8),
        load(LD, 27, 28, 16),
        branch(0, 29, 0, 8),
        addi(0, 0, 0),
        addi(3, 3, -1),
        branch(1, 3, 0, -4),
        straddle,
    ]);
    if post_loop {
        f.words
            .extend([addi(3, 27, 0), addi(3, 3, -1), branch(1, 3, 0, -4)]);
    }
    f.words.push(HALT);
    (f, lead)
}

fn sweep_inputs(f: &Fixture, lead: u64, start: u64, post: u64) -> TraceInputs {
    let parity = (start - lead) % 2;
    let count = (start - lead - parity) / 2;
    assert!(count >= 1);
    let mut inputs = f.inputs.clone();
    inputs.inputs = [count, parity, post]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    inputs
}

/// Every canonical form, native and through the callback, at every chunk edge
/// and window edge, at C = 1024, 2048 and the non-power-of-two 2057: a
/// straddle that ends on the edge, one starting on it, and each overshoot
/// between.
#[test]
fn zicclsm_straddles_at_every_chunk_and_window_overshoot() {
    for (path, base) in sweep_bases() {
        for (name, straddle, extra) in sweep_forms() {
            let (f, lead) = sweep(base, straddle, true);
            let program = f.program();
            let native = compile(&program);
            for (chunk, chunks) in [(1024, 2), (2048, 2), (2057, 2)] {
                for edge in [chunk as u64, 2 * chunk as u64] {
                    for start in edge - extra - 1..=edge {
                        let inputs = sweep_inputs(&f, lead, start, 30);
                        let truth = oracle(&program, &inputs);
                        let row = start as usize;
                        assert_eq!(truth.starts[row..row + 2], [start, start + extra + 1]);
                        let second = truth.seconds.last().unwrap();
                        assert_eq!((second.row, second.pre_value), (start, SWEPT[1]));
                        let config = expanded(&inputs, 8192, chunk, chunks);
                        check_log(&native, &program, &inputs, &truth, config).unwrap_or_else(|e| {
                            panic!("{path} {name} chunk {chunk} edge {edge} start {start}: {e:?}")
                        });
                    }
                }
            }
        }
    }
}

/// Every canonical form, native and through the callback, at the final row
/// limit: the straddle and its body end the run `extra + 1` rows past the
/// straddle's start, and the halt after them adds no row.
#[test]
fn zicclsm_row_limit_refuses_overshoot_before_publishing() {
    let limit = 4096;
    for (path, base) in sweep_bases() {
        for (name, straddle, extra) in sweep_forms() {
            let (f, lead) = sweep(base, straddle, false);
            let program = f.program();
            let native = compile(&program);
            for (chunk, chunks) in [(1024, 2), (2048, 1), (2057, 1)] {
                for start in limit - extra - 3..=limit {
                    let inputs = sweep_inputs(&f, lead, start, 0);
                    let truth = oracle(&program, &inputs);
                    let config = expanded(&inputs, limit as usize, chunk, chunks);
                    let result = check_log(&native, &program, &inputs, &truth, config);
                    if start + extra < limit {
                        result.unwrap();
                    } else {
                        assert!(
                            matches!(result, Err(TranspileError::RowLimit(4096))),
                            "{path} {name} chunk {chunk} start {start}"
                        );
                    }
                }
            }
        }
    }
}

/// Native and callback paths agree on both words, RAM-zero tracking, bounds
/// and refusals: each straddle is checked against the source tracer through
/// every entry point, where execute and emit always take the callback.
#[test]
fn zicclsm_native_and_callback_straddles_agree_at_region_edges() {
    let layout = Fixture::new().layout();
    let canary = layout.stack_end;
    let forms = [
        (load(LH, 6, 5, 0), 2),
        (load(LHU, 6, 5, 0), 2),
        (load(LW, 6, 5, 0), 4),
        (load(LWU, 6, 5, 0), 4),
        (load(LD, 6, 5, 0), 8),
        (load(LH, 0, 5, 0), 2),
        (load(LHU, 0, 5, 0), 2),
        (load(LW, 0, 5, 0), 4),
        (load(LWU, 0, 5, 0), 4),
        (load(LD, 0, 5, 0), 8),
        (store(SH, 5, 7, 0), 2),
        (store(SW, 5, 7, 0), 4),
        (store(SD, 5, 7, 0), 8),
    ];
    let mut admitted = 0;
    let mut refused = 0;
    for (word, width) in forms {
        let store = word & 0x7f == 0x23;
        // (first byte, admitted when known) for a straddle across each region
        // edge, with `low` bytes before the word boundary.
        let mut cases = Vec::new();
        for low in 1..width {
            // The heap top: the second word is the highest word touched.
            cases.push((layout.heap_end - 8 - low, Some(true)));
            // Into the canary from below, and out of it from inside.
            let canary_store = store.then_some(false);
            cases.push((canary - low, canary_store));
            cases.push((canary + STACK_CANARY_SIZE - low, canary_store));
            // The lowest word, the outputs into the I/O gap and the gap's first
            // two words, through the callback.
            cases.push((layout.get_lowest_address() + 8 - low, None));
            cases.push((layout.io_end - low, Some(true)));
            cases.push((layout.io_end + 8 - low, Some(true)));
            cases.push((layout.output_start + 8 - low, Some(true)));
        }
        for (address, admits) in cases {
            let mut f = Fixture::new();
            f.address(5, address);
            f.address(7, 0x89ab_cdef);
            f.words.push(word);
            f.words.push(HALT);
            let program = f.program();
            let native = compile(&program);
            let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let source = pool.install(|| {
                SourceTracerBackend::default()
                    .with_misaligned_accesses(true)
                    .trace(&program, f.inputs.clone())
            });
            match source {
                Ok(_) => {
                    assert_ne!(admits, Some(false), "{address:#x} {word:#x}");
                    admitted += 1;
                    check_source(&native, &program, &f.inputs);
                    let truth = oracle(&program, &f.inputs);
                    let config = expanded(&f.inputs, 1024, 1024, 1);
                    check_log(&native, &program, &f.inputs, &truth, config).unwrap();
                }
                Err(SourceExecutionError::Source(expected)) => {
                    assert_ne!(admits, Some(true), "{address:#x} {word:#x}: {expected:?}");
                    refused += 1;
                    let config = expanded(&f.inputs, 1024, 1024, 1);
                    for result in [
                        native.execute(&program, f.inputs.clone()).map(|_| ()),
                        stream_config(&native, &program, &f.inputs, config, |_| {}).map(|_| ()),
                    ] {
                        let Err(TranspileError::Trace(SourceExecutionError::Source(actual))) =
                            result
                        else {
                            panic!("{address:#x} {word:#x}: no canonical refusal");
                        };
                        assert_eq!(actual, expected);
                    }
                }
                Err(error) => panic!("{error:?}"),
            }
        }
    }
    assert!(admitted > 0 && refused > 0);

    let mut f = Fixture::new();
    f.address(5, ENTRY - 1);
    f.words
        .extend([addi(7, 0, 0x271), store(SH, 5, 7, 0), HALT]);
    let mut elf = build_elf64(&f.words, &[], StrtabOrder::GnuLd);
    // Start .text in the second RAM word so both bytes of the store are writable.
    let entry = (ENTRY + 8).to_le_bytes();
    let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    elf[24..32].copy_from_slice(&entry);
    elf[shoff + 80..shoff + 88].copy_from_slice(&entry);
    let program =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, Configuration::RV64I.source_profile());
    let native = compile(&program);
    check_source(&native, &program, &f.inputs);
    let truth = oracle(&program, &f.inputs);
    assert_eq!(
        truth.seconds,
        [SecondWord {
            row: 5,
            pre_value: 0,
            post_value: 2,
        }]
    );
    let config = expanded(&f.inputs, 1024, 1024, 1);
    let output = check_log(&native, &program, &f.inputs, &truth, config).unwrap();
    let gap_word = ((ENTRY - 8 - layout.get_lowest_address()) / 8) as usize;
    assert_eq!(
        output.trace.final_ram[gap_word..=gap_word + 1],
        [0x71 << 56, 2]
    );
}

#[test]
fn zicclsm_trace_log_checks_byte_and_straddling_stores_into_endpoint_padding() {
    // The final HALT is at +24, leaving +28 through +31 in its word.
    for (funct3, address) in [(SB, ENTRY + 28), (SW, ENTRY + 30)] {
        let mut f = Fixture::new();
        f.address(5, address);
        f.words.push(addi(7, 0, 17));
        let pc = f.pc();
        f.words.extend([store(funct3, 5, 7, 0), HALT]);
        let program = f.program();
        let expected = SourceTraceError::StoreToProgramText { pc, address };
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let source = pool.install(|| {
            SourceTracerBackend::default()
                .with_misaligned_accesses(true)
                .trace(&program, f.inputs.clone())
        });
        assert!(matches!(source, Err(SourceExecutionError::Source(actual)) if actual == expected));
        let config = expanded(&f.inputs, 1024, 1024, 1);
        let result = stream_config(&compile(&program), &program, &f.inputs, config, |_| {});
        assert!(matches!(
            result,
            Err(TranspileError::Trace(SourceExecutionError::Source(actual))) if actual == expected
        ));
    }
}

#[test]
fn zicclsm_counts_and_version_2_transport_are_checked() {
    let program = mixed(1).program();
    for bad in [
        StraddleRows {
            load: [1, 7, 13, 12],
            ..ZICCLSM
        },
        StraddleRows {
            store: [0, 7, 11, 20],
            ..ZICCLSM
        },
        StraddleRows {
            load_x0: [0, 0, 4, 4],
            ..ZICCLSM
        },
    ] {
        assert!(matches!(
            TranspiledProgram::compile_with(&program, DecodeMode::Strict, Some(bad)),
            Err(TranspileError::TraceLog("straddle row counts"))
        ));
    }
    // 2048 lanes of 2048 rows, two old words per row and one lookahead.
    let config = TraceLogConfig::with_expanded_geometry(1 << 23, 1 << 20, 2048, 2048).unwrap();
    assert_eq!(
        config.slot_bytes(),
        64 + 2049 * 280 + (2 * (2048 * 2048 + 19) + 1) * 8
    );
    assert!(config.is_expanded() && config.transport_capacity() <= 288 << 20);
    // The device arena check: two slots, three 32 MiB staging slabs and 4 MiB
    // of program and proof staging fit the 256 MiB pinned arena.
    assert!(2 * config.slot_bytes() + 3 * (32 << 20) + (4 << 20) <= 256 << 20);
    assert!(TraceLogConfig::with_expanded_geometry(1 << 23, 1 << 20, 2057, 4).is_ok());
    assert!(TraceLogConfig::with_geometry(1 << 23, 1 << 20, 2057, 4).is_err());
    assert!(TraceLogConfig::with_expanded_geometry(1 << 23, 1 << 20, 1023, 4).is_err());

    // One 2057-row lane whose start overshoots its grid point by 3 rows.
    let boundary = |row, memory_count| RegisterBoundary {
        registers: [5; 31],
        pc: ENTRY,
        ram_zero: 0,
        memory_count,
        row: Some(row),
    };
    let header = WindowHeader {
        expanded: true,
        first_row: 2057 + 3,
        rows: 2057 + 10,
        chunk_rows: 2057,
        first_chunk: 1,
        chunks: 1,
        log_base: 4,
        log_count: 2,
    };
    let encoded = header.encode();
    assert_eq!(&encoded[..8], &[2, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(WindowHeader::decode(&encoded).unwrap(), header);
    let window = |header: WindowHeader, rows: &[u64], counts: &[u64]| {
        let mut boundaries = Vec::new();
        for (&row, &count) in rows.iter().zip(counts) {
            let bytes = boundary(row, count).encode();
            assert_eq!(bytes.len(), 280);
            assert_eq!(&bytes[272..], &row.to_le_bytes());
            boundaries.extend(bytes);
        }
        let mut values = vec![0x55; 16];
        values.extend([0; 8]);
        let encoded = header.encode();
        TraceLogWindow::decode(&encoded, &boundaries, &values)
            .map(|window| window.boundary(rows.len() - 1).unwrap())
            .map_err(|error| format!("{error:?}"))
    };
    let end = 2057 * 2 + 13;
    assert_eq!(
        window(header, &[2060, end], &[4, 6]).unwrap(),
        boundary(end, 6)
    );
    // A first row off the header, a final row off its rows and a terminal log
    // offset off its count are refused, as are starts past the overshoot bound.
    assert!(window(header, &[2061, end], &[4, 6]).is_err());
    assert!(window(header, &[2060, end + 1], &[4, 6]).is_err());
    assert!(window(header, &[2060, end], &[4, 7]).is_err());
    for (first_row, rows) in [(2057 + 20, 2057), (2056, 2057 + 11), (2060, 2057 + 20 - 2)] {
        let bad = WindowHeader {
            first_row,
            rows,
            ..header
        };
        assert!(
            WindowHeader::decode(&bad.encode()).is_err(),
            "{first_row} {rows}"
        );
    }
    // The window may not end before its last lane starts.
    let short = WindowHeader {
        rows: 1,
        log_count: 1,
        ..header
    };
    assert!(WindowHeader::decode(&short.encode()).is_ok());
    let two_words = WindowHeader {
        log_base: short.first_row + 1,
        log_count: 2,
        ..short
    };
    assert!(window(
        two_words,
        &[two_words.first_row, two_words.first_row + 1],
        &[two_words.log_base, two_words.log_base + 2],
    )
    .is_ok());
    let early = WindowHeader { chunks: 2, ..short };
    assert!(WindowHeader::decode(&early.encode()).is_err());
    // A second lane may start at most 19 rows past its grid point, 2 * 2057.
    let two = WindowHeader {
        chunks: 2,
        rows: 6175 - 2060,
        ..header
    };
    for (lane, admitted) in [
        (4114, true),
        (4114 + 19, true),
        (4114 + 20, false),
        (4113, false),
    ] {
        assert_eq!(
            window(two, &[2060, lane, 6175], &[4, 5, 6]).is_ok(),
            admitted,
            "lane at {lane}"
        );
    }
}

/// For every access wider than a byte, the expanded trace-log text is the
/// RV64I text with two edits: the miss calls the out-of-line `jolt_miss` (a
/// straddle returns from it as a refusal does and `finish` completes it), and
/// the `stop` and dispatch budget tests read `>=` where RV64I's read `==`. No
/// expanded state appears on the hot path.
#[test]
#[expect(clippy::format_push_string)]
fn zicclsm_wide_access_hot_text_is_the_rv64i_text() {
    let mut f = Fixture::new();
    let base = f.layout().heap_end - 64;
    f.address(5, base);
    f.words.extend([
        load(LD, 6, 5, 8),
        store(SD, 5, 6, 16),
        load(LW, 7, 5, 4),
        store(SW, 5, 7, 12),
        load(LH, 8, 5, 2),
        store(SH, 5, 8, 6),
        load(LHU, 9, 5, 10),
        load(LWU, 10, 5, 20),
        load(LD, 0, 5, 24),
        HALT,
    ]);
    let program = f.program();
    let (instructions, _, _, entry) =
        crate::decode_with_mode(program.elf_bytes(), &program.profile(), DecodeMode::Strict)
            .unwrap();
    let rv64i = super::super::generate::generate(&instructions, entry, None, None, None)
        .unwrap()
        .text;
    let zicclsm =
        super::super::generate::generate(&instructions, entry, Some(&ZICCLSM), None, None)
            .unwrap()
            .text;
    // The trace-log function from its TICK definition to its `tick` block.
    let hot = |text: &str| -> String {
        let function = &text[text.find("int jolt_trace_log(").unwrap()..];
        let start = function.find("#define TICK").unwrap();
        function[start..start + function[start..].find("\ntick:").unwrap()].to_owned()
    };
    // Site words: the low 32 bits are the instruction index.
    let call = "jolt_miss(f,ctx,memory,UINT64_C(";
    let mut actual = String::new();
    let mut rest = hot(&zicclsm);
    while let Some(at) = rest.find(call) {
        let (before, after) = rest.split_at(at + call.len());
        let digits = after.find(')').unwrap();
        let site: u64 = after[..digits].parse().unwrap();
        actual.push_str(before);
        actual.push_str(&format!("SITE{}", site & 0xffff_ffff));
        rest = after[digits..].to_owned();
    }
    actual.push_str(&rest);
    // The RV64I text with the expanded `>=` tests.
    let rv64i_hot = hot(&rv64i)
        .replacen("count==stop", "count>=stop", 1)
        .replacen(
            "dispatch: if(count==budget)",
            "dispatch: if(count>=budget)",
            1,
        );
    let mut expected = String::new();
    let mut sites = 0;
    let rv64i_call = "}else{m=(Mem){0};if(memory(ctx,";
    for line in rv64i_hot.split_inclusive('\n') {
        let Some(at) = line.find(rv64i_call) else {
            expected.push_str(line);
            continue;
        };
        let index = &line[at + rv64i_call.len()..];
        let index = &index[..index.find(',').unwrap()];
        let miss = format!("}}else{{m=(Mem){{0}};if(memory(ctx,{index},a,b,&m))RETURN(4);}}");
        let cold = format!(
            "}}else{{if(jolt_miss(f,ctx,memory,UINT64_C(SITE{index}),a,b,ea,&m))RETURN(4);}}"
        );
        expected.push_str(&line.replacen(&miss, &cold, 1));
        sites += 1;
    }
    assert_eq!(sites, 9);
    assert_eq!(actual, expected);
    let rv64i_text = hot(&rv64i);
    for state in [";st=", "(st", "!st", "added", "row_base"] {
        assert!(!actual.contains(state), "{state} on the hot path");
        assert!(!rv64i_text.contains(state));
    }
    // Only the out-of-line miss touches f->added.
    assert_eq!(zicclsm.matches("f->added+=").count(), 1);
    assert!(zicclsm.contains("static __attribute__((cold,noinline)) int jolt_miss("));
}
