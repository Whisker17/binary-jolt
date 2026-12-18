use super::super::{
    batch::{EventBatch, EventBatchShape},
    Geometry, Launch,
};
use super::keccak::{metadata, run};
use binary_jolt_arith::decode::CrossingControl;
use binary_jolt_arith::straddle::{kind_code, Family, StraddleCycle};
use binary_jolt_arith::{Addon, BitsBuilder, Bytecode, Configuration, CycleFacts, Layout};
use binary_jolt_isa::{decode_instruction, SecondWord, SourceTraceRow};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::test_programs::{asm, interp::Machine};
use binary_jolt_trace::adapt_with_second_words;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_riscv::{
    RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite, JOLT_SUCCESS_WORD,
};
const BASE: u64 = 0x1000;

fn configuration() -> Configuration {
    Configuration::RV64I.with(Addon::Zicclsm)
}

/// RAM words whose sixteen bytes in any two adjacent words are distinct.
fn ram_word(index: u64) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|byte| {
        (0x11 + 8 * (index % 28) + byte as u64) as u8
    }))
}

pub(in crate::device) struct Expected {
    final_ram: Vec<u64>,
    pub(in crate::device) replay: Vec<u64>,
    digits: Vec<u64>,
    pub(in crate::device) bits: Vec<u64>,
}

pub(in crate::device) struct ZCase {
    raw: Vec<u32>,
    pub(in crate::device) layout: Layout,
    pub(in crate::device) bytecode: Bytecode,
    registers: [u64; 32],
    ram: Vec<(u64, u64)>,
    n: usize,
    pub(in crate::device) facts: Vec<CycleFacts>,
    straddles: Vec<StraddleCycle>,
    bounds: Vec<[u64; 35]>,
}

impl ZCase {
    /// Runs `raw` from `BASE` until it reaches `jolt.success`, one source row per
    /// step, on an interpreter with `2^machine_kr` RAM words, and adapts the
    /// rows under a layout of `2^kr` words. Chunks of `c` rows start at each
    /// multiple of `c`.
    fn new(
        raw: Vec<u32>,
        registers: [u64; 32],
        lowest: u64,
        kr: usize,
        machine_kr: u8,
        c: usize,
    ) -> Self {
        let layout = Layout::new_with_configuration(11, kr, lowest, configuration()).unwrap();
        let program: Vec<_> = raw
            .iter()
            .enumerate()
            .map(|(i, &word)| (BASE + 4 * i as u64, word))
            .collect();
        let sources: Vec<_> = program
            .iter()
            .map(|&(pc, w)| {
                decode_instruction(w, pc, false, &configuration().source_profile()).unwrap()
            })
            .collect();
        let bytecode = Bytecode::preprocess(&sources, &layout).unwrap();
        let ram: Vec<_> = (0..8).map(|i| (i, ram_word(i))).collect();
        let mut machine = Machine::new(&program, BASE, lowest, machine_kr, 256)
            .unwrap()
            .with_misaligned_accesses();
        for (i, &v) in registers.iter().enumerate().skip(1) {
            machine.set_register(i as u8, v).unwrap();
        }
        for &(index, word) in &ram {
            machine.set_ram_word(index, word).unwrap();
        }
        let mut rows = Vec::new();
        let mut second_words = Vec::new();
        let mut bounds = Vec::new();
        loop {
            let pc = machine.pc();
            let index = ((pc - BASE) / 4) as usize;
            let done = raw[index] == JOLT_SUCCESS_WORD;
            if rows.len().is_multiple_of(c) || done {
                let mut boundary = [0; 35];
                boundary[..31].copy_from_slice(&machine.registers()[1..]);
                boundary[31] = pc;
                boundary[32] = machine.ram_word(0).unwrap();
                boundary[34] = rows.len() as u64;
                bounds.push(boundary);
            }
            if done {
                break;
            }
            let before = *machine.registers();
            let row = &bytecode.decoded_rows()[index];
            let store = row.variant.unwrap().is_store();
            let (record, straddle) = machine.step_with_straddle().unwrap();
            let after = *machine.registers();
            let access = record.access.map_or(RamAccess::NoOp, |access| {
                if let Some(second) = straddle {
                    second_words.push(SecondWord {
                        row: rows.len() as u64,
                        pre_value: second.before,
                        post_value: second.after,
                    });
                }
                let address = lowest + 8 * access.word_index;
                if access.is_store {
                    RamAccess::Write(RamWrite {
                        address,
                        pre_value: access.word_before,
                        post_value: access.word_after,
                    })
                } else {
                    RamAccess::Read(RamRead {
                        address,
                        value: access.word_before,
                    })
                }
            });
            let read = |register: u8| RegisterRead {
                register,
                value: before[usize::from(register)],
            };
            let rd = usize::from(row.rd);
            rows.push(SourceTraceRow::new(
                index as u32,
                pc,
                record.next_pc,
                RegisterState {
                    rs1: Some(read(row.rs1)),
                    rs2: Some(read(row.rs2)),
                    rd: Some(RegisterWrite {
                        register: row.rd,
                        pre_value: before[rd],
                        post_value: if store { before[rd] } else { after[rd] },
                    }),
                },
                access,
            ));
        }
        let memory = MemoryLayout::try_new(&MemoryConfig {
            program_size: Some(0),
            ..MemoryConfig::default()
        })
        .unwrap();
        let execution =
            adapt_with_second_words(&bytecode, &ram, &memory, BASE, &rows, &second_words).unwrap();
        let n = rows.len();
        assert_eq!(execution.slow_path_cycles, 0);
        assert_eq!(execution.straddles.len(), second_words.len());
        assert_eq!(execution.facts.len(), n.max(2).next_power_of_two());
        Self {
            raw,
            layout,
            bytecode,
            registers,
            ram,
            n,
            facts: execution.facts,
            straddles: execution.straddles,
            bounds,
        }
    }

    pub(in crate::device) fn t(&self) -> usize {
        self.facts.len()
    }

    /// The host route over the adapted facts: registers and RAM replayed from
    /// the initial state, the RAM word an access names or word zero otherwise.
    pub(in crate::device) fn expected(&self) -> Expected {
        let t = self.t();
        let builder = BitsBuilder::new(&self.layout, &self.bytecode).unwrap();
        let trace = TraceLayout::new(&self.layout);
        let packer = trace.fields().packed::<u64>().unwrap().packer();
        let mut x = self.registers;
        x[0] = 0;
        let mut ram = vec![0_u64; 1 << self.layout.log_K_ram()];
        for &(index, word) in &self.ram {
            ram[index as usize] = word;
        }
        let mut replay = vec![0_u64; 6 * t];
        let mut digits = Vec::new();
        let mut bits = Vec::new();
        let mut straddles = self.straddles.iter().peekable();
        for (i, fact) in self.facts.iter().enumerate() {
            let row = &self.bytecode.rows()[fact.bytecode_index as usize];
            let variant = row.variant.unwrap();
            let (sheet, parts) = builder.bits_row_with_parts(fact, 0).unwrap();
            let operands = variant.operands();
            let (rs1, rs2, rd) = (
                usize::from(row.rs1),
                usize::from(row.rs2),
                usize::from(row.rd),
            );
            for (present, state, fact) in [
                (operands.rs1, x[rs1], fact.rs1_value),
                (operands.rs2, x[rs2], fact.rs2_value),
                (operands.rd, x[rd], fact.rd_pre_value),
            ] {
                assert!(!present || state == fact, "row {i}: replayed operand");
            }
            let index = if variant.access().is_some() {
                fact.ram_word_index as usize
            } else {
                0
            };
            let inc = fact.increment(variant);
            let words = [x[rs1], x[rs2], x[rd], ram[index], fact.next_pc, inc];
            for (k, &value) in words.iter().enumerate() {
                replay[k * t + i] = value;
            }
            if let Some(event) = straddles.next_if(|event| event.cycle == i) {
                assert_eq!(event.words.pre_words, ram[index..index + 2], "row {i}");
                if let Some(deltas) = &event.words.xor_deltas {
                    assert_eq!(inc, 0, "row {i}: the port owns the store delta");
                    for (word, delta) in ram[index..index + 2].iter_mut().zip(deltas) {
                        *word ^= delta;
                    }
                } else if rd != 0 {
                    x[rd] ^= inc;
                }
            } else if variant.is_store() {
                ram[index] ^= inc;
            } else if rd != 0 {
                x[rd] ^= inc;
            }
            digits.push(
                packer
                    .pack(u64::from(fact.bytecode_index), variant, &parts)
                    .unwrap(),
            );
            bits.extend(sheet);
        }
        assert!(straddles.next().is_none());
        Expected {
            final_ram: ram,
            replay,
            digits,
            bits,
        }
    }
}

fn registers(values: &[(usize, u64)]) -> [u64; 32] {
    let mut result = [0; 32];
    for &(register, value) in values {
        result[register] = value;
    }
    result
}

pub(in crate::device) fn looping(iterations: u64) -> ZCase {
    let raw = vec![
        asm::ld(10, 5, 0),
        asm::sw(5, 6, 2),
        asm::lhu(11, 5, 5),
        asm::sd(5, 7, 9),
        asm::lw(6, 5, 11),
        asm::addi(5, 5, 3),
        asm::addi(9, 9, -1),
        asm::bne(9, 0, -28),
        JOLT_SUCCESS_WORD,
    ];
    let values = registers(&[
        (5, 1),
        (6, 0xf0e1_d2c3_b4a5_9687),
        (7, 0x7869_5a4b_3c2d_1e0f),
        (9, iterations),
        (10, 0x0123_4567_89ab_cdef),
        (11, 0x1111_2222_3333_4444),
    ]);
    ZCase::new(raw, values, 0, 8, 8, 1024)
}

fn fixture(occupied: bool) -> ZCase {
    let mut raw = Vec::new();
    for pos in 1..8 {
        let at = if occupied { pos } else { 0 };
        raw.extend([
            asm::lh(10, 0, at),
            asm::lhu(11, 0, at),
            asm::lw(12, 0, at),
            asm::lwu(13, 0, at),
            asm::ld(14, 0, at),
            asm::lh(0, 0, at),
            asm::lwu(0, 0, at),
            asm::ld(0, 0, at),
            asm::sh(0, 6, at),
            asm::sw(0, 6, at),
            asm::sd(0, 6, at),
            asm::sd(0, 6, at),
        ]);
    }
    raw.resize(128, asm::addi(0, 0, 0));
    raw.push(JOLT_SUCCESS_WORD);
    ZCase::new(raw, registers(&[(6, 0xfedc_ba98_7654_3210)]), 0, 6, 6, 8)
}

fn pair(b: &[u64; 35], e: &[u64; 35]) -> Vec<u64> {
    let mut words = vec![b[34], e[34], b[34], e[34], b[31], e[31], b[32], e[32], 0, 0];
    words.extend_from_slice(&b[..31]);
    words.extend_from_slice(&e[..31]);
    words
}

fn check_events(case: &ZCase) {
    let expected = case.expected();
    let n = case.n;
    let count = case.straddles.len();
    let shape = EventBatchShape::new(8, 2, case.bounds.len() - 1, false).unwrap();
    let mut batch = EventBatch::new(shape);
    for start in (0..case.bounds.len() - 1).step_by(2) {
        let bounds = &case.bounds[start..=start + 2];
        let mut window = pair(&bounds[0], &bounds[2]);
        window.resize(74, 0);
        for (id, bs) in bounds.windows(2).enumerate() {
            window[72 + id] = window.len() as u64;
            let rows = bs[0][34] as usize..bs[1][34] as usize;
            window.extend(pair(&bs[0], &bs[1]));
            let logs = rows
                .clone()
                .filter(|&i| case.bytecode.rows()[i].variant.unwrap().access().is_some())
                .map(|i| expected.replay[3 * n + i])
                .collect::<Vec<_>>();
            window.push(logs.len() as u64);
            window.extend(logs);
            for (ordinal, e) in case
                .straddles
                .iter()
                .enumerate()
                .filter(|(_, e)| rows.contains(&e.cycle))
            {
                window.extend([e.cycle as u64, ordinal as u64, e.words.pre_words[1]]);
            }
        }
        batch.push(bounds[0][34] as usize, 2, &window).unwrap();
    }
    let mut g = Geometry::from_layout(&case.layout, BASE, n as u64).unwrap();
    g.mode |= 1 << 61;
    let mut launch = Launch {
        code: 0,
        payload: 0,
        replay: 0,
        digits: 0,
        bits: 0,
        status: 0,
        first: 0,
        rows: 0,
        c: 0,
        lanes: 0,
        log_base: (count as u64) << 32,
        logs: 0,
        capacity: case.bytecode.rows().len() as u64,
        g,
    };
    let payload = batch.launch(&mut launch).unwrap();
    let mut ram = vec![0; 1 << case.layout.log_K_ram()];
    for &(i, word) in &case.ram {
        ram[i as usize] = word;
    }
    let trace = TraceLayout::new(&case.layout);
    let fields = trace.fields();
    let stores = configuration()
        .variants()
        .enumerate()
        .filter(|&(_, v)| v.is_store())
        .fold(0u64, |m, (i, _)| m | 1 << i);
    let [_, _, replay, digits, bits, _, error, records, image] = run(
        [
            metadata(&case.bytecode, &case.raw),
            payload,
            vec![0; 6 * n],
            vec![0; n],
            vec![0; 4 * n],
            vec![0; shape.status_words()],
            vec![0],
            vec![0; (6 * count).max(1)],
            ram,
        ],
        |[code, payload, replay, digits, bits, status, c, records, ram]| {
            let mut jobs = vec![[
                replay,
                digits,
                ram,
                n as u64,
                (n * TraceLayout::inc_word()) as u64,
                fields.ram_index().shift() as u64,
                fields.ram_index().mask(),
                fields.variant().shift() as u64,
                stores,
                4,
            ]];
            if count > 0 {
                jobs.push([
                    records,
                    0,
                    ram,
                    count as u64,
                    0,
                    0,
                    0,
                    1 << case.layout.log_K_ram(),
                    n as u64,
                    6,
                ]);
            }
            (
                Launch {
                    code,
                    payload,
                    replay,
                    digits,
                    bits,
                    status,
                    c,
                    logs: if count == 0 { 0 } else { records },
                    ..launch
                },
                1,
                jobs,
            )
        },
    );
    assert_eq!(error, [0]);
    assert_eq!(image, expected.final_ram);
    assert_eq!(replay, expected.replay);
    assert_eq!(bits, expected.bits);
    assert_eq!(digits, expected.digits);
    let records = &records[..6 * count];
    let fields = trace.fields().packed::<u64>().unwrap();
    let mut controls = vec![0u64; case.n];
    for (record, event) in records.as_chunks::<6>().0.iter().zip(&case.straddles) {
        let tag = event.cycle as u64
            | (u64::from(kind_code(event.pair.kind).unwrap()) << 32)
            | (u64::from(event.pair.offset) << 40);
        assert_eq!(
            record[..2],
            [
                tag,
                (event.words.first_address - case.layout.lowest_address()) / 8
            ]
        );
        assert_eq!(record[2..4], event.words.pre_words);
        assert_eq!(
            &record[4..],
            event.words.xor_deltas.as_deref().unwrap_or(&[0; 2])
        );
        controls[record[0] as u32 as usize] ^= 1 << CrossingControl::BIT;
    }
    for (i, row) in bits.as_chunks::<4>().0.iter().enumerate() {
        let address = i
            .checked_sub(1)
            .map_or(0, |j| fields.ram_address(digits[j]));
        let ft2 = i.checked_sub(2).map_or(0, |j| {
            let index = fields.read(fields.fields().bytecode_index(), digits[j]);
            case.bytecode.rows()[index as usize].fall_through_pc
        });
        let fact = &case.facts[i];
        assert_eq!((address, ft2), (fact.prev_address, fact.prev_ft2));
        let line = case.bytecode.rows()[case.layout.bytecode_index(row) as usize]
            .variant
            .unwrap()
            .line_for(configuration());
        let pos = case.layout.pos_ra()[0].full(row);
        assert_eq!(
            line.crossing_control.map_or(0, |c| c.evaluate(pos)),
            controls[i]
        );
    }
}

// keep: (c) SK-1 emits a record for each crossing and none for contained accesses.
#[test]
#[cfg_attr(
    feature = "cuda",
    ignore = "requires native CUDA; selected by the native inventory"
)]
fn zicclsm_port_events_match_interpreter() {
    for occupied in [false, true] {
        let case = fixture(occupied);
        assert_eq!(!case.straddles.is_empty(), occupied);
        if occupied {
            for pair in Family::ALL.into_iter().flat_map(Family::pairs) {
                assert!(case.straddles.iter().any(|event| event.pair == *pair));
            }
        }
        check_events(&case);
    }
    const HIGH_RAM: u64 = 0x8000_0000;
    for store in [false, true] {
        let access = |base| {
            if store {
                asm::sd(base, 6, 7)
            } else {
                asm::ld(10, base, 7)
            }
        };
        let case = ZCase::new(
            vec![access(5), access(7), JOLT_SUCCESS_WORD],
            registers(&[(5, HIGH_RAM + 4088), (6, u64::MAX), (7, HIGH_RAM + 8176)]),
            HIGH_RAM,
            10,
            10,
            1,
        );
        assert_eq!(case.straddles.len(), 2);
        for (event, high) in case.straddles.iter().zip([512, 1023]) {
            assert_eq!(event.words.first_address + 8, HIGH_RAM + high * 8);
            assert_eq!(event.words.xor_deltas.is_some(), store);
        }
        check_events(&case);
    }
}

// keep: (e) the replay kernel accepts at most 128 lanes of 1024 rows each.
#[test]
fn event_batch_window_bounds() {
    for (rows, lanes) in [(1, 1), (8, 128), (1024, 128)] {
        assert!(EventBatchShape::new(rows, lanes, 128, false).is_ok());
    }
    for (rows, lanes) in [(0, 1), (1025, 1), (8, 0), (8, 129), (8, 255), (8, 256)] {
        assert!(EventBatchShape::new(rows, lanes, 128, false).is_err());
    }
}
