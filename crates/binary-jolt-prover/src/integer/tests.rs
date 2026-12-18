#![expect(
    clippy::unwrap_used,
    reason = "invalid fixtures fail their enclosing test"
)]

use std::ops::{Add, Mul, Sub};
use std::sync::Arc;

use super::{IntegerRecords, IntegerWitnessError, OPCODES};
use crate::bitz::witness::source::{DecoderRecord, NativeRecords, RecordReader};
use crate::bitz::witness::{build, grouped, BuiltWitness};
use crate::family;
use crate::key::StaticBytecode;
use crate::plane::BinaryJoltWitness;
use crate::plane::{CycleReader, DigitWord, WitnessTraceRef};
use crate::witness_fixtures::asm;
use binary_jolt_arith::bytecode::Mode;
use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_arith::family::Call;
use binary_jolt_arith::integer::{placement::RecordPlacement, MOpcode, Record, Ring};
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::statement::LOG_T_MAX;
use common::jolt_device::MemoryConfig;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// The integers modulo `2^128`. Every catalog residual has absolute value
/// below `2^D` with `D <= 128` (`IntegerClass::residual_bits`), so a residual
/// is zero exactly when it is zero modulo `2^128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wrapped(u128);

impl Add for Wrapped {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0.wrapping_add(other.0))
    }
}

impl Sub for Wrapped {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self(self.0.wrapping_sub(other.0))
    }
}

impl Mul for Wrapped {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self(self.0.wrapping_mul(other.0))
    }
}

impl Ring for Wrapped {
    fn from_u64(value: u64) -> Self {
        Self(value.into())
    }
}

/// The catalog's relation on a Boolean record: every equation of the class,
/// its sparse comparison and its sign-extension check.
fn accepts(op: MOpcode, record: &Record) -> bool {
    let class = op.class();
    assert!(class.residual_bits() <= 128);
    let values = class.view_values(record);
    class
        .equations()
        .iter()
        .all(|equation| equation.compile::<Wrapped>().residual(&values) == Some(Wrapped(0)))
        && class
            .comparison()
            .is_none_or(|comparison| comparison.holds(class.width(), record))
        && class
            .sign_extension()
            .is_none_or(|extension| extension.holds(record.rd))
}

/// The catalog's ISA corner operands (`binary-jolt-arith`'s
/// `integer/tests/isa.rs`): signed and unsigned extremes at both widths,
/// division by zero, `MIN / -1`, and low words that are zero or extreme
/// under nonzero upper bits.
const CORNERS: [u64; 19] = [
    0,
    1,
    2,
    3,
    7,
    u64::MAX,
    u64::MAX - 1,
    i64::MIN as u64,
    i64::MAX as u64,
    i64::MIN as u64 + 1,
    0xffff_ffff,
    0x8000_0000,
    0x7fff_ffff,
    i32::MIN as i64 as u64,
    0x1_0000_0000,
    0xdead_beef_0000_0000,
    0x1234_5678_ffff_ffff,
    0xabcd_ef01_8000_0000,
    0x0000_0001_0000_0001,
];

fn pairs() -> Vec<(u64, u64)> {
    CORNERS
        .iter()
        .flat_map(|&a| CORNERS.iter().map(move |&b| (a, b)))
        .collect()
}

/// `op rd, x1, x2` from the RISC-V M encoding table.
fn m_word(op: MOpcode, rd: u8) -> u32 {
    let (major, funct3) = match op {
        MOpcode::MUL => (0x33, 0),
        MOpcode::MULH => (0x33, 1),
        MOpcode::MULHSU => (0x33, 2),
        MOpcode::MULHU => (0x33, 3),
        MOpcode::DIV => (0x33, 4),
        MOpcode::DIVU => (0x33, 5),
        MOpcode::REM => (0x33, 6),
        MOpcode::REMU => (0x33, 7),
        MOpcode::MULW => (0x3b, 0),
        MOpcode::DIVW => (0x3b, 4),
        MOpcode::DIVUW => (0x3b, 5),
        MOpcode::REMW => (0x3b, 6),
        MOpcode::REMUW => (0x3b, 7),
    };
    (1 << 25) | (2 << 20) | (1 << 15) | (funct3 << 12) | (u32::from(rd) << 7) | major
}

/// Loads `value` into `rd`: its top nine bits, then five 11-bit chunks.
fn load(rd: u8, value: u64) -> [u32; 11] {
    let mut words = [asm::addi(rd, 0, (value >> 55) as i32); 11];
    for (i, [shift, or]) in words[1..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let chunk = (value >> (44 - 11 * i)) & 0x7ff;
        *shift = asm::slli(rd, rd, 11);
        *or = asm::ori(rd, rd, chunk as i32);
    }
    words
}

/// Every corner pair through all thirteen instructions into `x10`, plus one
/// discarded `MUL x0` per pair, which has no record.
struct Prepared {
    witness: BinaryJoltWitness,
}

fn guest() -> Prepared {
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8)];
    for (a, b) in pairs() {
        words.extend(load(1, a));
        words.extend(load(2, b));
        words.extend(MOpcode::ALL.map(|op| m_word(op, 10)));
        words.push(m_word(MOpcode::MUL, 0));
    }
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let configuration = Configuration::RV64I.with(Addon::M);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    };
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
    let layout = Layout::new_with_configuration(
        program.bytecode.log_K(),
        usize::from(output.trace.log_K_ram),
        program.bytecode.lowest_address(),
        configuration,
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_facts(
        layout,
        StaticBytecode::new(Arc::new(program.bytecode)).unwrap(),
        &output.trace.facts,
        program.image,
    )
    .unwrap();
    Prepared { witness }
}

fn with_reader(prepared: &Prepared, check: impl Fn(&[Call], &dyn GatherFrom)) {
    match prepared.witness.trace() {
        WitnessTraceRef::Narrow(trace) => {
            let reader = trace.reader();
            check(&family::calls(&reader).unwrap(), &reader);
        }
        WitnessTraceRef::Wide(trace) => {
            let reader = trace.reader();
            check(&family::calls(&reader).unwrap(), &reader);
        }
    }
}

/// The gathers at either digit width.
trait GatherFrom {
    fn build(&self, records: &IntegerRecords, layout: &IntegerLayout) -> BuiltWitness;
    fn records(&self, records: &IntegerRecords, op: MOpcode, start: usize, out: &mut [Record]);
    fn views(&self, records: &IntegerRecords, op: MOpcode, start: usize, out: &mut [u64]);
    fn decoder(
        &self,
        records: &IntegerRecords,
        op: MOpcode,
        start: usize,
        out: &mut [DecoderRecord],
        positions: &mut [u8],
    );
}

impl<D: DigitWord> GatherFrom for CycleReader<'_, D> {
    fn build(&self, records: &IntegerRecords, layout: &IntegerLayout) -> BuiltWitness {
        build(records, self, layout).unwrap()
    }
    fn records(&self, records: &IntegerRecords, op: MOpcode, start: usize, out: &mut [Record]) {
        records.gather_records(op, start, self, out).unwrap();
    }

    fn views(&self, records: &IntegerRecords, op: MOpcode, start: usize, out: &mut [u64]) {
        records.gather_views(op, start, self, out).unwrap();
    }

    fn decoder(
        &self,
        records: &IntegerRecords,
        op: MOpcode,
        start: usize,
        out: &mut [DecoderRecord],
        positions: &mut [u8],
    ) {
        let source = NativeRecords {
            records,
            reader: self,
        };
        let reader = RecordReader::source(op, &source);
        reader.decoder_tile(start, out).unwrap();
        reader.positions(start, positions).unwrap();
    }
}

fn count(calls: &[Call], op: MOpcode) -> usize {
    calls
        .iter()
        .filter(|call| MOpcode::from_mode(call.mode) == Some(op))
        .count()
}

#[test]
fn guest_trace_records_pass_the_catalog_relation_for_every_opcode() {
    let prepared = guest();
    let pairs = pairs();
    with_reader(&prepared, |calls, reader| {
        let records = Arc::clone(prepared.witness.integer_records().unwrap());
        assert_eq!(records.len(), MOpcode::ALL.len() * pairs.len());
        for op in MOpcode::ALL {
            assert_eq!(records.counts()[op as usize], pairs.len(), "{op:?}");
            assert_eq!(records.counts()[op as usize], count(calls, op), "{op:?}");
            let mut gathered = vec![Record::default(); pairs.len()];
            reader.records(&records, op, 0, &mut gathered);
            for (record, &(a, b)) in gathered.iter().zip(&pairs) {
                assert_eq!((record.rs1, record.rs2), (a, b), "{op:?}");
                assert!(accepts(op, record), "{op:?} {record:?}");
            }
            if matches!(op, MOpcode::REM | MOpcode::REMW) {
                let mut narrow = [DecoderRecord::default(); 256];
                let mut positions = [0; 256];
                for start in (0..pairs.len()).step_by(256) {
                    let len = 256.min(pairs.len() - start);
                    reader.decoder(
                        &records,
                        op,
                        start,
                        &mut narrow[..len],
                        &mut positions[..len],
                    );
                    for ((actual, &position), &(a, b)) in narrow[..len]
                        .iter()
                        .zip(&positions[..len])
                        .zip(&pairs[start..start + len])
                    {
                        let expected = op.encode(a, b);
                        assert_eq!(
                            (actual.advice, actual.position, position),
                            (expected.advice, expected.position, expected.position),
                            "{op:?}"
                        );
                    }
                }
                reader.decoder(
                    &records,
                    op,
                    pairs.len(),
                    &mut narrow[..1],
                    &mut positions[..1],
                );
                assert_eq!(
                    (narrow[0].advice, narrow[0].position, positions[0]),
                    (0, 0, 0)
                );
            }
        }
    });
}

#[test]
fn view_gather_matches_eager_records_and_closed_form_padding() {
    let prepared = guest();
    with_reader(&prepared, |calls, reader| {
        let records = Arc::clone(prepared.witness.integer_records().unwrap());
        for op in MOpcode::ALL {
            let class = op.class();
            let views = class.views().len();
            let live = records.counts()[op as usize];
            let capacity = (live + 1).next_power_of_two();
            let eager: Vec<u64> = calls
                .iter()
                .filter(|call| MOpcode::from_mode(call.mode) == Some(op))
                .map(|call| op.encode(call.rs1_value, call.rs2_value))
                .chain(std::iter::repeat_n(op.dummy(), capacity - live))
                .flat_map(|record| class.view_values(&record))
                .collect();
            let mut gathered = vec![0; capacity * views];
            reader.views(&records, op, 0, &mut gathered);
            assert_eq!(gathered, eager, "{op:?}");
            let start = live / 2;
            let mut window = vec![0; (capacity - start) * views];
            reader.views(&records, op, start, &mut window);
            assert_eq!(window, eager[start * views..], "{op:?}");
        }
    });
}

/// Random calls over a random subset of opcodes on increasing cycles below
/// the trace limit, crossing the producer's chunk boundaries.
fn random_calls(rng: &mut StdRng, len: usize) -> Vec<Call> {
    let opcodes: Vec<MOpcode> = MOpcode::ALL
        .into_iter()
        .filter(|_| rng.gen_bool(0.7))
        .collect();
    let mut cycles: Vec<u64> = (0..len)
        .map(|_| rng.gen_range(0..1u64 << LOG_T_MAX))
        .collect();
    cycles.sort_unstable();
    cycles.dedup();
    cycles
        .into_iter()
        .filter_map(|cycle| {
            let op = *opcodes.get(rng.gen_range(0..opcodes.len().max(1)))?;
            let operand = |rng: &mut StdRng| {
                if rng.gen_bool(0.25) {
                    CORNERS[rng.gen_range(0..CORNERS.len())]
                } else {
                    rng.gen()
                }
            };
            Some(Call {
                cycle,
                mode: Mode::for_source(op.source_kind()).unwrap(),
                rs1_value: operand(rng),
                rs2_value: operand(rng),
            })
        })
        .collect()
}

#[test]
fn grouped_production_equals_per_call_encoding_with_its_cycle_map() {
    let mut rng = StdRng::seed_from_u64(0x6d77_6974);
    for case in 0..48 {
        let len = match case {
            0 => 0,
            1 => 1,
            _ => rng.gen_range(0..6000),
        };
        let calls = random_calls(&mut rng, len);
        let produced: Vec<_> = calls
            .iter()
            .map(|call| {
                let op = MOpcode::from_mode(call.mode).unwrap();
                (
                    call.cycle,
                    op,
                    op.encode(call.rs1_value, call.rs2_value).advice,
                )
            })
            .collect();
        let records = IntegerRecords::new(&produced).unwrap();
        assert_eq!(records.len(), calls.len());
        let mut all_cycles = Vec::new();
        for op in MOpcode::ALL {
            let (cycles, hints): (Vec<u32>, Vec<u64>) = calls
                .iter()
                .filter(|call| MOpcode::from_mode(call.mode) == Some(op))
                .map(|call| {
                    let record = op.encode(call.rs1_value, call.rs2_value);
                    (call.cycle as u32, record.advice)
                })
                .unzip();
            assert_eq!(records.counts()[op as usize], count(&calls, op));
            assert_eq!(records.cycles(op), cycles, "{op:?}");
            assert_eq!(records.advice(op), hints, "{op:?}");
            all_cycles.extend(cycles);
        }
        assert_eq!(records.all_cycles(), all_cycles);
        assert_eq!(records.counts().iter().sum::<usize>(), calls.len());

        let chunks = rng.gen_range(3..=12);
        let pointer = Pointer::balanced(u32::from(LOG_T_MAX), chunks).unwrap();
        let digits = records.pointer_digits(&pointer).unwrap();
        assert_eq!(digits.len(), calls.len() * chunks as usize);
        for (digits, &cycle) in digits
            .chunks_exact(chunks as usize)
            .zip(records.all_cycles())
        {
            let digits: Vec<u32> = digits.iter().map(|&digit| digit.into()).collect();
            assert_eq!(pointer.digits(cycle.into()).unwrap(), digits);
            assert_eq!(pointer.cycle(&digits), Some(cycle.into()));
        }
    }
}

#[test]
fn production_rejects_duplicate_cycles_wide_cycles_and_short_pointers() {
    let mul = MOpcode::MUL;
    assert_eq!(
        IntegerRecords::new(&[(1, mul, 0), (1, mul, 1)]),
        Err(IntegerWitnessError::Order)
    );
    let cycle = 1 << LOG_T_MAX;
    assert_eq!(
        IntegerRecords::new(&[(cycle, mul, 0)]),
        Err(IntegerWitnessError::Cycle { cycle })
    );
    let records = IntegerRecords::new(&[(1 << 20, mul, 0)]).unwrap();
    assert_eq!(records.counts(), {
        let mut counts = [0; OPCODES];
        counts[MOpcode::MUL as usize] = 1;
        counts
    });
    assert!(matches!(
        records.pointer_digits(&Pointer::balanced(20, 4).unwrap()),
        Err(IntegerWitnessError::Pointer(_))
    ));
}

#[test]
fn catalog_relation_rejects_a_wrong_destination_word() {
    for op in MOpcode::ALL {
        let honest = op.encode(0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321);
        assert!(accepts(op, &honest), "{op:?}");
        let wrong = Record {
            rd: honest.rd ^ 1,
            ..honest
        };
        assert!(!accepts(op, &wrong), "{op:?}");
    }
}

/// A deliberately bit-at-a-time oracle for E2, using catalog records from
/// per-call encoding rather than the optimized logical-word packer.
#[test]
fn grouped_witness_matches_naive_records_and_bits_for_all_opcodes() {
    let prepared = guest();
    with_reader(&prepared, |calls, reader| {
        let records = Arc::clone(prepared.witness.integer_records().unwrap());
        let layout = IntegerLayout::new(&records.counts().map(|n| n as u64)).unwrap();
        let built = reader.build(&records, &layout);
        let expected: [Vec<Record>; OPCODES] = std::array::from_fn(|index| {
            let op = MOpcode::ALL[index];
            calls
                .iter()
                .filter(|call| MOpcode::from_mode(call.mode) == Some(op))
                .map(|call| op.encode(call.rs1_value, call.rs2_value))
                .collect()
        });
        for (opcode, records) in MOpcode::ALL.into_iter().zip(&expected) {
            for (slot, record) in records.iter().enumerate() {
                let views = opcode.class().view_values(record);
                assert_eq!(&built.logical.views(opcode, slot)[..views.len()], views);
            }
        }
        let mut naive = vec![0u64; built.logical.words().len()];
        for rectangle in layout.rectangles() {
            let block = layout.blocks()[rectangle.block];
            let opcode = block.opcode().unwrap();
            let class = opcode.class();
            let first = layout.rank_start(rectangle.block) as usize;
            for slot in 0..1usize << block.log_capacity {
                let dummy = opcode.dummy();
                let record = expected[opcode as usize]
                    .get(first + slot)
                    .unwrap_or(&dummy);
                let values = class.view_values(record);
                for bit in 0..1usize << rectangle.log_width {
                    let logical = rectangle.first_bit as usize + bit;
                    let value = class
                        .views()
                        .iter()
                        .zip(&values)
                        .find_map(|(view, &value)| {
                            let within = logical.checked_sub(view.offset as usize)?;
                            (within < view.kind.width(class.width()) as usize)
                                .then(|| (value >> within) & 1)
                        })
                        .unwrap_or(0);
                    let index = rectangle.offset as usize + (slot << rectangle.log_width) + bit;
                    naive[index / 64] |= value << (index % 64);
                }
            }
        }
        assert_eq!(built.logical.words(), naive);
        let counts = records.counts().map(|n| n as u64);
        let placement = RecordPlacement::new(prepared.witness.layout(), 20, &counts, &[]).unwrap();
        let blocks = grouped(&records, placement.pointer().unwrap()).unwrap();
        assert_eq!(
            blocks.iter().map(|block| block.opcode).collect::<Vec<_>>(),
            MOpcode::ALL
        );
        for block in blocks {
            assert_eq!(block.live(), pairs().len());
            assert_eq!(block.advice, records.advice(block.opcode));
            for (&cycle, digits) in block
                .cycles
                .iter()
                .zip(block.pointer_digits.chunks(block.pointer.widths().len()))
            {
                let digits: Vec<_> = digits.iter().map(|&digit| u32::from(digit)).collect();
                assert_eq!(block.pointer.cycle(&digits), Some(u64::from(cycle)));
            }
        }
    });
}

/// Native source tampering must reach both lazy gathers and the FQ witness;
/// retained W and public padding are independent of those virtual reads.
#[test]
fn grouped_witness_reads_native_destination_and_flags_after_trace_tampering() {
    use crate::plane::{BinaryJoltWitness, Witness, WitnessTrace};
    use binary_jolt_kernels::source::layout::TraceLayout;

    fn check<D: DigitWord>(witness: &BinaryJoltWitness, trace: &Witness<D>) {
        let records = Arc::clone(witness.integer_records().unwrap());
        let layout = IntegerLayout::new(&records.counts().map(|n| n as u64)).unwrap();
        let reader = CycleReader::new(witness.view(), &trace.trace);
        let expected: [Record; OPCODES] = std::array::from_fn(|index| {
            let op = MOpcode::ALL[index];
            let cycle = records.cycles(op)[0] as usize;
            let native = reader.parts(cycle).unwrap();
            Record {
                rs1: native.base.rs1_value,
                rs2: native.base.rs2_value,
                rd: 0x0123_4567_89ab_cdef ^ (0xfedc_ba98_7654_3210 | index as u64),
                advice: records.advice(op)[0],
                position: native.sources.pos ^ 0x3f,
                zero_divisor: !native.sources.should_branch,
                overflow: !native.sources.jalr_low_bit,
                keys_differ: !native.sources.keys_differ,
            }
        });
        let packed = trace.trace.as_slice().fields();
        let changed = trace
            .edited(|columns| {
                for (index, op) in MOpcode::ALL.into_iter().enumerate() {
                    let cycle = records.cycles(op)[0] as usize;
                    let mut native = reader.parts(cycle).unwrap();
                    native.sources.pos ^= 0x3f;
                    native.sources.should_branch = !native.sources.should_branch;
                    native.sources.jalr_low_bit = !native.sources.jalr_low_bit;
                    native.sources.keys_differ = !native.sources.keys_differ;
                    columns.words[TraceLayout::rd_pre_value()][cycle] = 0x0123_4567_89ab_cdef;
                    columns.words[TraceLayout::inc_word()][cycle] =
                        0xfedc_ba98_7654_3210 | index as u64;
                    let bytecode_index =
                        packed.read(packed.fields().bytecode_index(), columns.digits[cycle]);
                    columns.digits[cycle] = packed
                        .packer()
                        .pack(bytecode_index, native.variant, &native.sources)
                        .unwrap();
                }
            })
            .unwrap();
        assert!(Arc::ptr_eq(
            changed.integer_records.as_ref().unwrap(),
            trace.integer_records.as_ref().unwrap(),
        ));
        let changed_reader = CycleReader::new(witness.view(), &changed.trace);
        let built = build(&records, &changed_reader, &layout).unwrap();
        for (index, op) in MOpcode::ALL.into_iter().enumerate() {
            let mut gathered = [Record::default()];
            records
                .gather_records(op, 0, &changed_reader, &mut gathered)
                .unwrap();
            assert_eq!(gathered[0], expected[index], "{op:?}");
            let views = op.class().view_values(&expected[index]);
            assert_eq!(&built.logical.views(op, 0)[..views.len()], views, "{op:?}");
            records
                .gather_records(op, records.cycles(op).len(), &changed_reader, &mut gathered)
                .unwrap();
            assert_eq!(gathered[0], op.dummy(), "{op:?} public dummy");
        }
    }

    let prepared = guest();
    match &prepared.witness.trace {
        WitnessTrace::Narrow(trace) => check(&prepared.witness, trace),
        WitnessTrace::Wide(trace) => check(&prepared.witness, trace),
    }
}

#[test]
fn cached_records_transfer_without_regrouping() {
    let mut prepared = guest();
    let clone = prepared.witness.clone();
    assert!(Arc::ptr_eq(
        prepared.witness.integer_records().unwrap(),
        clone.integer_records().unwrap(),
    ));
    let records = IntegerRecords::from_witness(&mut prepared.witness).unwrap();
    assert!(Arc::ptr_eq(&records, clone.integer_records().unwrap()));
    assert_eq!(records.len(), MOpcode::ALL.len() * pairs().len());
    assert_eq!(prepared.witness.integer_records(), None);
    assert_eq!(
        IntegerRecords::from_witness(&mut prepared.witness),
        Err(IntegerWitnessError::MissingRecords)
    );
}
