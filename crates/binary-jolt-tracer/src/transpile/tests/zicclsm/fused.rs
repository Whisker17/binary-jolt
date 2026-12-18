//! Fused straddles in the native Base packets of a port fixture. Truth is the
//! fused slow adapter over the source tracer's port trace.

use binary_jolt_arith::{
    family::capacity::RecordType,
    straddle::{Family, Pair},
    AccessKind, Addon, CycleFacts, Layout, PortBytecode, PortFixture,
};
use binary_jolt_isa::decode_elf;
use binary_jolt_trace::{preprocess_with_configuration, Execution, Program, StraddleCycle};
use binary_jolt_tracer::SourceTracerBackend;
use jolt_program::execution::JoltProgram;

use super::*;
use crate::transpile::{
    tests::base_packets::{registers, scout_cuts},
    NativeBaseBoundary, NativeBaseCheckpoint, NativeBaseCutCursor, NativeBasePacket,
    NativeBasePlan, NativeBaseProgram, NativeBaseSecondWord,
};

const MODE: DecodeMode = DecodeMode::Strict;
const RD_PRE: u64 = 0x5a5a_0f0f_3c3c_9696;
const DATA: u64 = 0x0123_4567_89ab_cdef;
const M: [u64; 2] = [0x8877_6655_4433_2211, 0xffee_ddcc_bbaa_9988];
fn zicclsm() -> Configuration {
    Configuration::RV64I
        .with(Addon::Zicclsm)
        .with(Addon::Xbigint)
}

fn pairs() -> impl Iterator<Item = Pair> {
    Family::ALL
        .into_iter()
        .flat_map(|family| family.pairs().iter().copied())
}

fn constant(f: &mut Fixture, rd: u8, value: u64) {
    f.words.push(addi(rd, 0, (value >> 55) as i32));
    for shift in [44, 33, 22, 11, 0] {
        f.words.extend([
            immediate(0x13, 1, rd, rd, 11),
            immediate(0x13, 6, rd, rd, ((value >> shift) & 0x7ff) as i32),
        ]);
    }
}

/// Loads write x1, or x0 for the zero-destination kinds; stores write x3.
fn access(kind: AccessKind) -> u32 {
    match kind {
        AccessKind::LH => load(LH, 1, 2, 7),
        AccessKind::LHU => load(LHU, 1, 2, 7),
        AccessKind::LW => load(LW, 1, 2, 7),
        AccessKind::LWU => load(LWU, 1, 2, 7),
        AccessKind::LD => load(LD, 1, 2, 7),
        AccessKind::LOAD2_X0 => load(LH, 0, 2, 7),
        AccessKind::LOAD4_X0 => load(LW, 0, 2, 7),
        AccessKind::LOAD8_X0 => load(LD, 0, 2, 7),
        AccessKind::SH => store(SH, 2, 3, 7),
        AccessKind::SW => store(SW, 2, 3, 7),
        AccessKind::SD => store(SD, 2, 3, 7),
        _ => panic!("{kind:?} never straddles"),
    }
}

/// An aligned heap word, 0x100 bytes below the heap end.
fn heap(f: &Fixture) -> u64 {
    (f.layout().heap_end - 0x100) & !7
}

/// Each pair after rewriting M at the heap word x9 and pointing x2 seven
/// bytes below the pair's offset.
fn sweep() -> Fixture {
    let mut f = Fixture::new();
    f.address(9, heap(&f));
    for (register, value) in [(3, DATA), (5, M[0]), (6, M[1]), (8, RD_PRE)] {
        constant(&mut f, register, value);
    }
    for pair in pairs() {
        f.words.extend([
            store(SD, 9, 5, 0),
            store(SD, 9, 6, 8),
            addi(1, 8, 0),
            addi(2, 9, i32::from(pair.offset) - 7),
            access(pair.kind),
        ]);
    }
    f.words.push(HALT);
    f
}

/// `f` with M at the heap word x2, then `ld x1, 7(x2)`; returns the load's row.
fn straddling_load() -> (Fixture, usize) {
    let mut f = Fixture::new();
    f.address(2, heap(&f));
    constant(&mut f, 5, M[0]);
    constant(&mut f, 6, M[1]);
    f.words.extend([store(SD, 2, 5, 0), store(SD, 2, 6, 8)]);
    let row = f.words.len();
    f.words.extend([load(LD, 1, 2, 7), HALT]);
    (f, row)
}

/// A program registered under `zicclsm()` and lowered to its port fixture.
struct Lane {
    program: BinaryJoltProgram,
    source: JoltProgram,
    registered: Program,
    fixture: PortFixture,
    bytecode: PortBytecode,
}

impl Lane {
    fn new(f: &Fixture) -> Self {
        let configuration = zicclsm();
        let profile = configuration.source_profile();
        let elf = build_elf64(&f.words, &[], StrtabOrder::GnuLd);
        let registered =
            preprocess_with_configuration(&elf, f.inputs.memory_config, MODE, configuration)
                .unwrap();
        let program = BinaryJoltProgram::from_elf_bytes_with_profile(elf.clone(), profile);
        let image = decode_elf(&elf, &profile).unwrap();
        let layout = Layout::new_with_configuration(
            registered.bytecode.log_K(),
            configuration.min_log_ram(),
            registered.bytecode.lowest_address(),
            configuration,
        )
        .unwrap();
        let fixture = PortFixture::new(configuration).unwrap();
        let bytecode = PortBytecode::preprocess(&image.instructions, &layout, fixture).unwrap();
        Self {
            program,
            source: JoltProgram::from_elf_bytes_with_profile(elf, profile.program_isa()),
            registered,
            fixture,
            bytecode,
        }
    }
}

struct Fused {
    facts: Vec<CycleFacts>,
    straddles: Vec<StraddleCycle>,
    packet: NativeBasePacket,
    /// Cut facts, each with the cursor offered after it.
    cut: Vec<(CycleFacts, Option<NativeBaseCutCursor>)>,
    checkpoint: NativeBaseCheckpoint,
}

/// The native program of `lane`'s fixture plan.
fn fixture_native<'a>(lane: &'a Lane, f: &Fixture) -> NativeBaseProgram<'a> {
    let plan = NativeBasePlan::Fixture(&lane.bytecode);
    let artifact = NativeBaseProgram::compile_binary(&lane.program, MODE, plan).unwrap();
    // SAFETY: the local compiler produced this artifact for the selected plan.
    let (native, _) = unsafe {
        NativeBaseProgram::preload(
            &lane.program,
            MODE,
            plan,
            f.inputs.memory_config,
            None,
            &artifact.bytes,
        )
    }
    .unwrap();
    native
}

fn fused(f: &Fixture) -> Fused {
    let lane = Lane::new(f);
    let inputs = f.inputs.clone();
    let backend = SourceTracerBackend::for_bytecode(lane.bytecode.bytecode(), MODE)
        .with_misaligned_accesses(true);
    let (execution, _, straddles) = Execution::trace_ports_with_straddles(
        &backend,
        &lane.source,
        inputs.clone(),
        lane.fixture.decoder(),
        lane.bytecode.bytecode(),
        &lane.registered.image,
        lane.registered.entry_pc,
    )
    .unwrap()
    .trace;
    let rows = execution.source_rows;
    let native = fixture_native(&lane, f);
    let mut execution_packets = native.start_preloaded(inputs, rows + 4).unwrap();
    let packet = execution_packets.next_packet(rows).unwrap().unwrap();
    assert!(packet.reached_guest_end());
    let mut cut = Vec::new();
    native
        .visit_cut_facts(&packet, |fact, cursor| {
            cut.push((fact, cursor));
            Ok(())
        })
        .unwrap();
    Fused {
        facts: execution.facts[..rows].to_vec(),
        straddles,
        packet,
        cut,
        checkpoint: execution_packets.checkpoint().unwrap(),
    }
}

/// Each cut fact's row, PC and RAM flags against the adapter's fact.
fn assert_cut_matches_adapter(fused: &Fused) {
    assert_eq!(fused.cut.len(), fused.facts.len());
    for ((packet, _), adapted) in fused.cut.iter().zip(&fused.facts) {
        assert_eq!(packet.bytecode_index, adapted.bytecode_index);
        assert_eq!(packet.next_pc, adapted.next_pc);
        assert_eq!(packet.ram_word_index, adapted.ram_word_index);
        assert_eq!(packet.ram_pre_value, u64::from(adapted.ram_pre_value != 0));
        assert_eq!(
            packet.ram_post_value,
            u64::from(adapted.ram_post_value != 0)
        );
    }
}

// keep: (c) native packets of fused straddles against the fused adapter's facts
#[test]
fn fused_packets_match_fused_adapter_facts() {
    let fused = fused(&sweep());
    assert_eq!(fused.straddles.len(), 37);
    assert!(fused.straddles.iter().map(|s| s.pair).eq(pairs()));
    let end = fused.packet.end();
    assert_eq!(end.adapted_row, end.source_row);
    assert_cut_matches_adapter(&fused);
    let seconds = fused.packet.second_words();
    assert_eq!(seconds.len(), 37);
    for (second, straddle) in seconds.iter().zip(&fused.straddles) {
        assert_eq!(second.source_row, straddle.cycle);
        assert_eq!((second.old, second.added_rows), (M[1], 0));
    }
    assert_eq!(fused.packet.scratch(), None);
    assert_eq!(fused.checkpoint.registers.len(), 32);
}

// keep: (c) a fused straddle's cut cursor against its source row
#[test]
fn fused_cut_cursor_follows_the_straddle_row() {
    let fused = fused(&sweep());
    for (ordinal, straddle) in fused.straddles.iter().enumerate() {
        let (fact, cursor) = fused.cut[straddle.cycle];
        let cursor = cursor.unwrap();
        assert_eq!(fact.next_pc % 4, 0);
        assert_eq!(cursor.source_row, straddle.cycle + 1);
        assert_eq!(cursor.adapted_row, straddle.cycle + 1);
        assert_eq!(cursor.second_words, ordinal + 1);
    }
}

// keep: (b) a fused store that clears its low word keeps the native flag, as in the adapter
#[test]
fn fused_store_clearing_its_low_word_keeps_the_native_flag() {
    let mut f = Fixture::new();
    f.address(2, heap(&f));
    f.words.extend([
        addi(5, 0, 0x100),
        store(SD, 2, 5, 0),
        store(SD, 2, 0, 1),
        HALT,
    ]);
    let fused = fused(&f);
    let [straddle] = &fused.straddles[..] else {
        panic!("expected one straddle");
    };
    let (fact, _) = fused.cut[straddle.cycle];
    assert_eq!((fact.ram_pre_value, fact.ram_post_value), (1, 1));
    assert_cut_matches_adapter(&fused);
}

// keep: (c) a lane bytecode's straddle is one row in the Base program
#[test]
fn lane_bytecode_straddle_takes_one_row() {
    let (f, row) = straddling_load();
    let lane = Lane::new(&f);
    let bytecode = lane.bytecode.bytecode();
    let base = NativeBaseProgram::compile(&lane.program, MODE, bytecode, None).unwrap();
    let mut execution = base
        .start_capture(&lane.program, f.inputs.clone(), row + 4)
        .unwrap();
    let packet = execution.next_packet(row + 1).unwrap().unwrap();
    assert!(packet.reached_guest_end());
    assert_eq!(packet.end().adapted_row, row + 1);
    let [second] = packet.second_words() else {
        panic!("expected one straddle");
    };
    assert_eq!((second.source_row, second.added_rows), (row, 0));
    assert_eq!(packet.scratch(), None);
    assert_eq!(execution.checkpoint().unwrap().registers.len(), 32);
    base.visit_cut_facts(&packet, |_, _| Ok(())).unwrap();
}

/// One straddling load at source row 5: its interval with `added` rows.
fn straddle_interval(
    plan: NativeBasePlan<'_>,
    added: u8,
) -> Result<NativeBasePacket, TranspileError> {
    let start = NativeBaseBoundary {
        source_row: 5,
        adapted_row: 5,
        pc: ENTRY + 20,
        registers: [0; 32],
        ram_zero: 0,
    };
    let end = NativeBaseBoundary {
        source_row: 6,
        adapted_row: 6 + usize::from(added),
        pc: ENTRY + 24,
        ..start
    };
    let second = NativeBaseSecondWord {
        source_row: 5,
        old: M[1],
        added_rows: added,
    };
    NativeBasePacket::new(plan, start, end, 1, vec![M[0]], vec![second])
}

// keep: (a) registered and fixture packets admit only the fused straddle interval
#[test]
fn packet_interval_rows_follow_the_plan() {
    let (f, _) = straddling_load();
    let lane = Lane::new(&f);
    for plan in [
        NativeBasePlan::Fixture(&lane.bytecode),
        NativeBasePlan::Registered(&lane.registered.bytecode),
    ] {
        let packet = straddle_interval(plan, 0).unwrap();
        assert_eq!(packet.second_words()[0].added_rows, 0);
        assert_eq!(packet.end().adapted_row, 6);
        assert!(straddle_interval(plan, 12).is_err());
    }
}

// keep: (e) a plan without Zicclsm rejects a packet's second-word record
#[test]
fn plan_constructor_rejects_second_word_on_aligned_plan() {
    let (f, _) = straddling_load();
    let elf = build_elf64(&f.words, &[], StrtabOrder::GnuLd);
    let aligned =
        preprocess_with_configuration(&elf, f.inputs.memory_config, MODE, Configuration::RV64I)
            .unwrap();
    let plan = NativeBasePlan::Registered(&aligned.bytecode);
    assert!(straddle_interval(plan, 0).is_err());
    assert!(straddle_interval(plan, 12).is_err());
}

// keep: (c) the native and interpreter scouts count each crossing kind and offset separately
#[test]
fn scouts_count_every_straddle_class() {
    use crate::segment::RecordDomains;
    use crate::transpile::{NativeSegmentOptions, NativeSegmentProgram};
    use crate::SourceTracerBackend;

    let f = sweep();
    let lane = Lane::new(&f);
    let code = &lane.registered.bytecode;
    let domains = RecordDomains::new(
        Vec::new(),
        std::array::from_fn(|i| i as u8),
        RecordType::STRADDLE_CLASSES,
    )
    .unwrap();
    let native = NativeSegmentProgram::compile(
        &lane.program,
        MODE,
        code,
        None,
        &domains,
        NativeSegmentOptions::default(),
    )
    .unwrap();
    let backend = SourceTracerBackend::for_bytecode(code, MODE);
    let mut interpreter = backend
        .start_scout(&lane.program, f.inputs.clone(), domains)
        .unwrap();
    let mut compiled = native.start(f.inputs).unwrap();
    for scout in [&mut compiled, &mut interpreter] {
        let segment = scout.next_segment().unwrap().unwrap();
        assert_eq!(
            segment.census.straddles as usize,
            RecordType::STRADDLE_CLASSES
        );
        assert_eq!(
            scout.data().record_counts,
            [1; RecordType::STRADDLE_CLASSES]
        );
    }
}

// keep: (c) a fused straddle produces the same scout and replay load value
#[test]
fn fused_scout_and_replay_load_the_same_value() {
    let (f, row) = straddling_load();
    let lane = Lane::new(&f);
    let native = fixture_native(&lane, &f);
    let (_, [cut], _) = scout_cuts(
        &lane.program,
        MODE,
        &lane.registered.bytecode,
        f.inputs.clone(),
        [row + 1],
    );
    let registers = registers(&cut.checkpoint);
    let mut packets = native.start_preloaded(f.inputs.clone(), row + 4).unwrap();
    let _ = packets.next_packet(row + 1).unwrap().unwrap();
    assert_eq!(packets.checkpoint().unwrap().registers, registers);
    assert_eq!(registers[1], (M[0] >> 56) | (M[1] << 8));
}

// keep: (a) caller packet geometry returns an error instead of panicking
#[test]
fn packet_interval_geometry_never_panics() {
    let (f, _) = straddling_load();
    let lane = Lane::new(&f);
    let plans = [
        NativeBasePlan::Fixture(&lane.bytecode),
        NativeBasePlan::Registered(&lane.registered.bytecode),
    ];
    let mut rng = StdRng::seed_from_u64(72);
    let edge = |rng: &mut StdRng| match rng.gen_range(0..6) {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => usize::MAX - 1,
        4 => usize::MAX,
        _ => rng.gen(),
    };
    for _ in 0..4096 {
        let start = NativeBaseBoundary {
            source_row: edge(&mut rng),
            adapted_row: edge(&mut rng),
            pc: ENTRY,
            registers: [0; 32],
            ram_zero: 0,
        };
        let end = NativeBaseBoundary {
            source_row: edge(&mut rng),
            adapted_row: edge(&mut rng),
            ..start
        };
        let seconds = (0..rng.gen_range(0..3))
            .map(|_| NativeBaseSecondWord {
                source_row: edge(&mut rng),
                old: 0,
                added_rows: rng.gen(),
            })
            .collect();
        let old = vec![0; rng.gen_range(0..3)];
        let plan = plans[rng.gen_range(0..2)];
        let _ = NativeBasePacket::new(plan, start, end, edge(&mut rng), old, seconds);
    }
}
