#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

#[cfg(feature = "cuda")]
use std::cell::Cell;
use std::collections::HashMap;
use std::ptr;

use binary_jolt_arith::{Addon, BitsRow, Configuration};
use binary_jolt_pcs::backend::CheckedCommitShape;
#[cfg(feature = "cuda")]
use binary_jolt_prover::commitment::{BitsCommitmentProver, CommitExecution, PcsDispatchError};
#[cfg(feature = "cuda")]
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::{BinaryJoltWitness, TraceRef, WitnessTraceRef};
#[cfg(feature = "cuda")]
use binary_jolt_prover::prover::{CpuBackend, ProvingBackend, TraceCommit, TraceRows};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::test_programs::{asm, program_words_fixture_with_facts, Program, PROGRAMS};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::FamilyDescriptor;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;

use super::host::{decode, Declined, MAX_CHUNKS};
use super::*;
use crate::continuation_plan::ExpansionCounts;
use crate::device::{fits, whir, ArenaPlan, ExpandRefusal, Shape, DEVICE_BYTES};

/// Byte-addressed arena memory, holding only the words written to it.
#[derive(Default)]
struct Model(HashMap<u64, u64>);

impl Model {
    fn write(&mut self, offset: u64, words: &[u64]) {
        for (index, &word) in words.iter().enumerate() {
            self.put(offset, index, word);
        }
    }

    fn index(&self, offset: u64, index: usize) -> u32 {
        let byte = offset + 4 * index as u64;
        let word = self.0.get(&(byte / 8)).copied().unwrap_or(0);
        (word >> (byte % 8 * 8)) as u32
    }
}

impl Arena for Model {
    fn word(&self, offset: u64, index: usize) -> u64 {
        assert_eq!(offset % 8, 0, "aligned table");
        self.0
            .get(&(offset / 8 + index as u64))
            .copied()
            .unwrap_or(0)
    }

    fn put(&mut self, offset: u64, index: usize, value: u64) {
        assert_eq!(offset % 8, 0, "aligned table");
        let _ = self.0.insert(offset / 8 + index as u64, value);
    }

    fn put_index(&mut self, offset: u64, index: usize, value: u32) {
        let byte = offset + 4 * index as u64;
        let shift = byte % 8 * 8;
        let word = self.0.entry(byte / 8).or_default();
        *word = *word & !(0xffff_ffff << shift) | u64::from(value) << shift;
    }
}

fn fixture(program: Program, configuration: Configuration, log_t: u8) -> BinaryJoltWitness {
    let mode = ProgramMode::Committed;
    let words = program.words();
    let (_, _, witness, _) =
        program_words_fixture_with_facts::<WhirBits>(program, log_t, words, 3, mode, configuration);
    witness
}

fn narrow(witness: &BinaryJoltWitness) -> TraceRef<'_, u64> {
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => trace,
        WitnessTraceRef::Wide(_) => unreachable!("every fixture layout fits 64-bit digits"),
    }
}

/// The CPU's words and bytecode index of every cycle, in expansion order.
struct Truth {
    words: Vec<[u64; MAX_WORDS]>,
    index: Vec<u32>,
}

impl Truth {
    fn of(witness: &BinaryJoltWitness) -> Self {
        let trace = narrow(witness);
        let state = BinaryProofState::for_witness(trace).unwrap();
        let reader = state.cycle_reader(trace.plane_view()).unwrap();
        let rows = witness.bytecode().rows();
        let (words, index) = (0..witness.cycle_count())
            .map(|cycle| {
                let parts = reader.parts(cycle).unwrap();
                let base = parts.base;
                let index = rows
                    .iter()
                    .position(|row| ptr::eq(row, parts.fetched))
                    .unwrap();
                let words = [
                    base.rs1_value,
                    base.rs2_value,
                    base.rd_pre_value,
                    base.ram_read_value,
                    base.next_pc,
                    parts.sources.inc,
                    base.prev_address,
                    base.prev_ft2,
                ];
                (words, index as u32)
            })
            .unzip();
        Self { words, index }
    }

    fn get(&self, cycle: usize) -> Option<[u64; MAX_WORDS]> {
        self.words.get(cycle).copied()
    }
}

/// A shape with `rows` committed rows of the witness's trace and an
/// expansion of `capacity`.
fn shape_with(witness: &BinaryJoltWitness, rows: usize, capacity: ExpandCapacity) -> Shape {
    let cycles = witness.cycle_count();
    let mut shape = Shape::new(cycles.ilog2(), (rows / cycles) as u32, Vec::new());
    shape.expand(capacity).unwrap();
    shape
}

/// A shape with the witness's native rows and an expansion of `capacity`.
fn shape_for(witness: &BinaryJoltWitness, capacity: ExpandCapacity) -> Shape {
    shape_with(witness, witness.bits().len(), capacity)
}

/// A capacity that holds any input of the witness.
fn ample(witness: &BinaryJoltWitness) -> ExpandCapacity {
    ExpandCapacity {
        zicclsm: witness.layout().configuration().zicclsm(),
        bytecode_rows: witness.bytecode().rows().len(),
        tape: witness.cycle_count(),
        patches: witness.cycle_count() * MAX_WORDS,
    }
}

/// What one modelled expansion produced.
struct Expanded {
    input: ExpandInput,
    launch: ExpandLaunch,
    words: Vec<Vec<u64>>,
    index: Vec<u32>,
}

/// Builds the inputs of `rows` against `truth`, places them in `shape`'s plan,
/// and runs the reference kernel on modelled arena memory.
fn expand_on_model(
    witness: &BinaryJoltWitness,
    rows: &[BitsRow],
    truth: &Truth,
    shape: &Shape,
) -> Option<Expanded> {
    expand_prefix_on_model(witness, rows, &|cycle| truth.get(cycle), shape, None)
}

fn expand_prefix_on_model(
    witness: &BinaryJoltWitness,
    rows: &[BitsRow],
    truth: &impl CpuWords,
    shape: &Shape,
    suffix: Option<ConstantSuffix>,
) -> Option<Expanded> {
    let mut geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).unwrap();
    geometry.suffix = suffix;
    expand_rows_on_model(geometry, witness.bytecode().rows(), rows, truth, shape)
}

fn expand_rows_on_model(
    geometry: Geometry,
    bytecode: &[BytecodeRow],
    rows: &[BitsRow],
    truth: &impl CpuWords,
    shape: &Shape,
) -> Option<Expanded> {
    let plan = fits(shape).unwrap();
    let layout = shape.expand_layout().unwrap();
    let offset = whir::rows_offset(&plan, rows.len()).unwrap();
    let limits = layout.limits(&geometry, bytecode.len(), plan.upload_bytes())?;
    let statics = static_table(bytecode).unwrap();
    let host = HostRows(rows, geometry.cycles);
    let input = ExpandInput::build(&geometry, host, statics, truth, limits).ok()?;
    let launch = layout.launch(&plan, offset, geometry.clone(), &input)?;
    let mut model = Model::default();
    model.write(offset, rows.as_flattened());
    let offsets = &launch.offsets;
    let inputs = [
        offsets.statics,
        offsets.checkpoints,
        offsets.explicit,
        offsets.tape,
        offsets.patches,
    ];
    for (offset, values) in inputs.into_iter().zip(input.tables()) {
        model.write(offset, values);
    }
    run_reference(&mut model, &launch);
    let words = (0..geometry.words)
        .map(|word| model.words(offsets.words[word], geometry.cycles))
        .collect();
    let index = (0..geometry.cycles)
        .map(|cycle| model.index(offsets.index, cycle))
        .collect();
    Some(Expanded {
        input,
        launch,
        words,
        index,
    })
}

// keep: (c) compact expansion preserves both delayed sources and the bytecode index across the suffix cut
#[test]
fn constant_suffix_expands_to_the_cpu_words() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let truth = Truth::of(&witness);
    let trace = narrow(&witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let start = (reader.constant_tail().unwrap() + 2).next_power_of_two();
    assert!(start <= SEGMENT);
    let suffix = ConstantSuffix {
        start,
        words: truth.get(start).unwrap(),
        index: truth.index[start],
    };
    let shape = shape_for(&witness, ample(&witness));
    let expanded =
        expand_prefix_on_model(&witness, witness.bits(), &reader, &shape, Some(suffix)).unwrap();
    assert_eq!(expanded.input.checkpoints.len(), CHECKPOINT_WORDS);
    assert_matches(&expanded, &truth, "Zicclsm constant suffix");
}

/// Requires every expanded word and index to equal the CPU's.
fn assert_matches(expanded: &Expanded, truth: &Truth, case: &str) {
    for (word, values) in expanded.words.iter().enumerate() {
        for (cycle, &value) in values.iter().enumerate() {
            assert_eq!(
                value, truth.words[cycle][word],
                "{case}: word {word} cycle {cycle}"
            );
        }
    }
    assert_eq!(expanded.index, truth.index, "{case}: bytecode index");
}

/// The patches of each word.
fn patches_by_word(input: &ExpandInput) -> [usize; MAX_WORDS] {
    let mut counts = [0; MAX_WORDS];
    for &[key, _] in input.patches.as_chunks::<2>().0 {
        counts[(key & 7) as usize] += 1;
    }
    counts
}

fn mask_63() -> Configuration {
    Configuration::from_mask(63).unwrap()
}

// keep: (c) only the matching proof reader may consume the producer's compact inputs, once
#[test]
fn prepared_expansion_binds_the_original_witness() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let origin = TraceOrigin::new(witness.layout(), code);
    let inputs = StreamInputs::new(Arc::from(code), &origin);
    inputs.prebuild(layout, layout.upload_bytes(), &witness);

    let trace = narrow(&witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let suffix = ConstantSuffix::of_reader(&reader, witness.cycle_count());
    let expected =
        expand_prefix_on_model(&witness, witness.bits(), &reader, &shape, suffix).unwrap();
    let geometry = &expected.launch.geometry;
    let limits = layout
        .limits(geometry, code.len(), fits(&shape).unwrap().upload_bytes())
        .unwrap();
    let other = fixture(Program::ByteCopy, mask_63(), 11);
    let other_reader = narrow(&other).reader();
    assert!(inputs
        .take_prebuilt(other.bits(), &other_reader, &origin, geometry, limits)
        .is_none());
    let take = || inputs.take_prebuilt(witness.bits(), &reader, &origin, geometry, limits);
    assert_eq!(take().unwrap().input, expected.input);
    assert!(take().is_none());
}

// keep: (c) a pending expansion transfers the same input once and drains on abandonment
#[test]
fn pending_expansion_owns_only_the_current_rows() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let inputs = StreamInputs::new(Arc::from(code), &TraceOrigin::new(witness.layout(), code));
    let rows = witness.bits();
    let before = (Arc::strong_count(rows), Arc::weak_count(rows));
    inputs.start_prebuild(layout, &witness, 1, false);
    let job = inputs.take_pending(rows).unwrap();
    assert!(inputs.take_pending(rows).is_none());
    let built = job.finish().unwrap().unwrap();
    inputs.prebuild(layout, layout.upload_bytes(), &witness);
    assert_eq!(built.input, inputs.take_prepared(rows).unwrap().input);
    drop(built);
    inputs.start_prebuild(layout, &witness, 1, false);
    assert!(inputs.take_pending(&Arc::from(rows.as_ref())).is_none());
    assert_eq!((Arc::strong_count(rows), Arc::weak_count(rows)), before);
}

// keep: (b) equal row contents from another allocation cannot identify the reader
#[test]
fn prebuild_rejects_unpaired_rows() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let inputs = StreamInputs::new(Arc::from(code), &TraceOrigin::new(witness.layout(), code));
    let reader = narrow(&witness).reader();
    let build = |rows| inputs.build_input(layout, layout.upload_bytes(), rows, &reader);
    let copy = Arc::from(witness.bits().as_ref());
    assert!(build(witness.bits()).is_some());
    assert!(build(&copy).is_none());
}

// keep: (b) both commit failure and oracle abandonment release input with live rows
#[test]
fn abandoned_commit_releases_prebuild() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let inputs = StreamInputs::new(Arc::from(code), &TraceOrigin::new(witness.layout(), code));
    let rows = witness.bits();
    let before = Arc::weak_count(rows);
    for committed in [false, true] {
        inputs.prebuild(layout, layout.upload_bytes(), &witness);
        let built = inputs.take_prepared(rows).unwrap();
        let owner = committed.then(|| inputs.bind_prebuilt(built));
        assert_eq!(Arc::weak_count(rows), before + usize::from(committed));
        drop(owner);
        assert_eq!(Arc::weak_count(rows), before);
        assert!(inputs.take_prepared(rows).is_none());
    }
}

// keep: (a) the reference kernel reproduces the CPU's trace words and bytecode index for every test program under RV64I and mask 63, across segments
#[test]
fn expansion_reproduces_the_cpu_words() {
    // 2,048 cycles: two segments of 1,024.
    let log_t = 11;
    for configuration in [Configuration::RV64I, mask_63()] {
        for program in PROGRAMS {
            let witness = fixture(program, configuration, log_t);
            let truth = Truth::of(&witness);
            let shape = shape_for(&witness, ample(&witness));
            let rows = witness.bits();
            let expanded = expand_on_model(&witness, rows, &truth, &shape).unwrap();
            let geometry = &expanded.launch.geometry;
            let via_reader = ExpandInput::build(
                geometry,
                HostRows(rows, geometry.cycles),
                static_table(witness.bytecode().rows()).unwrap(),
                &narrow(&witness).reader(),
                Limits {
                    tape: usize::MAX,
                    patches: usize::MAX,
                },
            )
            .unwrap();
            assert_eq!(via_reader, expanded.input);
            let case = format!("{} {configuration:?}", program.name());
            assert_eq!(expanded.launch.geometry.segments(), 2, "{case}");
            assert_matches(&expanded, &truth, &case);
            // The register replay, the RAM carry and the decoded words need no
            // patch; the tape holds only reads that differ from the carry.
            assert_eq!(patches_by_word(&expanded.input), [0; MAX_WORDS], "{case}");
            assert!(expanded.input.tape.len() < witness.cycle_count(), "{case}");
        }
    }
}

// keep: (a) every configuration with its own word count and chunk geometry expands to the CPU's words, including a trace shorter than a segment
#[test]
fn every_configuration_expands_to_the_cpu_words() {
    let (rv64i, m) = (Configuration::RV64I, Configuration::RV64I.with(Addon::M));
    for configuration in [
        rv64i,
        m.with(Addon::Zicclsm),
        rv64i.with(Addon::Xgf128),
        rv64i.with(Addon::Xkeccak),
        m.with(Addon::Xbigint),
        mask_63(),
    ] {
        let witness = fixture(Program::CountingLoop, configuration, 7);
        let truth = Truth::of(&witness);
        let shape = shape_for(&witness, ample(&witness));
        let expanded = expand_on_model(&witness, witness.bits(), &truth, &shape).unwrap();
        let case = format!("{configuration:?}");
        let words = if configuration.zicclsm() { 8 } else { 6 };
        assert_eq!(expanded.words.len(), words, "{case}");
        assert_eq!(expanded.launch.geometry.segment(), 128, "{case}");
        assert_matches(&expanded, &truth, &case);
    }
}

// keep: (c) the bulk row decode equals the layout's parity decode, for one-hot digits and for rows that store several indicators
#[test]
fn indices_decode_as_the_layout_does() {
    for (configuration, scramble) in [Configuration::RV64I, mask_63()]
        .into_iter()
        .flat_map(|configuration| [(configuration, 0), (configuration, 0x9e37_79b9_7f4a_7c15)])
    {
        let witness = fixture(Program::ByteCopy, configuration, 7);
        let layout = witness.layout();
        assert_eq!(layout.log_sheets(), 0);
        let cycles = witness.cycle_count();
        let mut rows = witness.bits().to_vec();
        for (at, word) in (1_u64..).zip(rows.as_flattened_mut()) {
            *word ^= at.wrapping_mul(scramble);
        }
        let geometry = Geometry::new(layout, cycles, rows.len()).unwrap();
        let decoded = |chunks: &[u32]| {
            let mut out = Vec::new();
            decode(chunks, HostRows(&rows, cycles), &(3..cycles), &mut out);
            out
        };
        let rows = &rows[3..];
        let defined = |index: &dyn Fn(&BitsRow) -> u64| rows.iter().map(index).collect::<Vec<_>>();
        assert_eq!(
            decoded(&geometry.bytecode),
            defined(&|row| layout.bytecode_index(row))
        );
        assert_eq!(
            decoded(&geometry.ram),
            defined(&|row| layout.ram_index(row))
        );
        assert_eq!(
            decoded(&geometry.pos),
            defined(&|row| layout.pos(row).into())
        );
    }
}

// keep: (c) over several parallel blocks, the tape holds exactly the RAM reads that differ from the latest index-0 read, segments without one included, and registers carry over without patches
#[test]
fn ram_carries_cross_segments_and_blocks() {
    let witness = fixture(Program::LongCountingLoop, Configuration::RV64I, 14);
    let mut truth = Truth::of(&witness);
    let mut rows = witness.bits().to_vec();
    let (mut tape, mut carry) = (Vec::new(), 0);
    for (cycle, words) in truth.words.iter_mut().enumerate() {
        // No index-0 cycle in the first segment, inside a block, or first in a block.
        let elsewhere = [0, 3, 8].contains(&(cycle / SEGMENT));
        let value = if cycle < 5000 { 7 } else { 22 };
        if elsewhere {
            witness
                .layout()
                .write_ram_index(&mut rows[cycle], 5)
                .unwrap();
        }
        let read = if elsewhere && cycle % 2 == 0 {
            cycle as u64
        } else {
            value
        };
        words[3] = read;
        // The first index-0 read is its own segment's starting carry.
        carry = if cycle == SEGMENT { read } else { carry };
        if read != carry {
            tape.push(read);
        }
        carry = if elsewhere { carry } else { read };
    }
    let shape = shape_for(&witness, ample(&witness));
    for start in [None, Some(9 * SEGMENT + 64)] {
        let suffix = start.map(|start| ConstantSuffix {
            start,
            words: truth.words[start],
            index: truth.index[start],
        });
        let expanded =
            expand_prefix_on_model(&witness, &rows, &|cycle| truth.get(cycle), &shape, suffix)
                .unwrap();
        assert_matches(&expanded, &truth, "RAM carries");
        let input = &expanded.input;
        assert_eq!((&input.tape, input.patch_count()), (&tape, 0));
        let checkpoints = input.checkpoints.as_chunks::<CHECKPOINT_WORDS>().0;
        let carries: Vec<_> = checkpoints[..10].iter().map(|words| words[32]).collect();
        assert_eq!(carries, [0, 7, 7, 7, 7, 22, 22, 22, 22, 22]);
    }
    // Head reads count against the tape limit, and the last block's patch against its own.
    rows[16000][0] ^= 1;
    let build = |tape, patches| {
        let geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).unwrap();
        let statics = static_table(witness.bytecode().rows()).unwrap();
        let host = HostRows(&rows, geometry.cycles);
        let truth = |cycle| truth.get(cycle);
        ExpandInput::build(&geometry, host, statics, &truth, Limits { tape, patches }).err()
    };
    let limit = tape.len() - 1;
    assert_eq!(build(limit, usize::MAX), Some(Declined::Tape { limit }));
    assert_eq!(build(tape.len(), 0), Some(Declined::Patches { limit: 0 }));
}

// keep: (a) family growth sheets after the trace's rows leave the expansion unchanged
#[test]
fn growth_sheets_after_the_trace_are_ignored() {
    let witness = fixture(Program::ByteCopy, mask_63(), 9);
    let truth = Truth::of(&witness);
    let native = witness.bits();
    let mut staged = native.to_vec();
    staged.extend(vec![[u64::MAX; 4]; witness.cycle_count()]);
    let shape = shape_with(&witness, staged.len(), ample(&witness));
    let expanded = expand_on_model(&witness, &staged, &truth, &shape).unwrap();
    assert_matches(&expanded, &truth, "growth sheet");
    assert_eq!(patches_by_word(&expanded.input), [0; MAX_WORDS]);
}

// keep: (e) rows that disagree with the CPU's words still expand to the CPU's words, through patches
#[test]
fn rows_that_disagree_with_the_cpu_are_patched() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let truth = Truth::of(&witness);
    let shape = shape_for(&witness, ample(&witness));
    let mut rows = witness.bits().to_vec();
    // Corrupt the `Inc` of two cycles, one in each segment.
    for cycle in [5, 1500] {
        rows[cycle][0] ^= 1 << 7;
    }
    let reader = narrow(&witness).reader();
    let expanded = expand_prefix_on_model(&witness, &rows, &reader, &shape, None).unwrap();
    assert_matches(&expanded, &truth, "corrupted Inc");
    assert!(patches_by_word(&expanded.input)[5] >= 2);
}

// keep: (b) store-heavy continuation cuts fit expansion even above the ordinary tape limit.
#[test]
fn continuation_expands_store_heavy_cut() {
    let log_t = 8;
    let words = vec![
        asm::auipc(5, 0),
        asm::addi(5, 5, 64),
        asm::addi(3, 0, 80),
        asm::addi(4, 4, 1),
        asm::sd(5, 4, 0),
        asm::bne(4, 3, -8),
        asm::jolt_success(),
    ];
    let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
        Program::ShiftXor,
        log_t,
        words,
        0,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    let bytecode_rows = witness.bytecode().rows().len();
    let expand = ExpandCapacity::for_trace(log_t.into(), false, bytecode_rows);
    let truth = Truth::of(&witness);
    let rows = witness.bits();
    let geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).unwrap();
    assert!(matches!(
        ExpandInput::build(
            &geometry,
            HostRows(rows, geometry.cycles),
            static_table(witness.bytecode().rows()).unwrap(),
            &|cycle| truth.get(cycle),
            Limits {
                tape: expand.tape,
                patches: expand.patches,
            },
        ),
        Err(Declined::Tape { limit }) if limit == expand.tape
    ));
    let capacity = ExpandCapacity::for_continuation_fixture(log_t.into(), false, bytecode_rows);
    let shape = shape_for(&witness, capacity);
    let expanded = expand_on_model(&witness, rows, &truth, &shape).unwrap();
    assert!(expanded.input.tape.len() > expand.tape);
    assert_matches(&expanded, &truth, "store-heavy continuation");
}

// keep: (b) the scout's bounds hold at the expansion builder's tape and patch limits.
#[test]
fn native_rv64im_scout_expansion_bounds_cover_padding_seam() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let witness = fixture(Program::ByteCopy, configuration, 10);
    let mut truth = Truth::of(&witness);
    let mut padding = truth.index.len() - 1;
    while truth.index[padding - 1] == truth.index[padding] {
        padding -= 1;
    }
    let families = FamilyDescriptor::new(witness.layout(), 10, &[], &[]).unwrap();
    let bound = ExpansionCounts::native_rv64im_bound(&families, padding, false).unwrap();
    // A padded continuation keeps the real NextPC in the last admitted row.
    truth.words[padding - 1][4] ^= 1;
    let capacity = ExpandCapacity {
        tape: bound.tape_words,
        patches: bound.patches,
        ..ample(&witness)
    };
    let rows = witness.bits();
    let shape = shape_for(&witness, capacity);
    let expanded = expand_on_model(&witness, rows, &truth, &shape).unwrap();
    assert_eq!(expanded.input.patch_count(), 1);
    assert_matches(&expanded, &truth, "padded continuation boundary");
    let insufficient = shape_for(
        &witness,
        ExpandCapacity {
            patches: 0,
            ..capacity
        },
    );
    assert!(expand_on_model(&witness, rows, &truth, &insufficient).is_none());
}

// keep: (e) inputs larger than the declared capacity keep the CPU's words
#[test]
fn inputs_beyond_the_capacity_are_declined() {
    let witness = fixture(Program::ByteCopy, Configuration::RV64I, 9);
    let truth = Truth::of(&witness);
    let full = expand_on_model(
        &witness,
        witness.bits(),
        &truth,
        &shape_for(&witness, ample(&witness)),
    )
    .unwrap();
    let tape = full.input.tape.len();
    assert!(tape > 1, "ByteCopy reads RAM");
    let small = ExpandCapacity {
        tape: tape - 1,
        ..ample(&witness)
    };
    let shape = shape_for(&witness, small);
    assert!(expand_on_model(&witness, witness.bits(), &truth, &shape).is_none());
    let short = ExpandCapacity {
        bytecode_rows: witness.bytecode().rows().len() - 1,
        ..ample(&witness)
    };
    assert!(expand_on_model(
        &witness,
        witness.bits(),
        &truth,
        &shape_for(&witness, short)
    )
    .is_none());
}

// keep: (e) the tape and patch capacities bound the item counts exactly, zero included: the builder stops before passing them and the launch ignores the padded allocations
#[test]
fn capacities_bound_the_tape_and_patches_exactly() {
    let witness = fixture(Program::ByteCopy, Configuration::RV64I, 9);
    let truth = Truth::of(&witness);
    let mut rows = witness.bits().to_vec();
    rows[5][0] ^= 1 << 7;
    let with = |tape, patches| ExpandCapacity {
        tape,
        patches,
        ..ample(&witness)
    };
    let run = |capacity| expand_on_model(&witness, &rows, &truth, &shape_for(&witness, capacity));
    let full = run(ample(&witness)).unwrap();
    let (tape, patches) = (full.input.tape.len(), full.input.patch_count());
    assert!(tape > 0 && patches > 0);
    assert!(run(with(tape, patches)).is_some());
    assert!(run(with(tape - 1, patches)).is_none());
    assert!(run(with(tape, patches - 1)).is_none());

    let geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).unwrap();
    let build = |tape, patches| {
        let statics = static_table(witness.bytecode().rows()).unwrap();
        let truth = |cycle| truth.get(cycle);
        let host = HostRows(&rows, geometry.cycles);
        ExpandInput::build(&geometry, host, statics, &truth, Limits { tape, patches })
    };
    assert_eq!(build(tape, patches).as_ref(), Ok(&full.input));
    let limit = tape - 1;
    assert_eq!(build(limit, patches), Err(Declined::Tape { limit }));
    let limit = patches - 1;
    assert_eq!(build(tape, limit), Err(Declined::Patches { limit }));

    // One tape word or one patch against a zero capacity, whose table still
    // allocates one word.
    let launches = |capacity, input: &ExpandInput| {
        let shape = shape_for(&witness, capacity);
        let plan = fits(&shape).unwrap();
        let at = whir::rows_offset(&plan, rows.len()).unwrap();
        let layout = shape.expand_layout().unwrap();
        layout.launch(&plan, at, geometry.clone(), input).is_some()
    };
    let one_word = ExpandInput {
        tape: full.input.tape[..1].to_vec(),
        patches: Vec::new(),
        ..full.input.clone()
    };
    assert!(!launches(with(0, 0), &one_word) && launches(with(1, 0), &one_word));
    let one_patch = ExpandInput {
        tape: Vec::new(),
        patches: full.input.patches[..2].to_vec(),
        ..full.input.clone()
    };
    assert!(!launches(with(0, 0), &one_patch) && launches(with(0, 1), &one_patch));
}

// keep: (e) the expanded trace is not Clone, so no handle to its tables outlives the session's lock into the opening, which may reuse their memory
#[test]
fn expanded_trace_handles_cannot_be_cloned() {
    // Ambiguous, and so a compile error, exactly when `ExpandedTrace: Clone`.
    trait Unique<Marker> {
        const UNIQUE: () = ();
    }
    impl<T> Unique<()> for T {}
    impl<T: Clone> Unique<u8> for T {}
    let () = <ExpandedTrace as Unique<_>>::UNIQUE;
}

// keep: (a) the kernel arguments carry the placed addresses, chunk tables and grid sizes
#[test]
fn arguments_carry_the_launch() {
    let witness = fixture(Program::CountingLoop, Configuration::RV64I, 11);
    let truth = Truth::of(&witness);
    let shape = shape_for(&witness, ample(&witness));
    let expanded = expand_on_model(&witness, witness.bits(), &truth, &shape).unwrap();
    let launch = &expanded.launch;
    let base = 1 << 40;
    let args = launch.args(base).unwrap();
    let offsets = &launch.offsets;
    assert_eq!(args.rows, base + offsets.rows);
    assert_eq!(args.tape, base + offsets.tape);
    assert_eq!(args.index, base + offsets.index);
    let placed: Vec<u64> = offsets.words[..6]
        .iter()
        .map(|offset| base + offset)
        .collect();
    assert_eq!(args.words[..6], placed[..]);
    assert_eq!(args.words[6..], [0, 0]);
    assert_eq!(
        (args.cycles, args.segment, args.word_count),
        (2048, 1024, 6)
    );
    assert_eq!((args.blocks, args.patch_blocks), (1, 0));
    let geometry = &launch.geometry;
    assert_eq!(args.bytecode_chunks as usize, geometry.bytecode.len());
    assert_eq!(
        &args.bytecode[..geometry.bytecode.len()],
        &geometry.bytecode[..]
    );
    assert_eq!(&args.ram[..geometry.ram.len()], &geometry.ram[..]);
    assert!(geometry.bytecode.len() <= MAX_CHUNKS);
    assert_eq!(args.statics_rows as usize, witness.bytecode().rows().len());
    // The patch grid covers every patch.
    let patched = ExpandLaunch {
        patch_count: 257,
        ..launch.clone()
    };
    assert_eq!(patched.args(base).unwrap().patch_blocks, 2);
}

fn committed(log_t: u32, records: Option<u32>) -> Shape {
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: log_t as usize,
        },
        ParameterSet::trace(1).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    let domains = records.map_or(Vec::new(), |shift| vec![log_t - shift]);
    let mut shape = Shape::new(log_t, 1, domains);
    shape.commit(&commit).unwrap();
    shape.outer(1 << (log_t - 12)).unwrap();
    shape
}

fn region(plan: &ArenaPlan, name: &str) -> u64 {
    plan.regions()
        .iter()
        .find(|(region, _)| region.name == name)
        .unwrap()
        .0
        .bytes
}

// keep: (a) at log T 26 the declared expansion replaces its estimate and the RV64I and mask-63 plans fit the device
#[test]
fn declared_expansion_fits_at_log_t_26() {
    let log_t = 26;
    for (name, records, zicclsm, words) in [("rv64i", None, false, 6), ("mask63", Some(2), true, 8)]
    {
        let mut shape = committed(log_t, records);
        let estimated = fits(&shape).unwrap();
        assert_eq!(region(&estimated, "trace.expand"), 68 << log_t, "{name}");
        shape
            .expand(ExpandCapacity::for_trace(log_t, zicclsm, 1 << 16))
            .unwrap();
        let plan = fits(&shape).unwrap();
        let layout = shape.expand_layout().unwrap();
        assert_eq!(region(&plan, "trace.expand"), 0, "{name}");
        assert_eq!(
            layout.resident_bytes(),
            (words * 8 + 4) << log_t,
            "{name}: resident words and index"
        );
        assert!(plan.bytes() <= DEVICE_BYTES, "{name}: {}", plan.bytes());
        // Only the compact inputs, live at OUTER, may grow the arena
        // past the words-only estimate.
        let inputs = layout.bytes() - layout.resident_bytes();
        assert!(inputs < 160 << 20, "{name}: {inputs}");
        assert!(plan.bytes() <= estimated.bytes() + inputs, "{name}");
        // Every input fits one pinned upload slot.
        let lens = layout.capacity().input_lens(1 << log_t).unwrap();
        assert!(
            lens.iter().all(|&len| len * 8 <= plan.upload_bytes()),
            "{name}"
        );
    }
}

// keep: (b) widening an expansion input also widens the pinned upload slot
#[test]
fn larger_tape_fits_the_planned_upload_slot() {
    let log_t = 18;
    let capacity = ExpandCapacity {
        tape: 1 << (log_t - 1),
        ..ExpandCapacity::for_trace(log_t, false, 64)
    };
    let mut shape = bare(log_t);
    shape.expand(capacity).unwrap();
    let plan = fits(&shape).unwrap();
    assert_eq!(plan.upload_bytes(), capacity.tape * size_of::<u64>());
}

fn bare(log_t: u32) -> Shape {
    Shape::new(log_t, 1, Vec::new())
}

// keep: (e) a shape declares expansion once, and a failed declaration withdraws its tables
#[test]
fn expansion_declares_once_and_failures_withdraw() {
    let capacity = ExpandCapacity::for_trace(12, false, 64);
    let mut shape = bare(12);
    shape.expand(capacity).unwrap();
    let declared = fits(&shape).unwrap();
    assert_eq!(shape.expand(capacity), Err(ExpandRefusal::Declared));
    assert_eq!(fits(&shape).unwrap().tables, declared.tables);

    let mut shape = bare(12);
    let huge = ExpandCapacity {
        patches: usize::MAX / 4,
        ..capacity
    };
    assert!(matches!(shape.expand(huge), Err(ExpandRefusal::Plan(_))));
    assert!(shape.expand_layout().is_none());
    assert_eq!(
        fits(&shape).unwrap().tables,
        fits(&bare(12)).unwrap().tables
    );
    shape.expand(capacity).unwrap();
    assert_eq!(fits(&shape).unwrap().tables, declared.tables);
    assert_eq!(
        shape.expand_bytes(),
        Some(shape.expand_layout().unwrap().bytes())
    );
}

/// The device's expansion of `rows`, staged for the witness, read back.
#[cfg(feature = "cuda")]
fn device_expansion(
    witness: &BinaryJoltWitness,
    rows: &[BitsRow],
    truth: &Truth,
    use_suffix: bool,
) -> (Vec<Vec<u64>>, Vec<u32>) {
    use crate::CudaBackend;
    let mut shape = shape_for(witness, ample(witness));
    let ram_trace = shape.declare_memory_trace().unwrap();
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let ctx = session.context();
    let offset = whir::rows_offset(&ctx.device().plan, rows.len()).unwrap();
    let claimed = whir::stage_rows(ctx, offset, rows.len(), rows.as_flattened()).unwrap();
    let trace = narrow(witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let suffix = use_suffix.then(|| {
        let start = (reader.constant_tail().unwrap() + 2).next_power_of_two();
        assert!(start < witness.cycle_count());
        let poison = vec![F128::from_raw(u128::MAX); witness.cycle_count() / 2];
        drop(DeviceTable::from_host(ctx, ram_trace, &poison).unwrap());
        ConstantSuffix {
            start,
            words: truth.get(start).unwrap(),
            index: truth.index[start],
        }
    });
    let source = ExpandSource {
        layout: witness.layout(),
        bytecode: witness.bytecode().rows(),
        rows,
        claim: claimed.share(),
        cycles: witness.cycle_count(),
        ram_trace: Some(ram_trace),
        truth: &reader,
        suffix,
    };
    let expanded = expand(ctx, shape.expand_layout().unwrap(), source, None)
        .unwrap()
        .unwrap();
    let packed = expanded.ram_trace().unwrap().table().to_host().unwrap();
    let packed = packed.iter().flat_map(|field| {
        let bits = field.to_raw();
        [bits as u64, (bits >> 64) as u64]
    });
    for (cycle, word) in packed.enumerate() {
        let parts = reader.parts(cycle).unwrap();
        assert_eq!(word & !(1 << 63), parts.sources.ram_index, "cycle {cycle}");
        assert_eq!(word >> 63 != 0, parts.variant.is_store(), "cycle {cycle}");
    }
    let words = expanded
        .words
        .iter()
        .map(|table| table.to_host().unwrap())
        .collect();
    (words, expanded.index.to_host().unwrap())
}

// keep: (a) device expansion matches CPU words, bytecode indices and RAM inputs under RV64I and mask 63, including patched traces and constant tails
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_expansion_matches_the_cpu_words() {
    for configuration in [Configuration::RV64I, mask_63()] {
        for (program, corrupt, use_suffix) in PROGRAMS.iter().map(|&p| (p, false, false)).chain([
            (Program::ByteCopy, true, false),
            (Program::ByteCopy, false, true),
        ]) {
            let witness = fixture(program, configuration, 12);
            let truth = Truth::of(&witness);
            let modified = corrupt.then(|| {
                let mut rows = witness.bits().to_vec();
                rows[5][0] ^= 1 << 7;
                rows
            });
            let rows = modified.as_deref().unwrap_or(witness.bits());
            let (words, index) = device_expansion(&witness, rows, &truth, use_suffix);
            let case = format!("{} {configuration:?} corrupt {corrupt}", program.name());
            for (word, values) in words.iter().enumerate() {
                for (cycle, &value) in values.iter().enumerate() {
                    assert_eq!(
                        value, truth.words[cycle][word],
                        "{case}: word {word} cycle {cycle}"
                    );
                }
            }
            assert_eq!(index, truth.index, "{case}");
        }
    }
}

/// The CPU backend, recording how many rows the proof commits.
#[cfg(feature = "cuda")]
#[derive(Default)]
struct RowsProbe(Cell<usize>);

#[cfg(feature = "cuda")]
impl ProvingBackend for RowsProbe {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        self.0.set(rows.host().len());
        CpuBackend.commit_trace(commit, rows, transcript, execution)
    }
}

/// The bytes of a verified proof of `program` through `proving`.
#[cfg(feature = "cuda")]
fn proof_bytes(
    program: Program,
    configuration: Configuration,
    log_t: u8,
    proving: &impl ProvingBackend,
) -> Result<Vec<u8>, BinaryJoltProverError> {
    use binary_jolt_prover::backend::BinaryJoltBackend;
    use binary_jolt_prover::prover::prove_owned;
    use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
    let words = program.words();
    let (statement, preprocessing, witness, _) = program_words_fixture_with_facts::<WhirBits>(
        program,
        log_t,
        words,
        3,
        ProgramMode::Committed,
        configuration,
    );
    let backend = BinaryJoltBackend::optimized();
    let proof = prove_owned(
        &preprocessing,
        &statement,
        witness,
        &backend,
        proving,
        |_| {},
    )?;
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    Ok(proof)
}

// keep: (a) supported proofs match the CPU and release the expansion at opening, while mask 63 fails before device work
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn session_with_expansion_proves_the_cpu_bytes() {
    use crate::{CapabilityMiss, CudaBackend, CudaError, DeviceWork};
    use std::error::Error as StdError;
    use std::iter;

    let log_t = 10;
    for configuration in [
        Configuration::RV64I,
        Configuration::RV64I.with(Addon::M),
        mask_63(),
    ] {
        let witness = fixture(Program::ByteCopy, configuration, log_t);
        let probe = RowsProbe::default();
        let cpu = proof_bytes(Program::ByteCopy, configuration, log_t, &probe).unwrap();
        let mut shape = shape_with(&witness, probe.0.get(), ample(&witness));
        shape.outer(1 << log_t).unwrap();
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let device = proof_bytes(Program::ByteCopy, configuration, log_t, &session);
        if configuration == mask_63() {
            let error = device.err();
            let cause = error.as_ref().and_then(|err| {
                iter::successors(Some(err as &dyn StdError), |&e| e.source()).find_map(|e| {
                    e.downcast_ref::<CapabilityMiss>().or_else(|| {
                        match e.downcast_ref::<CudaError>() {
                            Some(CudaError::Capability(miss)) => Some(miss),
                            _ => None,
                        }
                    })
                })
            });
            assert_eq!(
                cause,
                Some(&CapabilityMiss::Configuration { configuration }),
                "{error:?}"
            );
            assert_eq!(session.expansions(), 0);
            assert_eq!(session.device_work(), DeviceWork::default());
            continue;
        }
        let device = device.unwrap();
        assert_eq!(device, cpu, "{configuration:?}");
        assert_eq!(session.expansions(), 1, "{configuration:?}");
        assert!(
            session.with_expanded_trace(|_| ()).is_none(),
            "released at the opening"
        );
    }
}

// keep: (b) zero patch capacity exposes faulty warp and segment lookback on the raw device path.
#[cfg(feature = "test-utils")]
#[test]
#[cfg_attr(
    feature = "cuda",
    ignore = "requires native CUDA; selected by the native inventory"
)]
fn zicclsm_raw_delays_need_no_patches() {
    use crate::device::replay::tests::crossings::looping;
    let case = looping(400);
    let t = case.t();
    let expected = case.expected();
    let rows = expected.bits.as_chunks::<4>().0;
    let mut shape = Shape::new(t.ilog2(), 1, Vec::new());
    shape
        .expand(ExpandCapacity {
            zicclsm: true,
            bytecode_rows: case.bytecode.rows().len(),
            tape: t,
            patches: 0,
        })
        .unwrap();
    let truth = |i: usize| {
        let address = i.checked_sub(1).map_or(0, |j| {
            (case.layout.ram_index(&rows[j]) << 3) ^ u64::from(case.layout.pos(&rows[j]) & 7)
        });
        let ft2 = i.checked_sub(2).map_or(0, |j| {
            case.bytecode.rows()[case.facts[j].bytecode_index as usize].fall_through_pc
        });
        Some(std::array::from_fn::<_, 8, _>(|k| match k {
            6 => address,
            7 => ft2,
            _ => expected.replay[k * t + i],
        }))
    };
    #[cfg(not(feature = "cuda"))]
    let columns = expand_rows_on_model(
        Geometry::new(&case.layout, t, rows.len()).unwrap(),
        case.bytecode.rows(),
        rows,
        &truth,
        &shape,
    )
    .unwrap()
    .words;
    #[cfg(feature = "cuda")]
    let columns = {
        use crate::CudaBackend;
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let ctx = session.context();
        let offset = whir::rows_offset(&ctx.device().plan, t).unwrap();
        let claimed = whir::stage_rows(ctx, offset, t, &expected.bits).unwrap();
        let trace = expand(
            ctx,
            shape.expand_layout().unwrap(),
            ExpandSource {
                layout: &case.layout,
                bytecode: case.bytecode.rows(),
                rows,
                claim: claimed.share(),
                cycles: t,
                ram_trace: None,
                truth: &truth,
                suffix: None,
            },
            None,
        )
        .unwrap()
        .unwrap();
        trace
            .words
            .iter()
            .map(|table| table.to_host().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(columns.len(), 8);
    for (k, values) in columns.iter().enumerate() {
        assert_eq!(values.len(), t);
        for (i, &value) in values.iter().enumerate() {
            assert_eq!(value, truth(i).unwrap()[k], "cycle {i} word {k}");
        }
    }
}

// keep: (a) descriptor-only stream expansion bounds cover full-cycle tapes, padding seams, and GfMultiply pair writes
#[test]
fn stream_descriptor_bound_covers_canonical_and_gf_cuts() {
    use binary_jolt_verifier::key::FamilyEntry;

    let configuration = mask_63();
    let layout = Layout::new_with_configuration(16, 20, 0, configuration).unwrap();
    let empty = FamilyDescriptor::new(&layout, 26, &[], &[]).unwrap();
    let stream = ExpandCapacity::for_stream_descriptors(26, true, 1 << 16, &[&empty]);
    assert_eq!(stream.tape, 1 << 26);
    assert_eq!(stream.patches, 1);
    for tape in [21_547_322, 24_560_759] {
        assert!(stream.holds(ExpandCapacity {
            zicclsm: true,
            bytecode_rows: 1 << 16,
            tape,
            patches: 0,
        }));
    }

    let entries = FamilyEntry::of(configuration);
    let exponents: Vec<u8> = FamilyEntry::exponent_slots(&entries)
        .map(|(entry, _)| {
            if entry.kind == FamilyKind::GfMultiply.code() {
                2
            } else {
                0
            }
        })
        .collect();
    let gf_cut = FamilyDescriptor::new(&layout, 12, &entries, &exponents).unwrap();
    let with_gf = ExpandCapacity::for_stream_descriptors(12, true, 64, &[&gf_cut]);
    assert_eq!(with_gf.tape, 1 << 12);
    assert_eq!(with_gf.patches, 1 + 2 * 3 * (SEGMENT - 1));
    assert_eq!(
        ExpandCapacity::for_trace(12, true, 64).covering(with_gf),
        with_gf
    );
}

// keep: (c) commit-staged expansion inputs stay disjoint from WHIR commit regions and release leases on drop
#[cfg(not(feature = "cuda"))]
#[test]
fn commit_staged_expansion_inputs_stay_disjoint_and_release_leases() {
    use crate::device::budget::fits_regenerating;
    use crate::device::Device;

    let (_, preprocessing, witness, _) = program_words_fixture_with_facts::<WhirBits>(
        Program::ByteCopy,
        10,
        Program::ByteCopy.words(),
        3,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    let families = FamilyDescriptor::new(witness.layout(), 10, &[], &[]).unwrap();
    let geometry = BitsGeometry {
        log_rows: families.placement().log_rows(),
    };
    let statics = preprocessing.verifier().program().metadata().geometry;
    let commit = CheckedCommitShape::trace(
        geometry,
        ParameterSet::default(),
        TraceOpening::Committed { statics },
    )
    .unwrap()
    .with_hash_suite(preprocessing.hash_suite());
    let shape = Shape::rv64i(&preprocessing, &families, &commit, ample(&witness), 64).unwrap();
    let layout = shape.expand_layout().unwrap();
    assert!(layout.can_stage_at_commit());

    for plan in [fits(&shape).unwrap(), fits_regenerating(&shape).unwrap()] {
        let commit_regions: Vec<_> = plan
            .regions()
            .iter()
            .filter(|(region, _)| {
                region.bytes != 0 && region.first <= COMMIT && COMMIT <= region.last
            })
            .map(|&(region, offset)| (offset, offset + region.bytes))
            .collect();
        for id in layout.inputs.into_iter().skip(2).chain(layout.updates) {
            let table = &plan.tables[id.index];
            let start = table.offset;
            let end = start + table.len as u64 * 8;
            for &(r_start, r_end) in &commit_regions {
                assert!(end <= r_start || r_end <= start);
            }
        }
    }

    let ctx = Device::emulated(&shape).unwrap().begin().unwrap();
    let code = witness.bytecode().rows();
    let origin = TraceOrigin::new(witness.layout(), code);
    let stream = Arc::new(StreamInputs::new(Arc::from(code), &origin));
    let reader = narrow(&witness).reader();
    let upload = ctx.device().plan.upload_bytes();
    let built = stream.build_input(layout, upload, witness.bits(), &reader);
    let mut prebuilt = built.unwrap();
    prebuilt.stage_on(&ctx, layout, &stream);
    assert!(prebuilt.staged.is_some());
    assert!(matches!(
        ctx.reserve(layout.inputs[3], 1),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    let owner = stream.bind_prebuilt(prebuilt);
    stream.release_staged(&ctx);
    assert!(ctx.reserve(layout.inputs[3], 1).is_ok());
    drop(owner);
}
