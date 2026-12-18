use super::super::append_rules;
use super::joint_test::{check_joint, Mode};
use super::replay::{fixture_identity, Population, ReplayLayout, Replayed};
use super::source::{
    ReplayChecks, ReplayTrace, ScatterArgs, Slab, SourceRanges, SourceTables, REPLAY_COMPLETE,
};
use super::*;
use crate::device::schedule::ram::output::pack_words;
use crate::device::Device;
use binary_jolt_arith::{Addon, Configuration, Layout as ProgramLayout, PortBytecode, PortFixture};
use binary_jolt_isa::{BigintFlavour, KeccakCall};
use binary_jolt_prover::test_programs::{program_fixture, Program};
use binary_jolt_verifier::statement::CheckedInputs;
use common::constants::RAM_START_ADDRESS;
use std::error::Error;
use std::ops::Range;

const T: usize = 512;
const SCRATCH: usize = 2_600_000;

#[cfg(feature = "cuda")]
extern "C" {
    fn binary_jolt_z_mixed_replay(
        args: *const ScatterArgs,
        columns: *const [u64; 7],
        stream: Handle,
    ) -> Status;
}
#[cfg(not(feature = "cuda"))]
unsafe fn binary_jolt_z_mixed_replay(
    _: *const ScatterArgs,
    _: *const [u64; 7],
    _: Handle,
) -> Status {
    ERROR_NO_DEVICE
}

// Each writing lane has one constant output term. The two partitions
// have different lane widths and independently allocated directories.
fn virtual_prefix() -> Vec<F128> {
    let pair = |lo: usize, hi: usize| F128::from_raw(lo as u128 | ((hi as u128) << 64));
    let mut fields = vec![F128::default(); 4 + 3 * 4 + 2 * 32];
    for (slot, first, lanes, ports) in [(0, 4, 4, &[4, 4, 4][..]), (1, 16, 32, &[25, 17][..])] {
        fields[slot] = pair(first, lanes | (ports.len() << 16));
        for (port, &width) in ports.iter().enumerate() {
            for lane in 0..width {
                fields[first + port * lanes + lane] = pair(fields.len(), fields.len() + 2);
                fields.extend([pair(0, 1 << 16), pair(5 + 32 * port + lane, 0)]);
            }
        }
    }
    fields
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scenario {
    Mixed,
    Empty,
    Sponge,
}

impl Scenario {
    pub(super) fn live(self, slot: usize) -> bool {
        self == Self::Mixed || (self == Self::Sponge && slot == 1)
    }

    pub(super) fn families(self) -> usize {
        if self == Self::Mixed {
            4
        } else {
            2
        }
    }
}

pub(super) fn plans(
    bits: usize,
    scenario: Scenario,
) -> Result<(RamPortPlan, ReplayPlan), Box<dyn Error>> {
    checked_plans(bits, scenario, None)
}

pub(super) fn checked_plans(
    bits: usize,
    scenario: Scenario,
    bigint: Option<BigintFlavour>,
) -> Result<(RamPortPlan, ReplayPlan), Box<dyn Error>> {
    let (statement, pp, witness) = program_fixture(Program::CountingLoop, 6);
    let mut config = Configuration::RV64I.with(Addon::Xkeccak);
    let calls = [KeccakCall::Sha3_256_64, KeccakCall::KeccakFXor];
    let mut words = calls.map(KeccakCall::word).to_vec();
    let mut exponents = calls
        .map(|call| (RamPortPlan::family(PortCall::Keccak(call)), 1))
        .to_vec();
    if let Some(b) = bigint {
        config = config.with(Addon::Xbigint);
        words.push(b.word());
        exponents.push((RamPortPlan::family(PortCall::Bigint(b)), 1));
    }
    let fixture = PortFixture::new(config).ok_or_else(invalid)?;
    let layout = ProgramLayout::new_with_configuration(8, 6, 0, config).map_err(|_| invalid())?;
    let source = words
        .iter()
        .enumerate()
        .map(|(i, &word)| {
            fixture
                .decoder()
                .decode_instruction(word, RAM_START_ADDRESS + 4 * i as u64, false)
                .map_err(|_| invalid())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let code = PortBytecode::preprocess(&source, &layout, fixture).map_err(|_| invalid())?;
    let crossings = Family::ALL.map(|f| (f, 0));
    let checked = CheckedInputs::of_statement(
        pp.verifier(),
        &statement,
        witness.trace_exponent()?,
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )?
    .with_port_plan(&code, &exponents)?
    .with_straddle_plan(if scenario == Scenario::Mixed {
        &crossings
    } else {
        &[]
    })?;
    let plan = checked.port_plan();
    let mut rules = Vec::new();
    for (slot, family) in plan.families().iter().enumerate() {
        append_rules(&mut rules, &family.lowering, slot, 0)?;
    }
    let populations = rules
        .iter()
        .map(|r| Population {
            family: r[1] as usize,
            flag: r[7] as usize,
            live: usize::from(scenario.live(r[1] as usize) && (r[2] == 0 || r[7] == 0)),
        })
        .collect::<Vec<_>>();
    let replay = ReplayPlan::from_rules(9, bits, plan, rules, &populations)?;
    Ok((plan.clone(), replay))
}

pub(super) fn port_layout(
    shape: &mut Shape,
    plan: &RamPortPlan,
    replay: &ReplayPlan,
    capacity: usize,
) -> Result<Layout, ScheduleError> {
    let bits = replay.dimensions().1;
    let rules = replay.recipes().to_vec();
    Layout::from_rules(shape, bits, plan, rules, replay.counts(), capacity)
}

pub(super) fn source<'a>(
    rows: u64,
    prefixes: &'a DeviceTable<u32>,
    tables: [Option<&'a DeviceTable<u64>>; 3],
) -> (SourceRanges, SourceTables<'a>) {
    let [words, calls, changes] = tables.map(|t| t.map_or(0, DeviceTable::len) as u64);
    let slab = |words| Slab { first: 0, words };
    let [tape, ports, posts] = tables.map(slab);
    let ranges = SourceRanges {
        rows: 0..rows,
        tape: 0..words,
        ports: 0..calls / 3,
        posts: 0..changes,
        x32: 0,
    };
    let inputs = SourceTables {
        tape,
        overflow: slab(None),
        ports,
        posts,
        prefixes,
    };
    (ranges, inputs)
}

// keep: (c) The joint fixture uses the verifier's occupied ordering and both store lanes.
#[test]
fn mixed_program_matches_admitted_streams() -> Result<(), Box<dyn Error>> {
    for bits in [8, 21] {
        let (plan, replay) = plans(bits, Scenario::Mixed)?;
        let counts = replay.counts();
        assert_eq!(
            (counts.occurrences, counts.writers, counts.writer_groups),
            (58, 31, 3)
        );
        assert_eq!(replay.cycle_maps(), [true, true]);
        assert_eq!(plan.accessors().count(), 4);
        assert_eq!(
            replay.call(0, 0)?,
            PortCall::Keccak(KeccakCall::Sha3_256_64)
        );
        assert_eq!(replay.call(1, 1)?, PortCall::Keccak(KeccakCall::KeccakFXor));
        let _ = replay.overlay(virtual_prefix().len())?;
    }
    Ok(())
}

// keep: (b) The bounded driver reserves protection for both writers even without crossings.
#[test]
fn empty_native_layouts_preserve_declared_writers() -> Result<(), Box<dyn Error>> {
    for (scenario, groups, occurrences, writers) in
        [(Scenario::Empty, 0, 0, 0), (Scenario::Sponge, 1, 42, 25)]
    {
        let (plan, replay) = plans(8, scenario)?;
        assert_eq!(plan.accessors().count(), 2);
        assert_eq!(replay.cycle_maps(), [false; 2]);
        assert_eq!(replay.rank_range(0)?, 0..0);
        assert_eq!(replay.rank_range(1)?, 0..groups);
        let c = replay.counts();
        assert_eq!((c.families, c.writer_families, c.protected), (2, 2, true));
        assert_eq!(
            (c.groups, c.writer_groups, c.occurrences, c.writers),
            (groups, groups, occurrences, writers)
        );
        let capacity = groups * virtual_prefix().len();
        let mut shape = Shape::new(9, 1, Vec::new());
        let layout = port_layout(&mut shape, &plan, &replay, capacity)?;
        assert_eq!(layout.records.is_some(), groups != 0);
    }
    Ok(())
}

// keep: (e) Declared crossings require a record even alongside empty Keccak partitions.
#[test]
fn empty_keccak_before_live_crossings() -> Result<(), Box<dyn Error>> {
    let (plan, original) = plans(8, Scenario::Mixed)?;
    let mut rows = original.population().to_vec();
    for p in &mut rows {
        if p.family < 2 {
            p.live = 0;
        }
    }
    let build = |rows: &[Population]| {
        ReplayPlan::from_rules(9, 8, &plan, original.recipes().to_vec(), rows)
    };
    let mixed = build(&rows)?;
    assert_eq!(mixed.rank_range(2)?, 0..1);
    assert_eq!(mixed.rank_range(3)?, 1..2);
    assert_eq!(
        (mixed.counts().writer_families, mixed.counts().writer_groups),
        (3, 1)
    );
    let _ = mixed.overlay(0)?;
    for family in [2, 3] {
        let mut missing = rows.clone();
        for p in &mut missing {
            if p.family == family {
                p.live = 0;
            }
        }
        assert!(build(&missing).is_err());
    }
    Ok(())
}

// keep: (d) A failed seam and its queued successor must expose distinct Keccak leases and RAM images.
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
fn native_mixed_replay_keccak_and_ram() -> Result<(), Box<dyn Error>> {
    super::replay::check_cached_projection()?;
    for bits in [8, 21] {
        mixed(bits, Scenario::Mixed)?;
    }
    for scenario in [Scenario::Empty, Scenario::Sponge] {
        mixed(8, scenario)?;
    }
    Ok(())
}

pub(super) const CALLS: [(usize, &[Range<usize>], usize); 2] =
    [(1, &[3..7, 21..25, 7..11], 4), (2, &[7..32, 9..26], 25)];

pub(super) fn delta(cycle: usize, lane: usize) -> u64 {
    ((cycle * 131 + lane) as u64).rotate_left(58)
}

fn mixed(bits: usize, scenario: Scenario) -> Result<(), Box<dyn Error>> {
    let crossings = scenario == Scenario::Mixed;
    let initial: [u64; 256] = std::array::from_fn(|i| i as u64 * 131);
    let mut image = initial;
    let mut tape = vec![initial[7]];
    if crossings {
        tape.push(initial[8]);
    }
    let mut calls = Vec::new();
    let mut posts = Vec::new();
    let mut payloads = [Vec::new(), Vec::new()];
    for (cycle, reads, writes) in CALLS {
        if !scenario.live(cycle - 1) {
            tape.push(image[0]);
            continue;
        }
        calls.extend([cycle as u64, posts.len() as u64, writes as u64]);
        let payload = &mut payloads[cycle - 1];
        for range in reads {
            payload.extend_from_slice(&image[range.clone()]);
        }
        tape.extend_from_slice(payload);
        for (lane, word) in image[7..7 + writes].iter_mut().enumerate() {
            let change = delta(cycle, lane);
            *word ^= change;
            posts.push(*word);
            payload.push(change);
        }
    }
    let crossing = [image[9], image[10]];
    tape.push(crossing[0]);
    if crossings {
        tape.push(crossing[1]);
        image[9] = (image[9] & 0x00ff_ffff_ffff_ffff) | (0xa7 << 56);
        image[10] = (image[10] & !255) | 0x5c;
    }
    tape.push(image[12]);
    image[12] = 0xacbd;
    let (plan, recipe) = plans(bits, scenario)?;
    let n = scenario.families();
    let mut checkpoints = vec![0; n];
    checkpoints.extend((0..n).map(|slot| u32::from(scenario.live(slot))));
    let mut shape = Shape::new(9, 1, Vec::new());
    let live = || 0..=MEMORY_VALUE + 1;
    let fields = (!calls.is_empty()).then(virtual_prefix);
    let capacity = fields.as_ref().map_or(0, Vec::len);
    let failed_layout = recipe.clone().declare(&mut shape, MEMORY_VALUE + 1)?;
    let truncated_layout = recipe.clone().declare(&mut shape, MEMORY_VALUE + 1)?;
    let mut pending = Vec::new();
    for mode in Mode::cases(bits) {
        let replay = recipe.clone().declare(&mut shape, MEMORY_VALUE + 1)?;
        let ports = port_layout(&mut shape, &plan, &recipe, capacity)?;
        pending.push((mode, replay, ports, shape.table::<F128>(512, live())?));
    }
    let tape_id = shape.table(tape.len(), live())?;
    let [ports_id, post_id] =
        [calls.len(), posts.len()].map(|n| (n != 0).then(|| shape.table(n, live())).transpose());
    let family_id = shape.table(checkpoints.len(), live())?;
    let initial_id = shape.table(128, live())?;
    let trace_id = shape.table(T / 2, live())?;
    let index_id = shape.table(T, live())?;
    let word_ids = [(); 8].map(|()| shape.table(T, live()));
    let stale_id = shape.table(T, live())?;
    let bits_id = shape.table(T * 4, live())?;
    let text_id = shape.table(40, live())?;
    let bit_id = shape.table(6, live())?;
    let old_bit_id = shape.table(6, live())?;
    let prefix_id = fields.map(|words| (shape.table(capacity, live()), words));
    let scratch_id = shape.table(SCRATCH, live())?;
    let data_id = shape.table::<F128>(896, live())?;
    let ctx = Device::new(0, &shape)?.begin()?;
    let scratch = ctx.reserve(scratch_id, SCRATCH)?;
    let incoming = DeviceTable::from_host(&ctx, initial_id, &pack_words(&initial))?;
    let truncated = IncomingImage::new(incoming.clone(), 255)?;
    let incoming = IncomingImage::new(incoming, 256)?;
    let tape = DeviceTable::from_host(&ctx, tape_id, &tape)?;
    let upload = |slot: Option<_>, data: &[u64]| {
        slot.map(|id| DeviceTable::from_host(&ctx, id, data))
            .transpose()
    };
    let ports = upload(ports_id?, &calls)?;
    let posts = upload(post_id?, &posts)?;
    let prefixes = DeviceTable::from_host(&ctx, family_id, &checkpoints)?;
    let mut indices = [5; T];
    indices[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
    let index = DeviceTable::from_host(&ctx, index_id, &indices)?;
    let mut addresses = [0; T];
    addresses[..5].copy_from_slice(&[7, 0, 0, 9, 12]);
    let mut stores = [false; T];
    stores[3] = crossings;
    stores[4] = true;
    let ram = RamTrace::upload(&ctx, trace_id, &addresses, &stores, bits, 9)?;
    let mut original = [0u64; T * 4];
    if crossings {
        original[1] = 1 << 6;
        original[13] = 1 << 6;
    }
    let original = DeviceTable::from_host(&ctx, bits_id, &original)?;
    let mut text = [
        [128, 132, 128, 0, 0, 0, 0x9103, 1],
        [132, 136, 132, 514, 0x000c_0b0a, 0, 0xc200_200b, 1],
        [136, 140, 136, 513, 0x000c_0b0a, 0, 0xc200_100b, 1],
        [140, 144, 140, 0, 0, 0, 0x0020_9023, 1],
        [144, 148, 144, 0, 0, 0, 0x0020_b023, 1],
    ];
    // Replace absent operations with aligned loads to x0 at the same RAM keys.
    for (row, slot) in text.iter_mut().zip([2, 0, 1, 3]) {
        if !scenario.live(slot) {
            row[3..7].copy_from_slice(&[0, 0, 0, 0xb003]);
        }
    }
    let text = DeviceTable::from_host(&ctx, text_id, text.as_flattened())?;
    let mut words = Vec::new();
    for id in word_ids {
        words.push(DeviceTable::from_host(&ctx, id?, &[0u64; T])?);
    }
    let delayed = if crossings {
        [63, 0, 0, 79, 96]
    } else {
        [56, 0, 0, 72, 96]
    };
    ctx.write_host_at(&words[TraceLayout::prev_address()], 1, &delayed)?;
    ctx.write_host_at(
        &words[TraceLayout::prev_ft2()],
        2,
        &[132, 136, 140, 144, 148],
    )?;
    let mut stale = words.clone();
    stale[TraceLayout::prev_address()] = DeviceTable::from_host(&ctx, stale_id, &[0; T])?;
    let draws = [3, 4, 5, 6, 7, 8].map(F128::from_raw);
    let bit = DeviceTable::from_host(&ctx, bit_id, &draws)?.into_read_only();
    let old_bit = DeviceTable::from_host(&ctx, old_bit_id, &draws)?.into_read_only();
    let fields = if let Some((id, words)) = prefix_id {
        Some(DeviceTable::from_host(&ctx, id?, &words)?.into_read_only())
    } else {
        None
    };
    let id = HistoryIdentity {
        address_bits: bits as u32,
        ..fixture_identity()
    };
    let launch = |layout: &ReplayLayout,
                  identity,
                  columns: &[DeviceTable<u64>],
                  image: &IncomingImage|
     -> Result<(u64, Replayed), ScheduleError> {
        let (ranges, inputs) = source(5, &prefixes, [Some(&tape), ports.as_ref(), posts.as_ref()]);
        let targets = layout.reserve(&ctx, identity)?;
        let invocation = targets.invocation();
        let order = targets.ordering();
        let scatter = targets.scatter(&ctx, identity, &ranges, inputs, image)?;
        let trace = ReplayTrace::fixture(&ram, &index, columns);
        let checks = ReplayChecks {
            original: &original,
            text: &text,
            pad_index: 5,
            pad_fall: 0,
            pos_start: 64,
            patches: None,
        };
        let mut output = [bits as u64; 7];
        for (dst, column) in output[..6].iter_mut().zip(&columns[..6]) {
            *dst = address(column);
        }
        let replay = scatter
            .enqueue(&ctx, trace, checks, [], |args, stream| {
                // SAFETY: the scatter leases all six trace outputs and both delay columns.
                unsafe { binary_jolt_z_mixed_replay(args, &raw const output, stream) }
            })?
            .finish()?;
        let leases = order.tables(&replay)?;
        assert!(leases[1]
            .lease
            .same_claim(&replay.history().failure().lease));
        assert_eq!(replay.history().identity(), identity);
        assert_eq!(replay.history().invocation(), invocation);
        Ok((invocation, replay))
    };
    let previous = HistoryIdentity {
        generation: id.generation.wrapping_sub(1),
        ..id
    };
    let (failed_invocation, failed) = launch(&failed_layout, previous, &stale, &incoming)?;
    let (_, short) = launch(&truncated_layout, previous, &words, &truncated)?;
    let mut attempts = Vec::new();
    for (mode, layout, ports, result) in &pending {
        let mut identity = id;
        if *mode != Mode::LateFailure {
            identity.generation += *mode as u64;
        }
        let (invocation, replay) = launch(layout, identity, &words, &incoming)?;
        attempts.push((*mode, ports, *result, invocation, replay));
    }
    let (_, _, _, invocation, replay) = attempts.last().ok_or_else(invalid)?;
    assert_ne!(initial[255], 0);
    assert_ne!(short.history().failure().to_host()?[0], 0);
    assert!(!replay
        .history()
        .matches_incoming(id, *invocation, &truncated));
    assert_ne!(failed.history().failure().to_host()?[0], 0);
    let counters = replay.history().failure().to_host()?;
    assert_eq!(counters[0], 0);
    assert_eq!(
        counters[1..=recipe.population().len()],
        recipe.expected()[..recipe.population().len()]
    );
    let headers = [[1 | (2 << 26), 3, 21, 7], [2 | (1 << 26), 7, 9, 0]];
    for partition in KeccakPartition::ALL {
        let header = headers[partition.index()];
        let payload = &payloads[partition.index()];
        if payload.is_empty() {
            assert!(failed.keccak(partition).is_none());
            assert!(replay.keccak(partition).is_none());
            continue;
        }
        let bad = failed.keccak(partition).ok_or_else(invalid)?;
        let good = replay.keccak(partition).ok_or_else(invalid)?;
        assert_ne!(bad.invocation(), good.invocation());
        let rejected = bad.completion().to_host()?;
        assert_ne!(rejected[1], 0);
        assert_eq!(rejected[2], 0);
        assert_ne!(bad.failure().to_host()?[0], 0);
        assert!(bad.tables(id).is_err());
        let (rejected_headers, rejected_words) = bad.tables(previous)?;
        assert!(rejected_headers.to_host()?.iter().all(|&v| v == 0));
        assert!(rejected_words.to_host()?.iter().all(|&v| v == 0));
        assert!(good.tables(previous).is_err());
        assert!(good
            .failure()
            .lease
            .same_claim(&replay.history().failure().lease));
        assert_eq!(
            good.completion().to_host()?,
            [id.generation, 0, REPLAY_COMPLETE, good.invocation()]
        );
        assert_eq!(good.failure().to_host()?[0], 0);
        let (headers, values) = good.tables(id)?;
        assert_eq!(headers.to_host()?, header);
        assert_eq!(values.to_host()?, *payload);
    }
    let history = replay.history();
    let inc = words[TraceLayout::inc_word()].to_host()?;
    let last = tape.to_host()?[tape.len() - 1] ^ image[12];
    let [lo, hi] = crossing;
    let store = [lo, hi, lo ^ image[9], hi ^ image[10]];
    let keys = [7u64 << 32, 3 | (9u64 << 32)];
    if crossings {
        for (slot, key, payload) in [(2, keys[0], &initial[7..9]), (3, keys[1], &store[..])] {
            for (attempt, valid) in [(&failed, false), (replay, true)] {
                let FamilyHistory::Crossing { keys, words, .. } = attempt.family(slot)? else {
                    return Err(invalid().into());
                };
                assert_eq!(keys.to_host()?, [if valid { key } else { 0 }]);
                let actual = words.to_host()?;
                if valid {
                    assert_eq!(actual, payload);
                } else {
                    assert_eq!(actual, vec![0; payload.len()]);
                }
            }
        }
        assert_eq!(inc[0], 0x1800);
        assert_eq!(inc[3..5], [0, last]);
        assert_eq!(history.crossing_dimensions(), [Some((0, 1)); 2]);
        for (mask, first) in history.masks().into_iter().zip([1, 8]) {
            assert_eq!(
                mask.ok_or_else(invalid)?.to_host()?,
                [first, 0, 0, 0, 0, 0, 0, 0]
            );
        }
    } else {
        assert_eq!(history.crossing_dimensions(), [None, None]);
        assert!(history.masks().iter().all(Option::is_none));
        assert_eq!(inc[..5], [0, 0, 0, 0, last]);
    }
    if bits == 8 {
        let (_, rejected) = failed.history().images(previous, failed_invocation)?;
        let (before, after) = history.images(id, *invocation)?;
        let expected = pack_words(&initial);
        assert_eq!(rejected.to_host()?, expected);
        assert_eq!(before.to_host()?, expected);
        assert_eq!(after.to_host()?, pack_words(&image));
    }
    let prefix_for = |history: &IndexedHistory| {
        fields.as_ref().map(|fields| IndexedPrefix {
            owner: Arc::clone(&history.retained),
            bit: bit.clone(),
            fields: fields.clone(),
        })
    };
    if let Some(prefix) = prefix_for(history) {
        assert!(!prefix.matches(history, &old_bit));
        assert!(IndexedPorts::from_router(
            failed.into_history(),
            previous,
            failed_invocation,
            bit.clone(),
            Some(prefix)
        )
        .is_err());
    }
    let mut outputs = [F128::default(); 512];
    // Both terminals must overwrite every declared share, including zeros.
    for start in [60, 80] {
        outputs[start..start + 2 * n].fill(F128::from_raw(1));
    }
    let programs = [
        super::joint_test::fixture_program(bits, scenario, false)?,
        super::joint_test::compile(0)?,
    ];
    let mut batches = Vec::new();
    for (mode, layout, result, invocation, replay) in attempts {
        let history = replay.into_history();
        let prefix = prefix_for(&history);
        let expected = history.identity();
        let indexed =
            IndexedPorts::from_router(history, expected, invocation, bit.clone(), prefix)?;
        let bind = |attempt, ports| {
            layout.bind_indexed(expected, attempt, &incoming, ports, programs.each_ref())
        };
        if mode == Mode::LateFailure {
            let (_, _, _, prior, _) = batches.last().ok_or_else(invalid)?;
            assert!(bind(*prior, indexed.clone()).is_err());
        }
        batches.push((
            mode,
            bind(invocation, indexed)?,
            expected,
            invocation,
            DeviceTable::from_host(&ctx, result, &outputs)?,
        ));
    }
    check_joint(
        &ctx, &batches, &ram, &incoming, &scratch, &initial, &image, &draws, data_id, scenario,
    )?;
    let (_, binding, _, attempt, _) = batches.last().ok_or_else(invalid)?;
    let projection = binding.indexed_projection(id, *attempt)?;
    if scenario.live(1) {
        assert_ne!(payloads[1].last().copied().ok_or_else(invalid)?, 0);
    }
    for (slot, payload) in [&payloads[0][..], &payloads[1], &initial[7..9], &store]
        .into_iter()
        .take(n)
        .enumerate()
    {
        if !scenario.live(slot) {
            continue;
        }
        let family = projection.family(slot)?;
        match family.headers().ok_or_else(invalid)? {
            RetainedHeaders::Call(t) => assert_eq!(t.to_host()?, headers[slot]),
            RetainedHeaders::Crossing(t) => assert_eq!(t.to_host()?, [keys[slot - 2]]),
        }
        assert_eq!(family.data().ok_or_else(invalid)?.to_host()?, payload);
    }
    Ok(())
}
