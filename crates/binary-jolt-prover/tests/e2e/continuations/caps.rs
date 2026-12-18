//! Chunk caps move cuts and nothing else, on both cutters and in the
//! proof-free cut pass.
use std::panic::{catch_unwind, AssertUnwindSafe};

use binary_jolt_arith::{family::work::WorkScope, KeccakCall};
use binary_jolt_isa::PortCycle;
use binary_jolt_prover::{
    continuation::{AdmittedCut, PlannedCut},
    error::CapacityError,
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::{
    advice::AdvicePolicy,
    hash_suite::HashSuite,
    join::group::{check_root, ContextKeys, GroupContext, GroupRequest},
};

use super::{groups::group_at, keccak::K5, *};
use crate::keccak_chunks::Fixture as KeccakFixture;

const M: Configuration = Configuration::RV64I.with(Addon::M);
const KECCAK: Configuration = Configuration::RV64I
    .with(Addon::Zicclsm)
    .with(Addon::Xkeccak);
const RAM_CAP: ChunkingError = ChunkingError::Capacity(CapacityError::Resource("log_K_ram"));
const UNCAPPED: ChunkCaps = ChunkCaps {
    log_T: None,
    log_K_ram: None,
    log_bitz_bits: None,
    family_rows: None,
    keccak_calls: None,
};

type Cuts = Result<Vec<PlannedCut>, ChunkingError>;

fn bitz(cap: u8) -> ChunkCaps {
    ChunkCaps {
        log_bitz_bits: Some(cap),
        ..UNCAPPED
    }
}

fn ram(cap: u8) -> ChunkCaps {
    ChunkCaps {
        log_K_ram: Some(cap),
        ..UNCAPPED
    }
}

fn same_error<T>(result: Result<T, ChunkingError>, expected: &ChunkingError) {
    match (result.err().as_ref(), expected) {
        (Some(ChunkingError::Capacity(a)), ChunkingError::Capacity(b)) => assert_eq!(a, b),
        (Some(ChunkingError::UnsupportedExecution), ChunkingError::UnsupportedExecution) => {}
        (actual, _) => panic!("expected {expected:?}, got {actual:?}"),
    }
}

fn ends(cuts: &[PlannedCut]) -> Vec<u64> {
    cuts.iter().map(|cut| cut.end).collect()
}

/// The geometry of a built chunk that starts at `end`, which moves to its last row.
fn describe(chunk: &ChunkWitness, end: &mut u64, total: usize) -> PlannedCut {
    let block = chunk.statement.continuation.as_ref();
    *end = block
        .and_then(Continuation::t_c)
        .map_or(total as u64, |t_c| *end + t_c);
    PlannedCut {
        end: *end,
        role: block.map_or(Role::Single, Continuation::role),
        log_K_ram: chunk.witness.layout().log_K_ram() as u8,
    }
}

/// One traced guest without its padding rows.
struct Case {
    p: Preprocessing,
    statement: Statement,
    log_t: TraceExponent,
    facts: Vec<CycleFacts>,
    ports: Vec<PortCycle>,
    source: BinaryJoltProgram,
    memory: MemoryConfig,
}

impl Case {
    fn rv64i(log_t: TraceExponent) -> Self {
        let mut e = rv64i(ProgramMode::Public);
        let halt = e.facts.last().unwrap().bytecode_index;
        let real = e.facts.iter().position(|fact| fact.bytecode_index == halt);
        e.facts.truncate(real.unwrap());
        Self {
            p: e.preprocessing,
            statement: e.statement,
            log_t,
            facts: e.facts,
            ports: Vec::new(),
            source: e.source,
            memory: e.memory,
        }
    }

    /// The matrix guest with M records, which ends in chunk `count`.
    fn m(configuration: Configuration, count: usize) -> Self {
        let f = Fixture::new(configuration, ProgramMode::Public, 10, count);
        Self {
            p: f.preprocessing,
            statement: f.statement,
            log_t: f.log_t,
            facts: f.facts,
            ports: Vec::new(),
            source: f.source,
            memory: f.memory,
        }
    }

    /// The M guest under a configuration whose key has PAD.
    fn padded() -> Self {
        Self::m(M.with(Addon::Xkeccak), 1)
    }

    fn keccak(mut f: KeccakFixture) -> Self {
        // The fixture keeps one stall row, which the scout does not count.
        let _ = f.facts.pop();
        Self {
            p: f.preprocessing,
            statement: f.statement,
            log_t: f.log_t,
            facts: f.facts,
            ports: f.ports,
            source: f.source,
            memory: f.memory,
        }
    }

    /// Traces `words` under the public row of `configuration`.
    fn traced(words: &[u32], configuration: Configuration, log_t: TraceExponent) -> Self {
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 65536,
            heap_size: 0x4000,
            program_size: None,
        };
        let mode = DecodeMode::Strict;
        let mut program = preprocess_with_configuration(&elf, memory, mode, configuration).unwrap();
        if configuration.ap() {
            program.bytecode = program.bytecode.with_continuations().unwrap();
        }
        let entry_pc = program.entry_pc;
        let p = Preprocessing::admitted(
            program.bytecode,
            program.image,
            MachineConfig::default(),
            (),
            &Admission::chunk_fixture::<WhirBits>(configuration, ProgramMode::Public),
            entry_pc,
        )
        .unwrap();
        let metadata = p.verifier().program().metadata();
        let aperture = metadata.image_start + (1 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        let memory = MemoryConfig {
            program_size: Some(8 * (aperture - ram_start)),
            ..program.memory_config
        };
        let image = p.image();
        let output = trace_adapt(&elf, &[], &memory, mode, p.bytecode(), &image, entry_pc).unwrap();
        let mut facts = output.trace.facts;
        facts.truncate(output.trace.source_rows);
        Self {
            p,
            statement: Statement {
                continuation: None,
                device: output.device,
            },
            log_t,
            facts,
            ports: output.trace.ports,
            source: BinaryJoltProgram::from_elf_bytes_with_profile(
                elf,
                configuration.source_profile(),
            ),
            memory,
        }
    }

    /// A guest that calls Keccak `calls` times from row 63 or 64.
    fn native_keccak(calls: i32, log_t: TraceExponent) -> Self {
        let mut words = keccak_pointers(0x2000);
        words.resize(63, asm::addi(0, 0, 0));
        if calls > 1 {
            words.push(asm::addi(13, 0, calls));
        }
        words.push(KeccakCall::KeccakFXor.word());
        if calls > 1 {
            words.extend([asm::addi(13, 13, -1), asm::bne(13, 0, -8)]);
        }
        words.extend(std::iter::repeat_n(asm::addi(0, 0, 0), 70));
        words.push(asm::jolt_success());
        let case = Self::traced(&words, KECCAK, log_t);
        assert!(case.p.verifier().registration().unwrap().is_some());
        case
    }

    fn uncapped(&self) -> ChunkBuilder<'_, WhirBits> {
        builder(&self.p, &self.statement, self.log_t, None).unwrap()
    }

    fn builder(&self, caps: ChunkCaps) -> Result<ChunkBuilder<'_, WhirBits>, ChunkingError> {
        let mut builder = self.uncapped().with_caps(caps)?;
        builder.queue_port_calls(&self.ports)?;
        Ok(builder)
    }

    /// The proof-free cut pass over the guest source, which passes each cut to `emit`.
    fn scout(
        &self,
        caps: ChunkCaps,
        mut emit: impl FnMut(PlannedCut),
    ) -> Result<(), ChunkingError> {
        let device = &self.statement.device;
        let tracer = SourceTracerBackend::for_bytecode(self.p.bytecode(), DecodeMode::Strict);
        let inputs = TraceInputs::new(device.inputs.clone(), Vec::new(), Vec::new(), self.memory);
        let _ = self.uncapped().with_caps(caps)?.plan_execution(
            |domains, image| {
                Ok(tracer.start_scout_with_ram(&self.source, inputs, domains, Some(image))?)
            },
            |scout| {
                assert_eq!(scout.device(), device);
                Ok(())
            },
            |_, cut| {
                emit(cut.geometry());
                Ok::<_, ChunkingError>(true)
            },
        )?;
        Ok(())
    }

    fn plan(&self, caps: ChunkCaps) -> Cuts {
        let mut cuts = Vec::new();
        self.scout(caps, |cut| cuts.push(cut))?;
        Ok(cuts)
    }

    /// Cut ends from the buffering cutter alone, which builds no witness.
    fn cutter_ends(&self, caps: ChunkCaps) -> Vec<u64> {
        let (mut cutter, _) = self.builder(caps).unwrap().into_stages();
        let (mut ends, mut end, mut rest) = (Vec::new(), 0, &self.facts[..]);
        while !rest.is_empty() {
            let (cut, tail) = cutter.extend(rest).unwrap();
            rest = tail;
            if let Some(cut) = cut {
                end += cut.admitted_rows() as u64;
                ends.push(end);
            }
        }
        ends.push(end + cutter.finish(None).unwrap().admitted_rows() as u64);
        ends
    }

    /// The chunks built through the buffering cutter, without proving.
    fn built(&self, caps: ChunkCaps) -> Cuts {
        let mut builder = self.builder(caps)?;
        let total = self.facts.len();
        let (mut cuts, mut end) = (Vec::new(), 0);
        for &fact in &self.facts {
            if let Some(chunk) = builder.push(fact)? {
                cuts.push(describe(&chunk, &mut end, total));
            }
        }
        cuts.push(describe(&builder.finish()?, &mut end, total));
        Ok(cuts)
    }

    fn refused(&self, caps: ChunkCaps, expected: &ChunkingError) {
        same_error(self.plan(caps), expected);
        same_error(self.built(caps), expected);
    }

    /// Proves and joins every chunk, and returns the cuts that the proofs declare.
    fn proved(&self, caps: ChunkCaps) -> (Vec<PlannedCut>, Run<'_>) {
        let builder = self.builder(caps).unwrap();
        let run = Run::stream(&self.p, &self.statement, builder, &self.facts);
        let mut end = 0;
        let cuts = run
            .chunks
            .iter()
            .enumerate()
            .map(|(index, chunk)| {
                let block = chunk.statement.continuation.as_ref();
                end = block
                    .and_then(Continuation::t_c)
                    .map_or(self.facts.len() as u64, |t_c| end + t_c);
                PlannedCut {
                    end,
                    role: block.map_or(Role::Single, Continuation::role),
                    log_K_ram: run.log_ram(index),
                }
            })
            .collect();
        (cuts, run)
    }
}

/// Points x10, x11 and x12 at the state, input and output of a Keccak call.
fn keccak_pointers(offset: u64) -> Vec<u32> {
    let state = RAM_START_ADDRESS + offset;
    vec![
        asm::lui(10, (state as u32 as i32) >> 12),
        asm::slli(10, 10, 32),
        asm::srli(10, 10, 32),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
    ]
}

/// The cuts that admission alone makes of `facts`.
fn plan_supplied(builder: ChunkBuilder<'_, WhirBits>, facts: &[CycleFacts]) -> Cuts {
    let mut cutter = builder.into_admission()?;
    let mut cuts = Vec::new();
    let mut end = 0;
    let mut collect = |cut: AdmittedCut, terminal| {
        let log_K_ram = cut.log_K_ram().ok_or(ChunkingError::Dimension)?;
        cut.successor?;
        end += cut.rows as u64;
        let role = match (cuts.is_empty(), terminal) {
            (true, true) => Role::Single,
            (true, false) => Role::First,
            (false, true) => Role::Last,
            (false, false) => Role::Middle,
        };
        cuts.push(PlannedCut {
            end,
            role,
            log_K_ram,
        });
        Ok::<_, ChunkingError>(())
    };
    for &fact in facts {
        if let Some(cut) = cutter.push(fact)? {
            collect(cut, false)?;
        }
    }
    collect(cutter.finish_admitted()?, true)?;
    Ok(cuts)
}

fn operation(chunk: usize, fact: usize) -> ChunkingError {
    CapacityError::Operation { chunk, fact }.into()
}

// keep: (c) caps that cannot bind leave every cutter at the cuts of the proved chunks
#[test]
fn nonbinding_caps_leave_cuts_unchanged() {
    let loose = ChunkCaps {
        log_T: Some(10),
        ..ram(31)
    };
    let budgeted = ChunkCaps {
        log_bitz_bits: Some(u8::MAX),
        family_rows: Some(u64::MAX),
        ..loose
    };
    // RV64I has no integer records, so no BitZ cap can bind it.
    for (case, caps) in [
        (
            Case::rv64i(LOG_10),
            vec![UNCAPPED, loose, bitz(0), bitz(u8::MAX)],
        ),
        (Case::m(M, 3), vec![UNCAPPED, budgeted]),
    ] {
        let rows = case.log_t.cycles();
        let expected: Vec<_> = (rows..case.facts.len())
            .step_by(rows)
            .chain([case.facts.len()])
            .map(|end| end as u64)
            .collect();
        assert!(expected.len() > 2);
        let (cuts, _) = case.proved(UNCAPPED);
        assert_eq!(ends(&cuts), expected);
        for caps in caps {
            assert_eq!(case.cutter_ends(caps), expected);
            assert_eq!(case.plan(caps).unwrap(), cuts);
            assert_eq!(case.built(caps).unwrap(), cuts);
        }
    }
}

// keep: (c) a BitZ cap closes each chunk early on both cutters, and its cuts prove the same bytes
#[test]
fn bitz_cap_cuts_prove_the_same_bytes_through_an_uncapped_assembler() {
    let f = Fixture::new(M.with(Addon::Xkeccak), ProgramMode::Public, 10, 1);
    let serial = f
        .builder()
        .with_caps(bitz(15))
        .unwrap()
        .with_validated_trace(&f.facts)
        .unwrap()
        .collect_chunks(&f.facts)
        .unwrap();
    assert_chunks_match_serial(&f.expand(bitz(15)), &serial.chunks);

    let case = Case::padded();
    let (p, s, log_t) = (&case.p, &case.statement, case.log_t);
    let planned = case.plan(bitz(15)).unwrap();
    assert!(planned.len() > case.plan(bitz(16)).unwrap().len());
    assert!(planned[0].end < 1 << 10);
    assert_eq!(case.plan(UNCAPPED).unwrap().len(), 1);
    assert_eq!(case.built(bitz(15)).unwrap(), planned);
    let (cuts, proved) = case.proved(bitz(15));
    assert_eq!(cuts, planned);

    let sizes: Vec<u8> = planned.iter().map(|cut| cut.log_K_ram).collect();
    let ordinals: Vec<usize> = (0..planned.len()).collect();
    let (mut cutter, _) = case.builder(bitz(15)).unwrap().into_stages();
    let (builder, mut sealer) = builder(p, s, log_t, Some(&sizes))
        .unwrap()
        .into_prover(backend())
        .into_parts();
    let (_, mut assembler) = builder.admitting_cuts(&ordinals).into_stages();
    let (mut replayed, mut end) = (Vec::new(), 0);
    let mut run = Run::new(p, s, 0);
    let mut seal = |cut| {
        let chunk = assembler.build(cut).unwrap();
        replayed.push(describe(&chunk, &mut end, case.facts.len()));
        let output = sealer.prove(chunk).unwrap();
        run.chunks.push(output.chunk);
        run.certificates.extend(output.certificate);
    };
    let mut rest = &case.facts[..];
    while !rest.is_empty() {
        let (cut, tail) = cutter.extend(rest).unwrap();
        rest = tail;
        cut.into_iter().for_each(&mut seal);
    }
    seal(cutter.finish(None).unwrap());
    assert_eq!(replayed, planned);
    assert_eq!(run.joined().emitted(), proved.emitted());
}

// keep: (a) both cutters enforce family-row and padded Keccak caps, including native calls
#[test]
fn record_caps_close_on_both_cutters() {
    let compiled = KeccakFixture::compiled(K5, 7, ProgramMode::Committed);
    let mut case = Case::keccak(compiled);
    let rows = case.p.bytecode().rows();
    let call = case
        .facts
        .iter()
        .position(|fact| rows[fact.bytecode_index as usize].call.is_some())
        .unwrap();
    // A single Keccak port table needs more than one 16-row sheet.
    let log_t = TraceExponent::literal::<4>();
    case.log_t = log_t;
    let sheet = ChunkCaps {
        family_rows: Some(log_t.cycles() as u64),
        ..UNCAPPED
    };
    assert!(case.plan(UNCAPPED).is_ok());
    let (mut cutter, _) = case.builder(sheet).unwrap().into_stages();
    let mut rest = &case.facts[..];
    let mut cuts = Vec::new();
    for start in (0..call).step_by(log_t.cycles()) {
        let (cut, tail) = cutter.extend(rest).unwrap();
        let end = (start + log_t.cycles()).min(call);
        assert_eq!(cut.unwrap().admitted_rows(), end - start);
        cuts.push(end as u64);
        rest = tail;
    }
    let expected = operation(cuts.len(), 0);
    same_error(cutter.extend(rest), &expected);
    let mut planned = Vec::new();
    same_error(case.scout(sheet, |cut| planned.push(cut.end)), &expected);
    assert_eq!(planned, cuts);

    let mut one = Case::native_keccak(1, log_t);
    assert!(one.plan(UNCAPPED).is_ok());
    let chunk = one.ports[0].cycle.div_ceil(log_t.cycles());
    one.refused(sheet, &operation(chunk, 0));

    let calls = ChunkCaps {
        keccak_calls: Some(700),
        ..UNCAPPED
    };
    let many = Case::native_keccak(513, LOG_12);
    assert_eq!(many.plan(UNCAPPED).unwrap().len(), 1);
    let cuts = many.plan(calls).unwrap();
    assert_eq!(cuts.len(), 2);
    assert_eq!(cuts[0].end, many.ports[512].cycle as u64);
    assert_eq!(many.built(calls).unwrap(), cuts);

    one.log_t = TraceExponent::literal::<8>();
    let [capped, uncapped] = [calls, UNCAPPED].map(|caps| one.proved(caps).1.emitted());
    assert_eq!(capped.len(), 2);
    assert_eq!(capped, uncapped);
}

// keep: (b) an aligned port affects its own RAM cap and the following snapshot
#[test]
fn keccak_ports_extend_cap_and_successor_snapshot() {
    let case = Case::keccak(KeccakFixture::literal(63, KeccakCall::KeccakFXor));
    let port = &case.ports[0].ports[0];
    assert!(port.xor_deltas.as_ref().unwrap().iter().any(|&d| d != 0));
    let memory_layout = &case.statement.device.memory_layout;
    let first_word = memory_layout
        .remapped_word_address(port.first_address)
        .unwrap();
    let high_ram = first_word.bit_width() as u8;
    let caps = ram(high_ram - 1);
    let mut capped = case.builder(caps).unwrap();
    same_error(capped.extend(&case.facts), &RAM_CAP);
    case.refused(caps, &RAM_CAP);
    let cuts = case.plan(UNCAPPED).unwrap();
    assert_eq!(cuts[0].end, 64);
    assert_eq!([cuts[0].log_K_ram, cuts[1].log_K_ram], [high_ram; 2]);
    assert_eq!(case.built(UNCAPPED).unwrap(), cuts);
}

// keep: (e) malformed port word ranges fail before proof-free continuation planning
#[test]
fn continuation_port_range_never_panics() {
    let mut case = Case::keccak(KeccakFixture::literal(63, KeccakCall::KeccakF));
    let lowest = case.statement.device.memory_layout.get_lowest_address();
    let base = case.ports[0].ports[0].first_address;
    for address in [
        0,
        1,
        lowest - 8,
        base,
        base + 1,
        u64::from(u32::MAX),
        u64::MAX - 7,
        u64::MAX,
    ] {
        case.ports[0].ports[0].first_address = address;
        let result = catch_unwind(AssertUnwindSafe(|| {
            plan_supplied(case.builder(UNCAPPED)?, &case.facts)
        }))
        .unwrap();
        if address == base {
            assert!(result.is_ok());
        } else {
            assert!(
                matches!(result, Err(ChunkingError::PortEvent { cycle }) if cycle == case.ports[0].cycle),
                "{address:#x}: {result:?}"
            );
        }
    }
}

// keep: (e) every cap that cannot be met is a typed error on both cutters, before any proof
#[test]
fn unsatisfiable_caps_fail_with_typed_errors() {
    let mut case = Case::rv64i(LOG_10);
    // Every chunk RAM spans at least the 2^5-word snapshot minimum.
    same_error(case.builder(ram(4)), &RAM_CAP);
    let log_T = ChunkCaps {
        log_T: Some(9),
        ..UNCAPPED
    };
    same_error(case.plan(log_T), &CapacityError::Resource("log_T").into());

    // No fact prompts a RAM cap check, so one chunk fails only when finish emits it.
    case.log_t = LOG_12;
    let single = case.plan(UNCAPPED).unwrap();
    assert_eq!(single.len(), 1);
    case.refused(ram(single[0].log_K_ram - 1), &RAM_CAP);
    // Caps installed on buffered facts could emit a chunk above them.
    let mut buffered = case.uncapped();
    for &fact in &case.facts {
        assert!(buffered.push(fact).unwrap().is_none());
    }
    same_error(
        buffered.with_caps(ram(7)).map(drop),
        &ChunkingError::UnsupportedExecution,
    );

    let late = Case::m(M, 3);
    let cuts = late.plan(UNCAPPED).unwrap();
    assert!(cuts.iter().any(|cut| cut.log_K_ram > cuts[0].log_K_ram));
    late.refused(ram(cuts[0].log_K_ram), &RAM_CAP);

    // A short nonterminal chunk needs PAD.
    let unpadded = Case::m(M, 1);
    assert!(unpadded.p.bytecode().pad_index().is_none());
    unpadded.refused(bitz(15), &ChunkingError::UnsupportedExecution);

    // A record above the cap fails as the first fact of an empty chunk.
    let mut case = Case::padded();
    case.refused(bitz(8), &operation(1, 0));
    // The first M row now continues an operation, so a cut before the next
    // M row backtracks, carries it and rechecks it with the next fact.
    let rows = case.p.bytecode().rows();
    let first = case
        .facts
        .iter()
        .position(|fact| rows[fact.bytecode_index as usize].mode.is_some())
        .unwrap();
    case.facts[first].next_pc += 2;
    same_error(
        plan_supplied(case.builder(bitz(9)).unwrap(), &case.facts),
        &operation(1, 1),
    );
    same_error(case.built(bitz(9)), &operation(1, 1));
}

// keep: (b) a load's post-value once cleared a live word from the RAM census
#[test]
fn load_post_value_does_not_shrink_ram_census() {
    let mut case = Case::m(M, 3);
    let expected = case.plan(UNCAPPED).unwrap();
    let rows = case.p.bytecode().rows();
    let stores = |fact: &CycleFacts| {
        let variant = rows[fact.bytecode_index as usize].variant;
        variant.is_some_and(|variant| variant.is_store()) && fact.ram_post_value != 0
    };
    let store = case.facts.iter().position(stores).unwrap();
    let [stored, load] = case.facts.get_mut(store..store + 2).unwrap() else {
        unreachable!("a load follows the store");
    };
    assert_eq!(load.ram_word_index, stored.ram_word_index);
    // A load may leave its post-value zero; memory keeps the stored word.
    load.ram_post_value = 0;
    let planned = plan_supplied(case.uncapped(), &case.facts).unwrap();
    assert_eq!(planned, case.built(UNCAPPED).unwrap());
    let loaded = planned.iter().position(|cut| cut.end > store as u64 + 1);
    let successor = loaded.unwrap() + 1;
    assert_eq!(planned[successor].log_K_ram, expected[successor].log_K_ram);
}

// keep: (e) a committed Keccak-256 continuation joins, and roots under a node context, only
// under its own row
#[test]
fn keccak_continuation_joins_only_under_its_suite() {
    let [keccak, sha3] = [HashSuite::Keccak256, HashSuite::Sha3_256]
        .map(|suite| Fixture::build(M, ProgramMode::Committed, 10, 2, suite, false));
    let p = &keccak.preprocessing;
    let run = Run::stream(p, &keccak.statement, keccak.builder(), &keccak.facts);
    assert_eq!((run.chunks.len(), run.certificates.len()), (2, 1));
    assert!(run.verify_with(sha3.preprocessing.verifier()).is_err());
    let first = run.header(0);
    let [own, other] = [&keccak, &sha3].map(|f| GroupContext {
        preprocessing: f.preprocessing.verifier(),
        execution: &run.execution,
        chunk_count: 2,
        genesis_log_T: first.log_T(),
        genesis_log_ram: first.log_K_ram(),
        keys: ContextKeys::Node(&[9; 32]),
        policy: AdvicePolicy::Forbid,
        expected_halt_pc: None,
    });
    let group = |context| {
        let group = group_at(&run.chunks, &run.certificates, 0..2, None);
        compose(GroupRequest { context, group }, NoObserver)
    };
    let root = group(&own).unwrap();
    check_root(&own, &root).unwrap();
    assert!(check_root(&other, &root).is_err() && group(&other).is_err());
}

// keep: (b) a cap that cannot bind ran a full placement for every M record
#[test]
fn nonbinding_family_rows_cap_skips_per_record_placement() {
    let words = [
        asm::addi(5, 0, 3),
        asm::addi(6, 0, 5),
        asm::addi(9, 0, 1100),
        0x0262_8533, // MUL x10, x5, x6
        asm::addi(9, 9, -1),
        asm::bne(9, 0, -8),
        asm::jolt_success(),
    ];
    let case = Case::traced(&words, M.with(Addon::Zicclsm), LOG_10);
    assert!(case.facts.len() > 3 * 1100);
    let caps = ChunkCaps {
        family_rows: Some(u64::MAX),
        ..UNCAPPED
    };
    let [uncapped, capped] = [UNCAPPED, caps].map(|caps| {
        let scope = WorkScope::new();
        let cuts = case.plan(caps).unwrap();
        assert_eq!(scope.unified_layout_searches(), 0);
        ends(&cuts)
    });
    assert_eq!(uncapped, capped);
}

// keep: (c) native Keccak port calls fit whole segments without boundary replay
#[test]
fn native_keccak_accepts_whole_census_segments() {
    let mut words = keccak_pointers(0x8000);
    for row in [64, 1088, 2112] {
        words.resize(row, asm::addi(0, 0, 0));
        words.push(KeccakCall::KeccakFXor.word());
    }
    words.push(asm::jolt_success());
    let case = Case::traced(&words, KECCAK, LOG_12);
    let tracer = SourceTracerBackend::for_bytecode(case.p.bytecode(), DecodeMode::Strict);
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), case.memory);
    let mut chunks = Vec::new();
    let _ = case
        .uncapped()
        .plan_execution(
            |domains, image| {
                Ok(tracer.start_scout_with_ram(&case.source, inputs, domains, Some(image))?)
            },
            |_| Ok(()),
            |assembler, plan| {
                assert_eq!(plan.boundary_replays(), 0);
                assert_eq!(plan.admitted_rows(), words.len() - 1);
                let offsets: Vec<_> = plan
                    .fragment_offsets()
                    .map(|(row, records)| (row, records.iter().sum::<u64>()))
                    .collect();
                assert_eq!(offsets, [(0, 0), (1024, 1), (2048, 2)]);
                chunks.push(assembler.build_planned(plan)?);
                Ok::<_, ChunkingError>(true)
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(chunks.len(), 1);
    let serial = case
        .builder(UNCAPPED)
        .unwrap()
        .with_validated_trace(&case.facts)
        .unwrap()
        .collect_chunks(&case.facts)
        .unwrap();
    assert_chunks_match_serial(&chunks, &serial.chunks);
}
