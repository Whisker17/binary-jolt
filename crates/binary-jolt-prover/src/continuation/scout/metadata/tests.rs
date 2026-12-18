use super::super::{commit_version, lower, ChunkCaps, Image, PortEvent};
use super::split::{AdmissionError, Decision, Excess};
use super::*;
use crate::{
    continuation::capacity::CapacityRule, error::CapacityError, prover::ProverPreprocessing,
    witness_fixtures::asm,
};
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_tracer::segment::{Census, RamVersion, RecordDomains, Scout, VersionCounts};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    proof::inspect,
    whir::{params::ParameterSet, WhirBits},
};
use common::{constants::RAM_START_ADDRESS, jolt_device::JoltDevice};
use jolt_riscv::RamAccess;
use std::error::Error;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

struct Guest {
    prep: ProverPreprocessing<WhirBits>,
    program: BinaryJoltProgram,
    memory: MemoryConfig,
    statement: Statement,
    log_T: TraceExponent,
    parameters: ParameterSet,
}

impl Guest {
    fn admit(
        elf: Vec<u8>,
        memory: MemoryConfig,
        config: Configuration,
        admission: &Admission,
        pad: bool,
    ) -> TestResult<Self> {
        let (prep, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            DecodeMode::DataHoles,
            (),
            pad,
            config,
            admission,
        )?;
        let memory = admitted.memory_config();
        let program = BinaryJoltProgram::from_elf_bytes_with_profile(elf, config.source_profile());
        Ok(Self {
            prep,
            memory,
            program,
            log_T: TraceExponent::literal::<26>(),
            statement: Statement {
                device: JoltDevice::new(&memory),
                continuation: None,
            },
            parameters: ParameterSet::default(),
        })
    }

    fn source<'a>(&'a self, framed: &'a [u8]) -> Source<'a> {
        let verifier = self.prep.verifier();
        Source {
            generation: Generation {
                id: 41,
                key: *verifier.program().binding_digest(),
                suite: verifier.hash_suite(),
                log_T: self.log_T,
            },
            program: &self.program,
            memory: self.memory,
            advice: Some(Advice { framed }),
            horizon: 256,
            expected_halt_pc: None,
            reserve: Reservation {
                segments: 128,
                tape_words: 1 << 18,
                ports: 8192,
                post_words: 1 << 16,
            },
        }
    }

    fn builder<'a>(&'a self, pins: Option<&'a [u8]>) -> Checked<ChunkBuilder<'a, WhirBits>> {
        ChunkBuilder::new(
            &self.prep,
            &self.statement,
            self.log_T,
            pins,
            &self.parameters,
        )
    }
}

const FRAME: &[u8] = &[8, 1, 2, 3, 4, 5, 6, 7, 8];

fn fixture(suite: HashSuite, halt: u32) -> TestResult<Guest> {
    program(suite, halt, true)
}

fn program(suite: HashSuite, halt: u32, pad: bool) -> TestResult<Guest> {
    let mut words = vec![asm::addi(0, 0, 0); 4200];
    words[..5].copy_from_slice(&[
        asm::auipc(10, 8),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        asm::addi(5, 0, 3),
        asm::sd(10, 5, 768),
    ]);
    words[5..22].fill(0x0252_8333);
    for i in [1480, 1520] {
        words[i..i + 6].copy_from_slice(&[
            asm::sd(10, 5, 769),
            asm::ld(6, 10, 769),
            KeccakCall::KeccakF.word(),
            asm::addi(10, 10, 1024),
            BigintFlavour::from_index(0).ok_or("class")?.word(),
            asm::addi(10, 10, -1024),
        ]);
    }
    let layout = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(1 << 15),
        ..fixture_memory(1 << 18)
    })?;
    let offset = (layout.get_lowest_address() + (1 << 17) - 4) as i64
        - (RAM_START_ADDRESS + 1430 * 4) as i64;
    let page = (offset + 2048) >> 12;
    words[1430] = asm::auipc(14, page as i32);
    words[1431] = asm::ld(6, 14, (offset - (page << 12)) as i32);
    words[1530] = asm::auipc(14, 32);
    words[1531] = asm::sd(14, 5, 0);
    words[2500] = asm::sd(14, 0, 0);
    words.push(halt);
    admitted_words(suite, &words, pad, 1 << 18)
}

fn fixture_memory(heap_size: u64) -> MemoryConfig {
    MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32,
        stack_size: 256,
        heap_size,
        program_size: None,
    }
}

fn admitted_words(suite: HashSuite, words: &[u32], pad: bool, heap_size: u64) -> TestResult<Guest> {
    let config = Configuration::ALL_ON.with(Addon::Xbigint);
    let row = rows::scoped_eth_block_for(config, suite)?;
    let admission = Admission::admit(DescriptorPolicy::with_continuations(256), &row.encode())?;
    Guest::admit(
        build_elf64(words, &[], StrtabOrder::GnuLd),
        fixture_memory(heap_size),
        config,
        &admission,
        pad,
    )
}

fn shorten(chunk: usize, latest: u64) -> Decision {
    Decision::Shorten {
        latest,
        excess: Excess {
            chunk,
            phase: "expansion",
            required_bytes: 1025,
            conflicts: vec![0..1024, 1023..1025],
        },
    }
}

fn histogram(ram: &RamVersion) -> [i64; 65] {
    let mut counts = [0; 65];
    for (word, _) in ram.nonzero_words() {
        counts[word.bit_width() as usize] += 1;
    }
    counts
}

impl Guest {
    fn cpu(&self, domains: RecordDomains, image: &[(u64, u64)]) -> Checked<Scout> {
        let backend =
            SourceTracerBackend::for_bytecode(self.prep.bytecode(), DecodeMode::DataHoles)
                .with_misaligned_accesses(true);
        Ok(backend.start_scout_with_ram(
            &self.program,
            TraceInputs::new(vec![], FRAME.to_vec(), vec![], self.memory),
            domains,
            Some(image),
        )?)
    }

    fn versioned(
        &self,
        plan: &Unbound<'_, WhirBits>,
        ends: &[u64],
        check_probes: bool,
    ) -> TestResult<Vec<Declaration>> {
        assert_eq!(VersionCounts::take(), VersionCounts::default());
        let pin = plan.trial.origins[0].cutter.pinned_ram();
        let (stage, _) = self
            .builder(pin.as_ref().map(std::slice::from_ref))?
            .with_untrusted_advice(FRAME, 256)?
            .with_caps(ChunkCaps::default().strict())?
            .into_scout_stages()?;
        let mut cutter = stage.cutter;
        let mut cpu = self.cpu(cutter.record_domains()?, &stage.initial_ram)?;
        let initial = cpu.cut_state();
        let seed = histogram(&initial.ram);
        assert_eq!(
            plan.trial.origins[0]
                .cutter
                .caps
                .as_ref()
                .ok_or("caps")?
                .nonzero(),
            &seed
        );
        assert_eq!(cutter.caps.as_ref().ok_or("caps")?.nonzero(), &seed);
        let mut cursor = ReplayCursor {
            checkpoint: initial.checkpoint,
            output_len: initial.output_len,
            panicked: initial.panicked,
            port_cursor: 0,
            post_cursor: 0,
        };
        let mut start = cursor;
        let mut probes = plan.metrics.probes.iter().peekable();
        let mut placements = Vec::new();
        let mut cuts = Vec::new();
        let mut states = Vec::new();
        let mut cycle = 0;
        let mut hashes = [0; 4];
        let mut singles = 0_u64;
        let mut flavours = Vec::new();
        while let Some(segment) = cpu.next_segment()? {
            let mut highest = 0;
            let mut boundaries = Vec::new();
            cpu.replay_boundary(&segment, |row, replay| -> Checked<()> {
                let (fact, crossing) =
                    lower(self.prep.bytecode(), cycle, &row.row, row.second_word)?;
                singles += u64::from(
                    !matches!(row.row.ram_access(), RamAccess::NoOp) && row.second_word.is_none(),
                );
                let event = row.port.map(PortEvent::Call).or(crossing);
                if let Some(PortEvent::Call(call)) = &event {
                    if let PortCall::Keccak(k) = call.call {
                        hashes[k.index()] += 1;
                    }
                }
                let before = cutter
                    .joint
                    .as_ref()
                    .ok_or(ChunkingError::Dimension)?
                    .placement_checks;
                let forced = ends.contains(&(cycle as u64));
                if forced {
                    cutter.cycles = cutter.row_count();
                }
                let cut = cutter.push_source(fact, event.as_ref())?;
                cutter.cycles = self.log_T.cycles();
                assert_eq!(cut.is_some(), forced);
                if let Some(mut cut) = cut {
                    std::mem::replace(&mut cut.successor, Ok(()))?;
                    cuts.push(cut);
                }
                cycle += 1;
                let row = cycle as u64;
                if ends.contains(&row) {
                    boundaries.push(replay.cut_at(row)?);
                    flavours.push((std::mem::take(&mut hashes), std::mem::take(&mut singles)));
                }
                if check_probes {
                    let joint = cutter.joint.as_ref().ok_or(ChunkingError::Dimension)?;
                    if joint.placement_checks != before {
                        assert_eq!(joint.placement_checks, before + 1);
                        placements.push(row);
                    }
                    highest = highest.max(fact.ram_word_index);
                    if let Some(probe) = probes.next_if(|p| p.row == row) {
                        assert!(probe.accepted);
                        let budget = cutter.record_budget().ok_or(ChunkingError::Dimension)?;
                        let (counts, m) = budget.current_totals();
                        assert_eq!(m, probe.m_total);
                        assert_eq!(
                            probe.domain.map_or(0, |d| counts[usize::from(d)]),
                            probe.count
                        );
                        assert_eq!(probe.ram, joint.after_access(0));
                        assert!(probe.highest_word >= highest);
                    }
                }
                Ok(())
            })??;
            let (data, mut versions) = cpu.take_boundary_data();
            for point in boundaries {
                let n = point.port_cursor() as usize;
                let post = data.ports[..n].iter().map(|p| p.post_count).sum::<u64>();
                states.push((
                    versions.publish(&point, &data.tape)?,
                    cursor.port_cursor + n as u64,
                    cursor.post_cursor + post,
                ));
            }
            cursor.port_cursor += data.ports.len() as u64;
            cursor.post_cursor += data.post_words.len() as u64;
        }
        if check_probes {
            assert!(probes.next().is_none());
            assert_eq!(placements, plan.metrics.placement_rows);
            assert_eq!(placements.len() as u64, plan.metrics.placement_misses);
        }
        states.push((cpu.cut_state(), cursor.port_cursor, cursor.post_cursor));
        cuts.push(cutter.finish_source()?);
        flavours.push((hashes, singles));
        assert_eq!(states.len(), ends.len() + 1);
        assert_eq!(cuts.len(), states.len());
        let mut declarations = Vec::new();
        let mut snapshot_in = None;
        for ((cut, (state, port_cursor, post_cursor)), (keccak, single_words)) in
            cuts.into_iter().zip(states).zip(flavours)
        {
            let end = ReplayCursor {
                checkpoint: state.checkpoint,
                output_len: state.output_len,
                panicked: state.panicked,
                port_cursor,
                post_cursor,
            };
            assert_eq!(
                end.checkpoint.row - start.checkpoint.row,
                cut.admitted_rows() as u64
            );
            let role = match (cut.index, cut.index == ends.len()) {
                (0, true) => Role::Single,
                (0, false) => Role::First,
                (_, false) => Role::Middle,
                (_, true) => Role::Last,
            };
            let snapshot_out = if role.has_output() {
                Some(commit_version(&Image::new(state.ram.clone())?)?.0.n())
            } else {
                None
            };
            let log_K_ram = cut.log_K_ram().ok_or("missing exponent")?;
            let checked = check_execution_header(
                &self.prep,
                &self.statement,
                self.log_T,
                log_K_ram,
                end.checkpoint.pc,
            )?;
            let census = cut.census.as_ref().ok_or("missing census")?;
            let verifier = self.prep.verifier();
            let families = fit::checked_families(
                cut.index,
                role,
                Some(verifier.registration()?.ok_or("registration")?),
                &checked,
                Some(census),
            )?;
            declarations.push(Declaration {
                geometry: PlannedCut {
                    end: end.checkpoint.row,
                    role,
                    log_K_ram,
                },
                start,
                end,
                snapshot_in,
                snapshot_out,
                keccak,
                single_words,
                histogram: histogram(&state.ram),
                access_words: cut.accessed_ram_words(),
                records: BigintHeader {
                    counts: census.bigint,
                    integer_counts: census.m,
                },
                domains: cut.record_counts,
                straddles: census.straddle_totals(),
                families,
            });
            start = end;
            snapshot_in = snapshot_out;
        }
        let counts = VersionCounts::take();
        assert_eq!(
            (counts.initial, counts.publications, counts.snapshots),
            (1, ends.len(), ends.len())
        );
        Ok(declarations)
    }
}

// keep: (c) A delayed fit may revisit an earlier segment without changing a single source interval.
#[test]
fn late_splits_match_scalar_replay() -> TestResult {
    for suite in HashSuite::ALL {
        let guest = fixture(suite, asm::jolt_success())?;
        let src = guest.source(FRAME);
        let id = src.generation;
        let _ = VersionCounts::take();
        let started = Instant::now();
        let plan = guest
            .builder(None)?
            .capture_paired(src, suite == HashSuite::Sha3_256)?;
        let elapsed = started.elapsed();
        assert_eq!(plan.metrics.replayed_rows, 0);
        let metrics = &plan.metrics;
        let baseline = metrics.guest_time.ok_or("baseline")?;
        assert!(elapsed >= metrics.capture_wall + baseline);
        assert_eq!(
            metrics.capture_wall.as_nanos() as i128,
            (baseline + metrics.boundary_time + metrics.close_time + metrics.probe_time).as_nanos()
                as i128
                + metrics.residual_ns()
        );
        assert!(metrics.probe_time >= metrics.placement_time);
        let work = &metrics.placement;
        assert_eq!(work.full, 1 + work.fallbacks);
        assert!(work.fallbacks > 0);
        assert!(work.native_refits < metrics.placement_misses);
        assert!(work.joint_refits < 2 * metrics.placement_misses);
        assert!(work.native_time + work.joint_time <= metrics.placement_time);
        let second = plan
            .metrics
            .probes
            .iter()
            .find(|p| p.row == 1432)
            .ok_or("crossing")?;
        assert_eq!((second.highest_word, second.ram), (1 << 14, Some(15)));
        assert!(plan.metrics.reasons[1] >= 7 && plan.metrics.reasons[2] >= 6);
        assert_eq!(plan.trial.cuts, guest.versioned(&plan, &[], true)?);
        let expected = [vec![2048], vec![1500], vec![1499], vec![1499, 1501]];
        let references = expected
            .iter()
            .map(|ends| guest.versioned(&plan, ends, false))
            .collect::<TestResult<Vec<_>>>()?;
        let data = &plan.source.data;
        let original = (
            data.tape.clone(),
            data.ports.clone(),
            data.post_words.clone(),
        );
        let mut attempt = 0;
        let bound = plan.bind(id, false, |source, cuts, receipts| {
            assert_eq!(cuts.len(), receipts.len());
            assert_eq!(source.generation, id);
            if attempt > 0 {
                assert_eq!(cuts, references[attempt - 1]);
            }
            attempt += 1;
            match attempt {
                1 => shorten(0, 2048),
                2 => shorten(0, 1500),
                3 => shorten(0, 1499),
                4 => shorten(1, 1501),
                _ => Decision::Accept,
            }
        })?;
        assert_eq!(bound.metrics().retries, 4);
        assert_eq!(bound.metrics().boundary_time, bound.metrics().retry_time);
        assert_eq!(bound.metrics().reused_prefixes, 1);
        let cuts = bound.cuts();
        assert_eq!(
            cuts.iter().map(|c| c.geometry.role).collect::<Vec<_>>(),
            [Role::First, Role::Middle, Role::Last]
        );
        assert!(cuts[0].snapshot_out < Some(cuts[2].geometry.log_K_ram));
        assert!(bound.receipts()[1].checkpoints.is_empty());
        assert_eq!(bound.receipts()[1].relocated_bytes(), 640);
        for cut in [&cuts[0], &cuts[2]] {
            assert_eq!(
                cut.straddles,
                [1 + u64::from(cut.geometry.role == Role::First), 1]
            );
            assert_eq!(cut.keccak, [1, 0, 0, 0]);
            assert_eq!(cut.records.counts.iter().sum::<u64>(), 1);
        }
        let data = &bound.source().data;
        assert_eq!(
            (&data.tape, &data.ports, &data.post_words),
            (&original.0, &original.1, &original.2)
        );
        for r in bound.receipts().windows(2) {
            assert_eq!(r[0].ports.end, r[1].ports.start);
            assert_eq!(r[0].tape.end, r[1].tape.start);
            assert_eq!(r[0].post_words.end, r[1].post_words.start);
        }
        drop(bound);
        assert_eq!(VersionCounts::take(), VersionCounts::default());
    }
    Ok(())
}

// keep: (c) No malformed execution, fixed refusal, or exhausted horizon can become a binding.
#[test]
fn invalid_sources_and_budget_refusals() -> TestResult {
    let mut guest = fixture(HashSuite::Sha3_256, asm::jolt_success())?;
    let bad = fixture(HashSuite::Sha3_256, 0x0010_0073)?;
    let _ = VersionCounts::take();
    assert!(bad
        .builder(None)?
        .capture_checkpoints(bad.source(FRAME))
        .is_err());
    let mut src = guest.source(FRAME);
    src.program = &bad.program;
    assert!(guest.builder(None)?.capture_checkpoints(src).is_err());
    let id = guest.source(FRAME).generation;
    let capture = || {
        guest
            .builder(None)?
            .capture_checkpoints(guest.source(FRAME))
    };
    let plan = capture()?;
    let caps = plan.trial.origins[0].cutter.caps.as_ref().ok_or("caps")?;
    let empty = caps
        .nonzero()
        .iter()
        .position(|&n| n == 0)
        .ok_or("empty bucket")?;
    let mut minimum = [0; 65];
    let census = Census::default();
    assert!(caps.valid_segment(&census, &minimum, 1_u128 << empty));
    minimum[empty] = -1;
    assert!(!caps.valid_segment(&census, &minimum, 1_u128 << empty));
    drop(plan);
    let stale = Generation {
        id: id.id + 1,
        ..id
    };
    assert!(matches!(
        capture()?.bind(stale, false, |_, _, _| Decision::Accept),
        Err(AdmissionError::Stale)
    ));
    let stale_domain = Generation {
        log_T: TraceExponent::literal::<25>(),
        ..id
    };
    assert!(matches!(
        capture()?.bind(stale_domain, false, |_, _, _| Decision::Accept),
        Err(AdmissionError::Stale)
    ));
    assert!(matches!(
        capture()?.bind(id, true, |_, _, _| shorten(0, 1024)),
        Err(AdmissionError::Capacity(_))
    ));
    assert!(matches!(
        capture()?.bind(id, false, |_, _, _| shorten(0, 0)),
        Err(AdmissionError::Capacity(_))
    ));
    let mut src = guest.source(FRAME);
    src.horizon = 1;
    assert!(matches!(
        guest
            .builder(None)?
            .capture_checkpoints(src)?
            .bind(id, false, |_, _, _| shorten(0, 1024)),
        Err(AdmissionError::Split { excess, cause }) if excess.chunk == 0 && excess.phase == "expansion"
            && excess.required_bytes == 1025 && excess.conflicts.len()==2
            && matches!(*cause,ChunkingError::Capacity(CapacityError::Horizon {chunks:1}))
    ));
    let caps = ChunkCaps {
        keccak_calls: Some(511),
        ..ChunkCaps::default()
    };
    assert!(matches!(
        guest
            .builder(None)?
            .with_caps(caps)?
            .capture_checkpoints(guest.source(FRAME)),
        Err(ChunkingError::Capacity(CapacityError::Operation {
            chunk: 1,
            fact: 0
        }))
    ));
    let pinned = guest
        .builder(Some(&[15]))?
        .capture_checkpoints(guest.source(FRAME))?;
    assert_eq!(pinned.trial.cuts, guest.versioned(&pinned, &[], true)?);
    drop(pinned);
    guest.statement.device.outputs.push(42);
    assert!(guest
        .builder(None)?
        .capture_checkpoints(guest.source(FRAME))
        .is_err());
    assert_eq!(VersionCounts::take(), VersionCounts::default());
    Ok(())
}

// keep: (c) An admissible final M shape cannot override an earlier failed joint placement.
#[test]
fn rollback_at_intermediate_placement() -> TestResult {
    let guest = fixture(HashSuite::Keccak256, asm::jolt_success())?;
    let mut builder = guest.builder(None)?;
    let capacity = CapacityRule::default().round(5)?;
    builder.cut.joint.as_mut().ok_or("joint")?.refuse_first_at_m = Some(u64::from(capacity));
    let plan = builder.capture_checkpoints(guest.source(FRAME))?;
    let failed = plan
        .metrics
        .probes
        .iter()
        .find(|p| !p.accepted)
        .ok_or("missing refusal")?;
    assert_eq!((failed.row, failed.m_total), (10, 5));
    assert_eq!(
        (plan.metrics.rollbacks, plan.metrics.replayed_segments),
        (1, 1)
    );
    assert_eq!(plan.trial.cuts, guest.versioned(&plan, &[9], false)?);
    let mut oracle = plan.trial.origins[0].cutter.fork_origin()?;
    let source = &plan.source;
    let d = &source.directory;
    let mut boundaries = Vec::new();
    source.replay.replay(
        d.fragment(0, &source.data)?,
        d.cursor(0)?,
        d.cursor(1)?,
        |row, after| -> Checked<()> {
            let (fact, event) = lower(
                guest.prep.bytecode(),
                after.checkpoint.row as usize - 1,
                &row.row,
                row.second_word,
            )?;
            if let Some(cut) = oracle.push_source(fact, event.as_ref())? {
                cut.successor?;
                boundaries.push((after.checkpoint.row, cut.prefix_rows));
            }
            Ok(())
        },
    )?;
    assert_eq!(boundaries, [(10, 9)]);
    let plain = guest
        .builder(None)?
        .capture_checkpoints(guest.source(FRAME))?;
    assert_eq!(plain.trial.cuts.len(), 1);
    assert_eq!(
        plain.trial.cuts[0]
            .records
            .integer_counts
            .iter()
            .sum::<u64>(),
        17
    );
    Ok(())
}

// keep: (c) A suffix without room for a first operation forces the preceding choice earlier.
#[test]
fn backtracking_and_pad() -> TestResult {
    let guest = fixture(HashSuite::Sha3_256, asm::jolt_success())?;
    let src = guest.source(FRAME);
    let id = src.generation;
    let plan = guest.builder(None)?.capture_checkpoints(src)?;
    let reference = guest.versioned(&plan, &[1499], false)?;
    let bound = plan.bind(id, false, |_, cuts, _| match cuts[0].geometry.end {
        4200 => shorten(0, 1500),
        1500 => shorten(1, 1500),
        _ => Decision::Accept,
    })?;
    assert_eq!(bound.cuts(), reference);
    assert_eq!(bound.metrics().retries, 2);
    let no_pad = program(HashSuite::Sha3_256, asm::jolt_success(), false)?;
    let src = no_pad.source(FRAME);
    let id = src.generation;
    let plan = no_pad.builder(None)?.capture_checkpoints(src)?;
    assert!(matches!(
        plan.bind(id, false, |_, _, _| shorten(0, 1500)),
        Err(AdmissionError::Split{cause,..}) if matches!(*cause,ChunkingError::UnsupportedExecution)
    ));
    Ok(())
}

// keep: (c) Cuts on either side of a straddling store retain both lanes exactly once.
#[test]
fn interior_request_preserves_the_whole_operation() -> TestResult {
    let guest = fixture(HashSuite::Keccak256, asm::jolt_success())?;
    let src = guest.source(FRAME);
    let id = src.generation;
    let plan = guest.builder(None)?.capture_checkpoints(src)?;
    let expected = guest.versioned(&plan, &[1480, 1481], false)?;
    let bound = plan.bind(id, false, |_, cuts, _| match cuts.len() {
        1 => shorten(0, 1480),
        2 => shorten(1, 1481),
        _ => Decision::Accept,
    })?;
    assert_eq!(bound.cuts(), expected);
    assert_eq!(bound.cuts()[1].straddles, [0, 1]);
    assert_eq!(bound.cuts()[2].straddles, [2, 1]);
    let source = bound.source();
    let mut fragment = source.directory.fragment(1, &source.data)?;
    let mut bad = source.directory.cursor(2)?;
    bad.checkpoint.registers[17] ^= 1;
    fragment.exit = bad.checkpoint;
    assert!(source
        .replay
        .replay(fragment, source.directory.cursor(1)?, bad, |_, _| Ok::<
            _,
            SegmentError,
        >(
            ()
        ))
        .is_err());
    Ok(())
}

// keep: (d) Replay each split from its own checkpoint and seal the same bytes as the versioned CPU.
#[test]
fn split_proofs_match_versioned_assembly() -> TestResult {
    use crate::backend::BinaryJoltBackend;
    use binary_jolt_tracer::segment::Fragment;
    for suite in HashSuite::ALL {
        let words = [
            asm::auipc(10, 2),
            asm::addi(5, 0, 3),
            asm::addi(6, 0, -1),
            asm::sd(10, 6, 1),
            asm::ld(7, 10, 1),
            asm::addi(0, 0, 0),
            asm::sd(10, 0, 1),
            asm::addi(0, 0, 0),
            asm::jolt_success(),
        ];
        let mut guest = admitted_words(suite, &words, true, 1 << 14)?;
        guest.log_T = TraceExponent::literal::<6>();
        let src = guest.source(FRAME);
        let id = src.generation;
        let _ = VersionCounts::take();
        let plan = guest.builder(None)?.capture_checkpoints(src)?;
        let expected = guest.versioned(&plan, &[3, 6], false)?;
        let origin = &plan.trial.origins[0];
        let mut trial = Trial::new(origin.cutter.fork_origin()?, &origin.cursor)?;
        let mut scratch = Scratch::default();
        let view = Replay {
            directory: &plan.source.directory,
            data: &plan.source.data,
            context: &plan.source.replay,
        };
        scratch.load(&view, 0, &trial.cutter, &mut Metrics::default())?;
        trial.cutter.cycles = 4;
        for step in &scratch.rows[..3] {
            trial.operation(std::slice::from_ref(step))?;
        }
        // Buffer the actual straddling store and load as one operation. Only the store fits.
        trial.operation(&scratch.rows[3..5])?;
        assert_eq!(trial.cuts, expected[..1]);
        assert_eq!(trial.cutter.row_count(), 2);
        trial.operation(&scratch.rows[5..6])?;
        trial.close(false)?;
        assert_eq!(trial.cuts, expected[..2]);
        let bound = plan.bind(id, false, |_, cuts, _| match cuts.len() {
            1 => shorten(0, 3),
            2 => shorten(1, 6),
            _ => Decision::Accept,
        })?;
        assert_eq!(bound.cuts(), expected);
        let source = bound.source();
        let mut facts = Vec::new();
        let mut crossings = Vec::new();
        let mut pins = Vec::new();
        for cut in bound.cuts() {
            let entry = cut.start.checkpoint;
            let exit = cut.end.checkpoint;
            let fragment = Fragment {
                entry,
                exit,
                tape: &source.data.tape[entry.tape_cursor as usize..exit.tape_cursor as usize],
                ports: &[],
                post_words: &[],
            };
            source
                .replay
                .replay(fragment, cut.start, cut.end, |row, _| -> Checked<()> {
                    let (fact, crossing) = lower(
                        guest.prep.bytecode(),
                        facts.len(),
                        &row.row,
                        row.second_word,
                    )?;
                    if let Some(PortEvent::Straddle(event)) = crossing {
                        crossings.push(event);
                    }
                    facts.push(fact);
                    Ok(())
                })?;
            pins.push(cut.geometry.log_K_ram);
        }
        assert_eq!(crossings.len(), 3);
        let backend = BinaryJoltBackend::optimized();
        let mut replay = guest
            .builder(Some(&pins))?
            .with_untrusted_advice(FRAME, 256)?
            .with_validated_trace_and_ports(&facts, &[], &crossings)?;
        replay.queue_ports(&[], &crossings)?;
        let (mut replay, mut sealer) = replay.into_prover(&backend).into_parts();
        let mut assembled = Vec::new();
        for fact in facts {
            let cut = &bound.cuts()[assembled.len()];
            replay.cut.cycles = (cut.geometry.end - cut.start.checkpoint.row) as usize;
            if let Some(chunk) = replay.push_assembled(fact)? {
                assembled.push(chunk);
            }
        }
        assembled.push(replay.finish_assembled(None)?);
        assert_eq!(assembled.len(), bound.cuts().len());
        let mut replayed = assembled.into_iter();
        let mut cpu = guest.builder(None)?.with_untrusted_advice(FRAME, 256)?;
        cpu.cut.cycles = 3;
        let (cpu, mut reference) = cpu.into_prover(&backend).into_parts();
        let verifier = guest.prep.verifier();
        let result = cpu.plan_execution(
            |domains, image| guest.cpu(domains, image),
            |_| Ok(()),
            |assembler, planned| {
                let cut = &bound.cuts()[planned.index()];
                assert_eq!(planned.geometry(), cut.geometry);
                let actual = replayed.next().ok_or(ChunkingError::Dimension)?;
                let expected = assembler.assemble_planned(planned, || {})?;
                assert_eq!(actual.statement(), expected.statement());
                let actual = sealer.prove_assembled(actual, None)?.finish()?.chunk;
                let expected = reference.prove_assembled(expected, None)?.finish()?.chunk;
                for (chunk, common) in [
                    (&actual, sealer.advised_execution()),
                    (&expected, reference.advised_execution()),
                ] {
                    let header = inspect(&chunk.proof, verifier, &chunk.statement)
                        .map_err(|_| ChunkingError::Dimension)?;
                    assert_eq!(header.log_T(), guest.log_T);
                    let advice = header.advice().ok_or(ChunkingError::Dimension)?;
                    let binding = common.ok_or(ChunkingError::Dimension)?.binding();
                    assert_eq!(advice.digest, binding.digest);
                    assert_eq!(advice.n_max, binding.n_max);
                    assert_eq!(advice.identity, binding.identity);
                }
                assert_eq!(actual.proof, expected.proof);
                Ok(true)
            },
        )?;
        assert!(result.is_some() && replayed.next().is_none());
    }
    Ok(())
}

// keep: (c) A valid interval cannot authorize extra words or an incomplete port write.
#[test]
fn payload_bounds_follow_emitted_ports() -> TestResult {
    let guest = fixture(HashSuite::Sha3_256, asm::jolt_success())?;
    let mut plan = guest
        .builder(None)?
        .capture_checkpoints(guest.source(FRAME))?;
    let cut = &mut plan.trial.cuts[0];
    cut.validate_payload()?;
    let end = cut.end;
    assert_eq!(cut.single_words, 3);
    for delta in [-1, 1] {
        cut.end.post_cursor = end.post_cursor.checked_add_signed(delta).ok_or("post")?;
        assert!(cut.validate_payload().is_err());
        cut.end = end;
        cut.end.checkpoint.tape_cursor = end
            .checkpoint
            .tape_cursor
            .checked_add_signed(delta)
            .ok_or("tape")?;
        assert!(cut.validate_payload().is_err());
        cut.end = end;
    }
    cut.end.checkpoint.tape_cursor = cut.geometry.end + 1024;
    assert!(cut.validate_payload().is_err());
    cut.end.checkpoint.tape_cursor = 0;
    assert!(cut.validate_payload().is_err());
    Ok(())
}
