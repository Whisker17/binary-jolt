use super::{select_log_T, ChunkCaps, ChunkCensus, PlannedCut};
use crate::{
    continuation::{ChunkBuilder, ChunkingError, CutChunk, PortEvent},
    error::CapacityError,
    prover::ProverPreprocessing,
    witness_fixtures::asm,
};
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::{
    adapt_with_keccak_records, preprocess_with_configuration, trace_adapt, Execution,
};
use binary_jolt_tracer::{segment::Scout, BinaryJoltProgram, KeccakTrace, SourceTracerBackend};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, ContinuationScope, DescriptorFields, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    continuation::{Continuation, Role},
    program::MachineConfig,
    statement::{Statement, TraceExponent},
    whir::{params::ParameterSet, WhirBits},
};
use common::jolt_device::MemoryConfig;
use jolt_program::execution::TraceInputs;
use std::error::Error;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

// keep: (a) the largest supported exponent at or below the cap is chosen
#[test]
fn select_log_t_picks_largest_supported_under_cap() {
    let caps = ChunkCaps {
        log_T: Some(25),
        ..ChunkCaps::default()
    };
    assert_eq!(select_log_T([22, 26, 24, 25], &caps).ok(), Some(25));
    assert_eq!(select_log_T([20, 27, 23], &caps).ok(), Some(23));
    assert_eq!(select_log_T([20, 27], &ChunkCaps::default()).ok(), Some(27));
}

// keep: (a) no eligible exponent is a capacity error, not a panic
#[test]
fn select_log_t_errors_when_none_fits() {
    let caps = ChunkCaps {
        log_T: Some(21),
        ..ChunkCaps::default()
    };
    for supported in [&[22_u8, 26][..], &[]] {
        assert!(matches!(
            select_log_T(supported.iter().copied(), &caps),
            Err(CapacityError::Resource("log_T"))
        ));
    }
}

#[derive(Clone, Copy, Debug)]
enum Route {
    Facts,
    Segments,
    Compact,
    Replay,
}

struct Fixture {
    parameters: ParameterSet,
    non_text: Option<usize>,
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    log_T: TraceExponent,
    execution: Execution,
    memory: MemoryConfig,
    elf: Vec<u8>,
}

impl Fixture {
    fn new(short: bool, sponges: usize) -> Self {
        Self::with_gap(short, sponges, false)
    }

    fn with_gap(short: bool, sponges: usize, gap: bool) -> Self {
        let configuration = Configuration::RV64I
            .with(Addon::Zicclsm)
            .with(Addon::Xkeccak);
        let mut words = vec![
            asm::auipc(10, 2),
            asm::addi(11, 10, 256),
            asm::addi(12, 10, 512),
            asm::sd(10, 12, 768),
            asm::ld(13, 10, 768),
        ];
        // The 513th sponge starts the next scout segment.
        words.resize(512, asm::addi(0, 0, 0));
        if short {
            words[510] = KeccakCall::Sha3_256_64.word();
        }
        words.extend(std::iter::repeat_n(KeccakCall::KeccakF.word(), sponges));
        if gap {
            words.insert(768, asm::addi(0, 0, 0));
        }
        words.extend([asm::addi(0, 0, 0), asm::jolt_success()]);
        Self::from_words(configuration, &words, 1 << 16, |_| {})
    }

    #[expect(clippy::unwrap_used, reason = "the fixture must trace a valid guest")]
    fn from_words(
        configuration: Configuration,
        words: &[u32],
        heap_size: u64,
        restrict: impl FnOnce(&mut DescriptorFields),
    ) -> Self {
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        let memory = MemoryConfig {
            max_input_size: 0,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size,
            program_size: None,
        };
        let program =
            preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
        let bytecode = program.bytecode.with_continuations().unwrap();
        let memory = program.memory_config;
        let output = trace_adapt(
            &elf,
            &[],
            &memory,
            DecodeMode::Strict,
            &bytecode,
            &program.image,
            program.entry_pc,
        )
        .unwrap();
        let machine = MachineConfig::default();
        let row = rows::benchmark_for_configuration(
            configuration,
            machine.program,
            ContinuationScope::TestChunks,
        )
        .unwrap();
        let mut fields = row.fields().clone();
        restrict(&mut fields);
        let row = RegistrationDescriptor::new(fields).unwrap();
        let preprocessing = ProverPreprocessing::admitted(
            bytecode,
            program.image,
            machine,
            (),
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
            program.entry_pc,
        )
        .unwrap();
        let statement = Statement {
            device: output.device,
            continuation: None,
        };
        Self {
            parameters: ParameterSet::default(),
            non_text: None,
            preprocessing,
            statement,
            log_T: TraceExponent::literal::<12>(),
            execution: output.trace,
            memory,
            elf,
        }
    }

    fn builder<'a>(
        &'a self,
        cap: u64,
        pins: Option<&'a [u8]>,
    ) -> Result<ChunkBuilder<'a, WhirBits>, ChunkingError> {
        ChunkBuilder::new(
            &self.preprocessing,
            &self.statement,
            self.log_T,
            pins,
            &self.parameters,
        )?
        .with_caps(ChunkCaps {
            keccak_calls: Some(cap),
            ..Default::default()
        })
    }

    fn replay(&self, mut scout: Scout) -> Result<Execution, ChunkingError> {
        let mut raw = KeccakTrace::default();
        while let Some(segment) = scout.next_segment()? {
            scout.replay_boundary(&segment, |row, replay| {
                let end = raw.rows.len() as u64 + 1;
                let point = replay.cut_at(end)?;
                assert_eq!(point.checkpoint().row, end);
                assert_eq!(point.checkpoint().pc, row.row.next_pc());
                raw.rows.push(row.row);
                raw.ports.extend(row.port);
                raw.second_words.extend(row.second_word);
                raw.gf_pairs.extend(row.gf_pair);
                Ok::<_, ChunkingError>(())
            })??;
        }
        let replayed = adapt_with_keccak_records(
            self.preprocessing.bytecode(),
            &self.preprocessing.image(),
            &scout.device().memory_layout,
            self.preprocessing.verifier().program().metadata().entry_pc,
            raw,
        )
        .map_err(|_| ChunkingError::Dimension)?;
        assert_eq!(replayed.source_rows, self.execution.source_rows);
        assert_eq!(replayed.facts, self.execution.facts);
        assert_eq!(replayed.ports, self.execution.ports);
        Ok(replayed)
    }

    fn plan(
        &self,
        route: Route,
        cap: u64,
        pins: Option<&[u8]>,
        horizon: Option<u32>,
    ) -> Result<Vec<PlannedCut>, ChunkingError> {
        let mut builder = self.builder(cap, pins)?;
        builder.cut.horizon = horizon;
        let mut cuts = Vec::new();
        let bytecode = self.preprocessing.bytecode();
        let start = |domains, image: &[(u64, u64)]| -> Result<_, ChunkingError> {
            let source = BinaryJoltProgram::from_elf_bytes_with_profile(
                self.elf.clone(),
                bytecode.configuration().source_profile(),
            );
            Ok(
                SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict)
                    .start_scout_with_ram(
                        &source,
                        TraceInputs::new(vec![], vec![], vec![], self.memory),
                        domains,
                        Some(image),
                    )?,
            )
        };
        if matches!(route, Route::Segments) {
            let mut replays = 0;
            let _ = builder.plan_execution(
                start,
                |scout| {
                    assert_eq!(scout.device(), &self.statement.device);
                    Ok(())
                },
                |_, plan| {
                    replays += plan.boundary_replays();
                    cuts.push(plan.geometry());
                    Ok::<_, ChunkingError>(true)
                },
            )?;
            assert_eq!(replays, cuts.len() - 1);
            return Ok(cuts);
        }
        let mut cutter = builder.cut;
        let replayed;
        let trace = if matches!(route, Route::Replay) {
            replayed = self.replay(start(
                cutter.record_domains()?,
                &builder.assembly.initial_ram,
            )?)?;
            &replayed
        } else {
            &self.execution
        };
        let mut facts = trace.facts[..trace.source_rows].to_vec();
        if let Some(at) = self.non_text {
            facts[at].next_pc += 2;
        }
        let compact = !matches!(route, Route::Facts);
        if compact {
            cutter = cutter.start_scouting()?;
        } else {
            cutter.queue_port_calls(&trace.ports)?;
        }
        let mut end = 0;
        let mut collect = |cut: CutChunk, terminal: bool| {
            let start = end as usize;
            end += cut.admitted_rows() as u64;
            if !compact {
                assert_eq!(cut.rows, facts[start..end as usize]);
            }
            if let Some(at) = self.non_text.filter(|_| !terminal) {
                assert_eq!(end, at as u64);
            }
            let role = match (cuts.is_empty(), terminal) {
                (true, true) => Role::Single,
                (true, false) => Role::First,
                (false, true) => Role::Last,
                (false, false) => Role::Middle,
            };
            cuts.push(PlannedCut {
                end,
                role,
                log_K_ram: cut.log_K_ram().ok_or(ChunkingError::Dimension)?,
            });
            cut.successor
        };
        let mut ports = PortEvent::merge(&trace.ports, &trace.straddles).peekable();
        for (cycle, &fact) in facts.iter().enumerate() {
            let event = ports.next_if(|event| event.adapted_cycle() == cycle);
            let cut = if compact {
                cutter.push_source(fact, event.as_ref())?
            } else {
                cutter.push(fact)?
            };
            if let Some(cut) = cut {
                collect(cut, false)?;
            }
        }
        assert!(ports.next().is_none());
        collect(
            if compact {
                cutter.finish_source()?
            } else {
                cutter.finish(None)?
            },
            true,
        )?;
        Ok(cuts)
    }

    fn routes(&self) -> [Route; 3] {
        let scout = if self.non_text.is_some() {
            Route::Compact
        } else {
            Route::Segments
        };
        [Route::Facts, scout, Route::Replay]
    }

    fn compare(
        &self,
        cap: u64,
        pins: Option<&[u8]>,
        split: Option<u64>,
    ) -> Result<(), ChunkingError> {
        let [facts, scout, replay] = self.routes();
        let oracle = self.plan(facts, cap, pins, None)?;
        let ends: Vec<_> = split
            .into_iter()
            .chain([self.execution.source_rows as u64])
            .collect();
        assert_eq!(oracle.iter().map(|cut| cut.end).collect::<Vec<_>>(), ends);
        if let Some(pins) = pins {
            assert_eq!(
                oracle.iter().map(|cut| cut.log_K_ram).collect::<Vec<_>>(),
                pins
            );
        }
        for route in [scout, replay] {
            assert_eq!(
                self.plan(route, cap, pins, None)?,
                oracle,
                "{route:?} at {cap}"
            );
        }
        Ok(())
    }
}

// keep: (c) the 513th sponge doubles the padded count even with one short call
#[test]
fn keccak_segment_seam_matches_both_row_cutters() -> Result<(), ChunkingError> {
    for (short, cap) in [(false, 512), (true, 1024)] {
        for calls in [511, 512, 513] {
            let trace = Fixture::new(short, calls);
            trace.compare(cap, None, (calls == 513).then_some(1024))?;
            if calls == 512 {
                trace.compare(cap + 1, None, None)?;
                if short {
                    trace.compare(cap - 1, None, Some(768))?;
                }
            }
        }
    }
    Ok(())
}

// keep: (a) every planner refuses an indivisible first call and an exhausted horizon
#[test]
fn keccak_minimum_and_horizon_refuse_before_binding() -> Result<(), ChunkingError> {
    let mut trace = Fixture::new(false, 1);
    let mut split = Fixture::with_gap(true, 257, true);
    for carried in [false, true] {
        trace.non_text = carried.then_some(511);
        split.non_text = carried.then_some(768);
        if carried {
            split.compare(512, None, Some(768))?;
        }
        for route in trace.routes() {
            assert!(
                matches!(
                    trace.plan(route, 511, None, None),
                    Err(ChunkingError::Capacity(CapacityError::Operation {chunk: 1, fact})) if fact == usize::from(carried)
                ),
                "{route:?}"
            );
            assert!(
                matches!(
                    split.plan(route, 512, None, Some(1)),
                    Err(ChunkingError::Capacity(CapacityError::Horizon {
                        chunks: 1
                    }))
                ),
                "{route:?}"
            );
        }
    }
    Ok(())
}

// keep: (a) a short PAD cut preserves both pinned RAM exponents and the executed length
#[test]
fn joint_keccak_height_preserves_short_cut_geometry() -> Result<(), ChunkingError> {
    let trace = Fixture::new(true, 257);
    let pins = [12, 13];
    trace.compare(512, Some(&pins), Some(768))?;
    let mut builder = trace.builder(512, Some(&pins))?;
    builder.queue_port_calls(&trace.execution.ports)?;
    let (first, _) = builder.extend(&trace.execution.facts)?;
    let first = first.ok_or(ChunkingError::Dimension)?;
    assert_eq!(
        first
            .statement
            .continuation
            .as_ref()
            .and_then(Continuation::t_c),
        Some(768)
    );
    Ok(())
}

// keep: (c) At T26 the second occupied partition halves the largest admissible population.
#[test]
fn keccak_joint_domain_at_production_cap() -> Result<(), ChunkingError> {
    let mut trace = Fixture::new(true, 1);
    trace.log_T = TraceExponent::literal::<26>();
    let builder = trace.builder(1 << 23, None)?;
    let capped = builder.cut.caps.ok_or(ChunkingError::Dimension)?;
    let mut census = ChunkCensus::default();
    for (short, limit) in [(0, 1 << 23), (1, 1 << 22)] {
        for calls in [limit - 1, limit, limit + 1] {
            census.calls.keccak = [short, calls];
            assert_eq!(
                capped.record_excess(
                    trace
                        .preprocessing
                        .program()
                        .metadata()
                        .profile
                        .configuration(),
                    &census
                ),
                (calls > limit).then_some("keccak_calls")
            );
        }
    }
    Ok(())
}

// keep: (a) replay preserves an interior boundary and both pins, and refuses a shifted EOF
#[test]
fn fixed_ends_are_exact() -> Result<(), ChunkingError> {
    let trace = Fixture::new(false, 1);
    let mut cuts = [
        PlannedCut {
            end: 100,
            role: Role::First,
            log_K_ram: 12,
        },
        PlannedCut {
            end: trace.execution.source_rows as u64,
            role: Role::Last,
            log_K_ram: 13,
        },
    ];
    let replay = |cuts: &[PlannedCut]| -> Result<(), ChunkingError> {
        let mut cutter = trace
            .builder(512, None)?
            .with_fixed_cuts(cuts)?
            .into_admission()?;
        cutter.queue_port_calls(&trace.execution.ports)?;
        let mut emitted = 0;
        for &fact in &trace.execution.facts[..trace.execution.source_rows] {
            if let Some(cut) = cutter.push(fact)? {
                assert_eq!((cut.rows, cut.log_K_ram()), (100, Some(12)));
                cut.successor?;
                emitted += 1;
            }
        }
        assert_eq!(emitted, 1);
        let last = cutter.finish_admitted()?;
        assert_eq!(
            (last.rows, last.log_K_ram()),
            (trace.execution.source_rows - 100, Some(13))
        );
        Ok(())
    };
    replay(&cuts)?;
    cuts[1].end += 1;
    assert!(matches!(
        replay(&cuts),
        Err(ChunkingError::FixedBoundary { chunk: 1, .. })
    ));
    Ok(())
}

// keep: (b) a fixed cut must name the rejected snapshot or the missing replay rows
#[test]
fn fixed_profile_reports_snapshot_and_length() -> Result<(), Box<dyn Error>> {
    use crate::continuation::{capacity::CapacityProfile, DeclarationRule, RunProfile};
    let mut words = vec![asm::auipc(10, 128)];
    words.resize(31, asm::addi(0, 0, 0));
    words.extend([
        asm::sd(10, 10, 0),
        asm::sd(10, 0, 0),
        asm::addi(0, 0, 0),
        asm::jolt_success(),
    ]);
    let config = Configuration::RV64I
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let mut trace = Fixture::from_words(config, &words, 1 << 20, |fields| {
        fields.sizes.ram_bits = 3 << 16;
        fields.statement_caps.snapshot_bits_max = 16;
        fields.statement_caps.chunk_count_max = 2;
    });
    trace.log_T = TraceExponent::literal::<5>();
    let row = trace
        .preprocessing
        .verifier()
        .registration()?
        .ok_or(ChunkingError::Dimension)?;
    let profile = RunProfile::resolve(row, 5, Some(CapacityProfile::default()))?;
    let cuts = [
        PlannedCut {
            end: 32,
            role: Role::First,
            log_K_ram: 17,
        },
        PlannedCut {
            end: trace.execution.source_rows as u64,
            role: Role::Last,
            log_K_ram: 17,
        },
    ];
    let replay = |rows: usize| -> Result<(), ChunkingError> {
        let mut cutter = trace
            .builder(512, None)?
            .with_fixed_cuts(&cuts)?
            .with_run_profile(profile.clone(), DeclarationRule::Profile)?
            .into_admission()?;
        for &fact in &trace.execution.facts[..rows] {
            assert!(cutter.push(fact)?.is_none());
        }
        cutter.finish_next()?.successor
    };
    let snapshot = replay(33);
    assert!(
        matches!(&snapshot, Err(ChunkingError::FixedBoundary { chunk: 0, source })
            if matches!(**source, ChunkingError::SnapshotLimit { bits: 17, cap: 16 })),
        "{snapshot:?}"
    );
    let short = replay(31);
    assert!(
        matches!(&short, Err(ChunkingError::FixedBoundary { chunk: 0, source })
            if matches!(**source, ChunkingError::FixedLength { expected: 32, actual: 31 })),
        "{short:?}"
    );
    Ok(())
}

// keep: (b) M1 must vary the declaration while holding the cut and RAM exponent fixed
#[cfg(feature = "test-utils")]
#[test]
fn fixed_profile_trials_use_the_selected_capacity_rule() -> Result<(), Box<dyn Error>> {
    use crate::continuation::{
        capacity::{CapacityProfile, CapacityRule},
        DeclarationRule, RunProfile,
    };
    use binary_jolt_arith::{family::capacity::RecordType, keccak::KeccakPartition};
    let trace = Fixture::new(false, 9);
    let ty = RecordType::Keccak(KeccakPartition::Sponge);
    let row = trace
        .preprocessing
        .verifier()
        .registration()?
        .ok_or(ChunkingError::Dimension)?;
    let profile = RunProfile::resolve(
        row,
        trace.log_T.get(),
        Some(CapacityProfile::from_capacities([(ty, 10)])?),
    )?;
    let rows = trace.execution.source_rows;
    let cuts = [PlannedCut {
        end: rows as u64,
        role: Role::Single,
        log_K_ram: 13,
    }];
    for (rule, expected) in [(CapacityRule::Exact, 9), (CapacityRule::default(), 10)] {
        let builder = trace
            .builder(512, None)?
            .with_fixed_cuts(&cuts)?
            .with_run_profile(profile.clone(), DeclarationRule::Trial)?
            .with_trial_rule(rule)?;
        let counters = builder.counters();
        let mut cutter = builder.into_admission()?;
        cutter.queue_port_calls(&trace.execution.ports)?;
        for &fact in &trace.execution.facts[..rows] {
            assert!(cutter.push(fact)?.is_none());
        }
        let cut = cutter.finish_next()?;
        assert!(cut.is_terminal());
        assert_eq!((cut.rows, cut.log_K_ram()), (rows, Some(13)));
        assert_eq!(
            cut.declared_profile().and_then(|p| p.capacity(ty)),
            Some(expected)
        );
        cut.successor?;
        let stats = counters.snapshot();
        assert_eq!(
            (stats.trials, stats.refused_trial, stats.outside_profile),
            (1, 0, 0)
        );
    }
    Ok(())
}

// keep: (c) segmented replay and scalar cuts agree across the 512-call slab boundary
#[test]
fn profiled_scout_publishes_the_same_port_cuts() -> Result<(), Box<dyn Error>> {
    use crate::continuation::{capacity::CapacityProfile, DeclarationRule, RunProfile};
    use binary_jolt_arith::{family::capacity::RecordType, keccak::KeccakPartition};
    for (calls, bound) in [(515, 257), (515, 512), (9, 10)] {
        let fixture = Fixture::new(false, calls);
        let bytecode = fixture.preprocessing.bytecode();
        let source = BinaryJoltProgram::from_elf_bytes_with_profile(
            fixture.elf.clone(),
            bytecode.configuration().source_profile(),
        );
        let row = fixture
            .preprocessing
            .verifier()
            .registration()?
            .ok_or(ChunkingError::Dimension)?;
        let ty = RecordType::Keccak(KeccakPartition::Sponge);
        let mut setup = [0_u64; 4];
        for rule in [DeclarationRule::Profile, DeclarationRule::Trial] {
            let profile = CapacityProfile::from_capacities([(ty, bound)])?;
            let run = RunProfile::resolve(row, fixture.log_T.get(), Some(profile))?;
            let builder = fixture.builder(512, None)?.with_run_profile(run, rule)?;
            let counters = builder.counters();
            let mut ends = Vec::new();
            let execution = builder.plan_execution(
                |domains, image| {
                    Ok::<_, ChunkingError>(
                        SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict)
                            .start_scout_with_ram(
                                &source,
                                TraceInputs::new(vec![], vec![], vec![], fixture.memory),
                                domains,
                                Some(image),
                            )?,
                    )
                },
                |scout| {
                    assert_eq!(scout.device(), &fixture.statement.device);
                    Ok(())
                },
                |_, plan| {
                    ends.push(plan.geometry().end);
                    Ok(true)
                },
            )?;
            assert!(execution.is_some());
            let end = fixture.execution.source_rows as u64;
            let first = 512 + u64::from(bound);
            let expected = if calls == 9 {
                vec![end]
            } else if bound == 512 {
                vec![first, end]
            } else {
                vec![first, first + u64::from(bound), end]
            };
            assert_eq!(ends, expected);
            let stats = counters.snapshot();
            assert_eq!(
                stats.replayed,
                ends.iter().rev().nth(1).copied().unwrap_or(0)
            );
            assert!(stats.first_cut_ns > 0 && stats.first_cut_ns <= stats.planning_ns);
            if rule == DeclarationRule::Profile {
                setup = stats.predicate_calls;
                assert_eq!(stats.trials, 0);
            } else {
                assert_eq!(
                    stats.predicate_calls.iter().sum::<u64>() - setup.iter().sum::<u64>(),
                    stats.trials + stats.refused_trial
                );
                assert_eq!(
                    stats.trials + stats.refused_trial + stats.outside_profile,
                    ends.len() as u64
                );
            }
            if calls == 9 {
                assert_eq!(stats.first_cut_ns, stats.planning_ns);
            } else if bound == 512 {
                assert!(stats.bulk_accepted > 0);
            } else {
                assert!(stats.bulk_rejected > 0);
            }
        }
    }
    Ok(())
}
