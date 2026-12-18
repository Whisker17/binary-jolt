use super::*;
#[cfg(feature = "test-utils")]
use binary_jolt_tracer::segment::{RecordDomains, Scout};

/// Pushes `facts` until the first cut, with a commit callback that records its call.
fn first_cut(
    builder: &mut ChunkBuilder<'_, WhirBits>,
    facts: &[CycleFacts],
    change: impl FnOnce(&mut CutChunk),
) -> (Result<(), ChunkingError>, bool) {
    let mut committed = false;
    for &fact in facts {
        let cut = match builder.cut.push(fact) {
            Ok(None) => continue,
            Ok(Some(mut cut)) => {
                change(&mut cut);
                Ok(Some(cut))
            }
            Err(error) => Err(error),
        };
        let commit = |_: &mut ChunkAssembler<'_, WhirBits>,
                      _: &BinaryJoltWitness,
                      _: &[(u64, u64)]|
         -> Result<(SnapshotIdentity, ()), ChunkingError> {
            committed = true;
            Err(ChunkingError::Dimension)
        };
        let result = builder.build_cut(cut, commit).map(|_| ());
        return (result, committed);
    }
    (Ok(()), committed)
}

/// The preflight refusal a chunk-builder case exercises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Preflight {
    Fits,
    Memory,
    Tiles,
    Geometry,
}

// keep: (b) refuses memory, compilation and geometry limits before committing a MUL chunk
#[test]
fn chunk_preflight_refuses_before_the_snapshot_commit() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8), asm::addi(5, 0, 3)];
    words.extend([mul(6, 5, 5); 5]);
    words.push(asm::jolt_success());
    let descriptor = rows::fixture(configuration, 2).unwrap();
    let (preprocessing, statement, facts) =
        committed_program(&words, configuration, Some(&descriptor));
    let parameters = Default::default();
    let limit = fit::fact_bytes(1 << TraceExponent::literal::<5>().get()).unwrap();
    for case in [Preflight::Memory, Preflight::Tiles, Preflight::Geometry] {
        let mut builder = ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )
        .unwrap()
        .with_memory_limit(if case == Preflight::Memory {
            limit
        } else {
            u64::MAX
        });
        // Two MUL records per chunk force a cut after the second MUL.
        let budget = builder.cut.budget.as_mut().unwrap();
        let mul_domain = budget.m_domains[MOpcode::MUL as usize].unwrap();
        Arc::make_mut(&mut budget.limits).domains[mul_domain] = 2;
        if case == Preflight::Tiles {
            builder.assembly.registration = Some(descriptor.with_test_tile_cap(0));
        }
        let (result, committed) = first_cut(&mut builder, &facts, |cut| {
            let census = cut.census.as_mut().unwrap();
            assert_eq!(census.m[MOpcode::MUL as usize], 2);
            if case == Preflight::Geometry {
                // More MUL records than the chunk has cycles cannot be placed.
                census.m[MOpcode::MUL as usize] =
                    (1_u64 << TraceExponent::literal::<5>().get()) + 1;
            }
        });
        let expected = match case {
            Preflight::Memory => matches!(
                result,
                Err(ChunkingError::Capacity(CapacityError::Memory {
                    chunk: 0,
                    limit: refused,
                    ..
                })) if refused == limit
            ),
            Preflight::Tiles => matches!(
                result,
                Err(ChunkingError::Capacity(CapacityError::Resource("tiles")))
            ),
            Preflight::Geometry | Preflight::Fits => matches!(
                result,
                Err(ChunkingError::Capacity(CapacityError::Geometry {
                    chunk: 0
                }))
            ),
        };
        assert!(expected, "{case:?}: {result:?}");
        assert!(!committed, "{case:?}");
    }
}

// keep: (b) refuses the carryless chunk's tiles and geometry before snapshot commitment
#[test]
fn chunk_preflight_places_carryless_records_before_the_snapshot_commit() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Xgf128)
        .with(Addon::Zbc);
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8), asm::addi(5, 0, 3)];
    words.extend([clmul(6, 5, 5); 2]);
    words.push(asm::jolt_success());
    let descriptor = rows::fixture(configuration, 2).unwrap();
    let (preprocessing, statement, facts) =
        committed_program(&words, configuration, Some(&descriptor));
    let parameters = Default::default();
    for case in [Preflight::Fits, Preflight::Tiles, Preflight::Geometry] {
        let mut builder = ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )
        .unwrap()
        .with_memory_limit(u64::MAX);
        // One carryless record per chunk forces a cut after the first CLMUL.
        let budget = builder.cut.budget.as_mut().unwrap();
        let carryless = budget.binary_domains[1][0].unwrap();
        Arc::make_mut(&mut budget.limits).domains[carryless] = 1;
        if case == Preflight::Tiles {
            builder.assembly.registration = Some(descriptor.with_test_tile_cap(0));
        }
        let (result, committed) = first_cut(&mut builder, &facts, |cut| {
            let calls = &mut cut.census.as_mut().unwrap().calls;
            assert_eq!(calls.carryless, [1, 0, 0]);
            if case == Preflight::Geometry {
                // The carryless family exponent leaves the supported range.
                calls.carryless[0] = (1 << MAX_FAMILY_EXPONENT) + 1;
            }
        });
        // The commit callback refuses with `Dimension` once it runs.
        let expected = match case {
            Preflight::Fits => matches!(result, Err(ChunkingError::Dimension)),
            Preflight::Tiles => matches!(
                result,
                Err(ChunkingError::Capacity(CapacityError::Resource("tiles")))
            ),
            Preflight::Geometry | Preflight::Memory => matches!(
                result,
                Err(ChunkingError::Capacity(CapacityError::Geometry {
                    chunk: 0
                }))
            ),
        };
        assert!(expected, "{case:?}: {result:?}");
        assert_eq!(committed, case == Preflight::Fits, "{case:?}");
    }
}

// keep: (b) the discovered host-memory limit refuses a chunk without a multi-GiB build
#[test]
fn the_builder_enforces_its_discovered_host_memory_limit() {
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8)];
    words.push(asm::jolt_success());
    let (preprocessing, statement, facts) =
        committed_program(&words, Configuration::RV64I.with(Addon::Zicclsm), None);
    let parameters = Default::default();
    let facts_only =
        std::mem::size_of::<CycleFacts>() as u64 * TraceExponent::literal::<8>().cycles() as u64;
    let mut builder = ChunkBuilder::new_with_host_memory(
        &preprocessing,
        &statement,
        TraceExponent::literal::<8>(),
        None,
        &parameters,
        || Some(facts_only),
    )
    .unwrap();
    assert_eq!(builder.cut.memory_limit, Some(facts_only));
    for fact in facts {
        assert!(builder.push(fact).unwrap().is_none());
    }
    let result = builder.finish();
    assert!(
        matches!(
            result,
            Err(ChunkingError::Capacity(CapacityError::Memory { chunk: 0, bytes, limit }))
                if limit == facts_only && bytes > limit
        ),
        "{:?}",
        result.err()
    );
}

#[cfg(feature = "test-utils")]
pub(super) fn scout_start(
    preprocessing: &ProverPreprocessing<WhirBits>,
    words: &[u32],
) -> impl Fn(RecordDomains, &[(u64, u64)]) -> Result<Scout, ChunkingError> {
    use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
    use jolt_program::execution::TraceInputs;

    let configuration = preprocessing.bytecode().configuration();
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: FIXTURE_HEAP_SIZE,
        program_size: None,
    };
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
    let source =
        BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile());
    let tracer = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict);
    move |domains, image| {
        Ok(tracer.start_scout_with_ram(
            &source,
            TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), program.memory_config),
            domains,
            Some(image),
        )?)
    }
}

#[cfg(feature = "test-utils")]
// keep: (b) the next MULHSU would exceed the cycle budget even though all 996 calls fit.
#[test]
fn ordinary_and_scouted_cuts_charge_ladder_capacities() -> Result<(), ChunkingError> {
    use crate::continuation::capacity::{CapacityPolicy, CapacityProfile};
    let config = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let row = rows::fixture(config, 2).unwrap();
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8), asm::addi(5, 0, 3)];
    for (funct3, count) in [(0, 257), (1, 257), (2, 482)] {
        words.extend(std::iter::repeat_n(mul(6, 5, 5) | (funct3 << 12), count));
    }
    words.push(asm::jolt_success());
    let (pp, statement, facts) = committed_program(&words, config, Some(&row));
    let parameters = Default::default();
    let builder = || {
        ChunkBuilder::new(
            &pp,
            &statement,
            TraceExponent::literal::<10>(),
            None,
            &parameters,
        )
    };
    let mut direct = builder()?.admitting();
    let (first, rest) = direct.extend(&facts)?;
    let (extra, rest) = direct.extend(rest)?;
    assert!(extra.is_none() && rest.is_empty());
    let chunks = [first.unwrap(), direct.finish()?];
    let expected = [&[(257, 320), (257, 320), (384, 384)][..], &[(98, 112)][..]];
    let mut seen = 0;
    let execution = builder()?.admitting().plan_execution(
        scout_start(&pp, &words),
        |_| Ok(()),
        |assembler, plan| {
            let direct = &chunks[seen];
            let admission = direct.admission.as_ref().unwrap();
            let entries = admission.declared_records().unwrap();
            let actual = entries.iter().map(|e| (e.count().unwrap(), e.capacity()));
            assert!(actual.eq(expected[seen].iter().copied()), "{entries:?}");
            let profile = CapacityProfile::new(entries);
            assert_eq!(plan.declared_profile(), Some(&profile));
            assert_eq!(
                direct.witness.capacity_policy(),
                &CapacityPolicy::Profile(profile)
            );
            let scouted = assembler.build_planned(plan)?;
            assert_eq!(scouted.statement, direct.statement);
            assert_eq!(scouted.admission.unwrap().declared_records(), Some(entries));
            seen += 1;
            Ok(true)
        },
    )?;
    assert!(execution.is_some());
    assert_eq!(seen, 2);
    Ok(())
}
