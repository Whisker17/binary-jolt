use super::*;
use crate::{
    plane::BinaryJoltWitness,
    test_programs::{program_words_fixture_with_facts, Program},
};
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::descriptor::rows::{scoped_eth_block, RV64IM_ALL_XBIGINT};
use binary_jolt_verifier::{
    admission::{
        descriptor::ContinuationScope, Admission, CataloguePolicy, ContinuationPolicy,
        DescriptorPolicy,
    },
    program::ProgramMode,
    whir::WhirBits,
};
use std::{error::Error, sync::Arc};

fn loop_facts() -> (
    Statement,
    ProverPreprocessing<WhirBits>,
    BinaryJoltWitness,
    Vec<CycleFacts>,
) {
    let program = Program::CountingLoop;
    program_words_fixture_with_facts(
        program,
        6,
        program.words(),
        3,
        ProgramMode::Committed,
        Configuration::RV64I.with(Addon::M),
    )
}

fn full_prefix<'a>(
    mut cutter: AdmissionCutter<'a, WhirBits>,
    facts: &[CycleFacts],
) -> Result<AdmissionCutter<'a, WhirBits>, ChunkingError> {
    for &fact in &facts[..32] {
        assert!(cutter.push(fact)?.is_none());
    }
    Ok(cutter)
}

// keep: (e) caller capacities cannot authorize a non-certified continuation on a Single row
#[test]
fn certified_policy_admits_single_but_refuses_first() -> Result<(), Box<dyn Error>> {
    let (statement, source, witness, facts) = loop_facts();
    let row = source.admission().selected_row();
    assert_eq!(
        row.fields().continuation_scope,
        ContinuationScope::SingleOnly
    );
    assert!(row.permits_chunk_roles());
    let admission = Admission::admit(
        DescriptorPolicy {
            catalogue: CataloguePolicy::TestUnlisted,
            continuation: ContinuationPolicy::RequireCertified,
        },
        &row.encode(),
    )?;
    let prep = ProverPreprocessing::<WhirBits>::admitted(
        Arc::clone(source.shared_bytecode().bytecode()),
        source.image(),
        source.config(),
        (),
        &admission,
        source.program().metadata().entry_pc,
    )?;
    let parameters = Default::default();
    let pin = u8::try_from(witness.layout().log_K_ram())?;
    let profile = RunProfile::resolve(row, 5, Some(CapacityProfile::default()))?;
    let builder = || {
        ChunkBuilder::new(
            &prep,
            &statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )?
        .with_ram_exponent(pin)?
        .with_run_profile(profile.clone(), DeclarationRule::Trial)
    };
    let single = builder()?;
    assert!(matches!(
        single
            .assembly
            .edge_context()
            .check_boundary(0, row, pin, Some(5), true),
        Err(ChunkingError::Prover(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::ContinuationUncertified
        )))
    ));
    assert!(full_prefix(single.into_admission()?, &facts)?
        .finish_next()?
        .is_terminal());
    let mut long = full_prefix(builder()?.into_admission()?, &facts)?;
    assert!(matches!(
        long.push(facts[32]),
        Err(ChunkingError::NoLegalCut { chunk: 0, .. })
    ));
    Ok(())
}

// keep: (b) changing the host limit must not leave the old role masks or lose the First refusal
#[test]
fn pinned_memory_refusal_is_independent_of_setter_order() -> Result<(), Box<dyn Error>> {
    let (statement, prep, witness, facts) = loop_facts();
    let layout = witness.layout();
    let single = fit::build_bytes(layout, 32, 0, false).ok_or(ChunkingError::Dimension)?;
    let first = fit::build_bytes(layout, 32, 32, true).ok_or(ChunkingError::Dimension)?;
    let limit = single.midpoint(first);
    assert!(single < limit && limit < first);
    let row = prep.admission().selected_row();
    let profile = RunProfile::resolve(row, 5, Some(CapacityProfile::default()))?;
    let parameters = Default::default();
    let pin = u8::try_from(layout.log_K_ram())?;
    let builder = || {
        ChunkBuilder::new(
            &prep,
            &statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )?
        .with_memory_limit(u64::MAX)
        .with_ram_exponent(pin)
    };
    for before in [true, false] {
        let base = builder()?;
        let limited = if before {
            base.with_memory_limit(limit)
                .with_run_profile(profile.clone(), DeclarationRule::Trial)?
        } else {
            base.with_run_profile(profile.clone(), DeclarationRule::Trial)?
                .with_memory_limit(limit)
        };
        let mut cutter = full_prefix(limited.into_admission()?, &facts)?;
        let Err(ChunkingError::NoLegalCut {
            chunk: 0,
            cause: CutRefusal::Check(EdgeRefusal::Local(error)),
            ..
        }) = cutter.push(facts[32])
        else {
            return Err("expected First's host memory refusal at the first cut".into());
        };
        assert!(matches!(
            *error,
            ChunkingError::Capacity(CapacityError::Memory { chunk: 0, bytes, limit: budget })
                if (bytes, budget) == (first, limit)
        ));
    }
    let mut started = builder()?.with_run_profile(profile, DeclarationRule::Trial)?;
    assert!(started.push(facts[0])?.is_none());
    let mut changed = started.with_memory_limit(limit);
    assert!(matches!(
        changed.push(facts[1]),
        Err(ChunkingError::Dimension)
    ));
    Ok(())
}

// keep: (b) an exhausted horizon outranks width only at an interior boundary
#[test]
fn width_after_first_uses_the_effective_horizon() -> Result<(), Box<dyn Error>> {
    let row = scoped_eth_block(RV64IM_ALL_XBIGINT)?;
    let mut g = Greedy {
        profile: RunProfile::resolve(&row, 25, Some(CapacityProfile::default()))?,
        rule: DeclarationRule::Trial,
        sets: RoleExponents::default(),
        trial_rule: CapacityRule::default(),
        advice: None,
        parameter_set: 0,
        failures: RoleFailures::default(),
        snapshots: 0,
        snapshot_cap: 31,
        horizon: 2,
        start: 65536,
        open: Open {
            seen: 1,
            shortest: Some(Requirements {
                floor: 28,
                overflow: None,
            }),
            ..Default::default()
        },
        counters: CutterCounters::default(),
        stats: CutterStats::default(),
        width: [1 << 28; 4],
        permitted: (1 << 27) | (1 << 28),
    };
    assert!(matches!(
        g.refusal(1, false, None),
        ChunkingError::NoLegalCut {
            cause: CutRefusal::Horizon { horizon: 2 },
            ..
        }
    ));
    assert!(matches!(
        g.refusal(1, true, None),
        ChunkingError::NoLegalCut {
            cause: CutRefusal::Width,
            ..
        }
    ));
    g.horizon = 3;
    assert!(matches!(
        g.refusal(1, false, None),
        ChunkingError::NoLegalCut {
            cause: CutRefusal::Width,
            ..
        }
    ));
    // The first boundary fit the census. A later overflow must not hide its pinned refusal.
    g.open.shortest = Some(Requirements {
        floor: 12,
        overflow: None,
    });
    g.open.overflow = Some(1);
    g.permitted = (1 << 12) | (1 << 13);
    (_, g.failures) = RoleExponents::precompute(g.permitted, None, 3, |role, x| {
        if role == Role::Middle && x == 13 {
            return Err(EdgeRefusal::Local(Box::new(ChunkingError::HostMemory)));
        }
        Ok(())
    })?;
    assert!(matches!(g.refusal(1, false, Some(13)),
        ChunkingError::NoLegalCut {cause: CutRefusal::Check(EdgeRefusal::Local(error)), ..}
        if matches!(*error, ChunkingError::HostMemory)
    ));
    Ok(())
}
