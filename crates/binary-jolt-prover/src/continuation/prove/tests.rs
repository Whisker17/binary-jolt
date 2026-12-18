use super::{BinaryJoltBackend, ChunkBuilder, ChunkingError, Continuation, CycleFacts, Statement};
use crate::{
    continuation::{DeclarationRule, RunProfile},
    prover::ProverPreprocessing,
};
use binary_jolt_arith::TraceExponent;
use binary_jolt_verifier::{
    join::{compose, ExecutionStatement, FlatDecoded, NoObserver},
    whir::WhirBits,
};
use std::error::Error;

pub(in crate::continuation) fn check_eof_proofs(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    facts: &[CycleFacts],
    run: &RunProfile,
    rule: DeclarationRule,
) -> Result<(), Box<dyn Error>> {
    let parameters = Default::default();
    let builder = || {
        ChunkBuilder::new(
            preprocessing,
            statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )?
        .with_run_profile(run.clone(), rule)
    };
    let kernels = BinaryJoltBackend::optimized();
    let mut prover = builder()?.into_prover(&kernels);
    let mut chunks = Vec::new();
    let mut certificates = Vec::new();
    for &fact in facts {
        if let Some(proved) = prover.push(fact)? {
            assert!(proved.certificate.is_none());
            chunks.push(proved.chunk);
        }
    }
    assert_eq!(chunks.len(), 1);
    let end = facts.last().ok_or(ChunkingError::Dimension)?.next_pc;
    let stall = CycleFacts::stall(preprocessing.bytecode(), end).ok_or(ChunkingError::Stall)?;
    for terminal in [false, true] {
        let proved = prover.finish_next_with_stall(stall)?;
        assert_eq!(proved.is_terminal(), terminal);
        chunks.push(proved.chunk);
        certificates.extend(proved.certificate);
    }
    assert!(prover.finish_next().is_err());
    for (chunk, rows) in chunks.iter().zip([Some(5), Some(2), None]) {
        assert_eq!(
            chunk
                .statement
                .continuation
                .as_ref()
                .and_then(Continuation::t_c),
            rows
        );
    }
    let execution = ExecutionStatement {
        statement: statement.clone(),
        n_max: 3,
    };
    compose(
        FlatDecoded::new(preprocessing.verifier(), &execution, &chunks, &certificates),
        NoObserver,
    )?;

    let collected = builder()?.collect_chunks(facts)?;
    assert_eq!((collected.chunks.len(), collected.snapshots.len()), (3, 2));
    let mut witness = builder()?;
    for &fact in facts {
        if let Some(chunk) = witness.push(fact)? {
            assert!(!chunk.is_terminal());
        }
    }
    let bad_stall = CycleFacts {
        next_pc: end ^ 1,
        ..stall
    };
    assert!(!witness.finish_next_with_stall(bad_stall)?.is_terminal());
    assert!(matches!(
        witness.finish_next_with_stall(bad_stall),
        Err(ChunkingError::Stall)
    ));
    Ok(())
}
