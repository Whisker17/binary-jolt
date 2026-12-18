//! Verification and integer planning for isolated chunk measurements.

use super::BenchResult;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    error::BinaryJoltProverError,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_verifier::{
    bitz::{
        front::plan_records,
        plan::{BitzPlan, PlanError},
    },
    proof::{inspect, Header},
    statement::{CheckedInputs, Statement},
    verifier::{verify, Chunk, VerifyRequest},
    whir::WhirBits,
};
use serde_json::{json, Value};
use std::{error::Error, time::Instant};

pub(super) struct IntegerFailure {
    pub(super) error: Box<dyn Error + Send + Sync>,
    plan: Option<Result<Option<BitzPlan>, PlanError>>,
}

impl IntegerFailure {
    fn new(error: BinaryJoltProverError, witness: &BinaryJoltWitness) -> Self {
        let plan = witness.integer_records().map(|records| {
            plan_records(
                &records.counts().map(|count| count as u64),
                witness.cycle_count().ilog2() as u8,
            )
        });
        Self {
            error: error.into(),
            plan,
        }
    }

    pub(super) fn diagnostic(&self) -> Value {
        match &self.plan {
            None => json!({"unavailable":"integer records are absent"}),
            Some(Ok(plan)) => plan_summary(plan.as_ref()),
            Some(Err(error)) => json!({"error":format!("{error:?}")}),
        }
    }
}

pub(super) fn plan_summary(plan: Option<&BitzPlan>) -> Value {
    plan.map_or(Value::Null, |plan| {
        json!({
            "log_N":plan.layout.log_N, "log_records":plan.log_records,
            "committed_bits":plan.committed_bits.to_string(),
            "work":plan.schedule.work,
            "aux_capacity_log":plan.schedule.aux.map(|aux| aux.log_capacity),
            "aux_symbol_bytes":plan.schedule.aux.map(|aux| aux.symbol_bytes),
        })
    })
}

pub(super) fn prove_integer(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Result<(Vec<u8>, f64), Box<IntegerFailure>> {
    let start = Instant::now();
    let proof = prove(
        preprocessing,
        statement,
        witness,
        &BinaryJoltBackend::optimized(),
    )
    .map_err(|error| Box::new(IntegerFailure::new(error, witness)))?;
    Ok((proof, start.elapsed().as_secs_f64()))
}

pub(super) struct VerifiedSample<'a> {
    pub(super) header: Header<'a>,
    pub(super) integer_plan: Option<BitzPlan>,
    pub(super) header_s: f64,
    pub(super) verify_s: f64,
}

pub(super) fn verify_sample<'a>(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &'a [u8],
) -> BenchResult<VerifiedSample<'a>> {
    let verifier = preprocessing.verifier();
    let start = Instant::now();
    let header = inspect(proof, verifier, statement)?;
    let header_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let _receipt = verify(VerifyRequest::chunk_bytes(
        verifier,
        statement,
        proof,
        Chunk::default(),
    ))?;
    let verify_s = start.elapsed().as_secs_f64();
    let integer_plan = if let Some(counts) = header.counts() {
        let checked = CheckedInputs::of_header(
            verifier,
            statement,
            header.log_T(),
            header.log_K_ram(),
            header.exponents(),
            header.final_pc(),
        )?
        .with_integer_counts(&counts.integer_counts)?;
        checked.prepared_integer()?.plan().cloned()
    } else {
        None
    };
    Ok(VerifiedSample {
        header,
        integer_plan,
        header_s,
        verify_s,
    })
}
