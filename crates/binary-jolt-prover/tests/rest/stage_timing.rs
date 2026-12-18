#![cfg(feature = "test-utils")]
#![expect(clippy::unwrap_used, reason = "recording failures fail the regression")]

#[expect(
    dead_code,
    reason = "the shared recorder also supports device timelines and process CPU accounting"
)]
#[expect(
    clippy::module_inception,
    reason = "the suite was a crate of its own, and its shared support module has the suite's name"
)]
#[path = "../../benches/support/stage_timing.rs"]
mod stage_timing;

#[expect(
    dead_code,
    reason = "the shared assembler includes unrelated instructions"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[expect(dead_code, reason = "the shared fixture also prepares other families")]
#[path = "../support/binary_multiply.rs"]
mod fixture;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::prover::family_commitment;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission},
    program::ProgramMode,
    whir::WhirBits,
};
use serde_json::Value;
use stage_timing::StageTiming;

fn record() {
    let _root = tracing::info_span!("rv64i.registration").entered();
    let _search = tracing::info_span!("pow.search", bits = 1_u64, nonce = 7_u64).entered();
}

#[test]
fn untraced_first_registration_preserves_scoped_grinding() {
    let timing = StageTiming::scoped(|| {
        std::thread::spawn(record).join().unwrap();
        record();
    });
    let totals = timing.take();
    for name in ["rv64i.registration", "rv64i.registration/pow.search"] {
        let total = totals
            .iter()
            .find(|(path, _)| path.as_ref() == name)
            .unwrap();
        assert_eq!(total.1.count, 1);
    }
    let sites: Value = serde_json::from_str(&timing.take_grinding_json()).unwrap();
    let sites = sites.as_array().unwrap();
    assert_eq!(sites.len(), 1);
    assert_eq!(sites.first().unwrap()["nonce"], 7);
}

#[test]
fn m_setup_and_finish_are_reported_without_a_device_timeline() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        configuration,
        ProgramMode::Public,
        (),
        &admission,
    );
    let timing = StageTiming::scoped(|| {
        let arithmetic = tracing::info_span!("bitz.arithmetic").entered();
        tracing::info_span!("bitz.fq_piop").in_scope(|| {});
        drop(arithmetic);
        tracing::info_span!("bitz.bridge.finish").in_scope(|| {});
        let (_, family) = family_commitment(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
        )
        .unwrap();
        assert!(family.is_some());
    });
    let totals = timing.take();
    for name in [
        "bitz.arithmetic",
        "bitz.arithmetic/bitz.fq_piop",
        "bitz.bridge.finish",
        "mext.witness.committed_rows",
        "mext.witness.committed_rows/mext.witness.committed_rows.allocate",
    ] {
        assert_eq!(
            totals
                .iter()
                .find(|(path, _)| path.as_ref() == name)
                .map(|(_, total)| total.count),
            Some(1),
            "stage timing span {name}"
        );
    }
}
