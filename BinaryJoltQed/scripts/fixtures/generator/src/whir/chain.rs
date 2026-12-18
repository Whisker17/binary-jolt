use super::{case, hex, ok, splice, stream, TRACE_SET};
use crate::{
    runs::{request, verified_reads},
    state,
};
use binary_jolt_arith::Configuration;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    prover::{prove, ProverPreprocessing},
    test_programs::{program_fixture_in, Program},
};
use binary_jolt_transcript::inspect_prover_lane;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    error::BinaryJoltVerifierError,
    format::{FORMAT_EPOCH, PREFIX_BYTES},
    hash_suite::HashSuite,
    program::ProgramMode,
    proof::stream::ReadSection,
    statement::CheckedInputs,
    transcript::{preamble, Identity, RecordedTranscript},
    verifier::verify,
    whir::WhirBits,
};
use serde_json::{json, Value};
use std::sync::Arc;

const CONFIG: Configuration = Configuration::RV64I;

pub(super) fn vectors() -> (Vec<Value>, Vec<Value>, Vec<Value>) {
    let program = Program::CountingLoop;
    let mut preambles = vec![];
    let mut frames = vec![];
    let mut streams = vec![];
    for (id, suite, set, log_rows) in [
        ("reference_sha3", HashSuite::Sha3_256, TRACE_SET, 6),
        ("reference_keccak", HashSuite::Keccak256, TRACE_SET, 6),
        ("exact", HashSuite::Keccak256, 5, 6),
        ("sampled", HashSuite::Sha3_256, 5, 15),
    ] {
        let (statement, source, witness) =
            program_fixture_in(program, log_rows, ProgramMode::Public);
        assert_eq!(witness.layout().log_sheets(), 0);
        let default_row = rows::fixture_for(CONFIG, 1, suite).unwrap();
        let f = default_row.fields();
        assert_eq!(
            (
                f.format_epoch,
                f.hash_suite,
                f.commitment_backend,
                f.parameter_set,
                f.configuration,
                f.program_modes
            ),
            (FORMAT_EPOCH, suite.id(), 1, 5, CONFIG, 1)
        );
        // The public reference vectors use set 1 under the experimental policy.
        let mut fields = f.clone();
        fields.parameter_set = set.into();
        let row = RegistrationDescriptor::new(fields).unwrap();
        let policy = if set == TRACE_SET {
            DescriptorPolicy::experimental()
        } else {
            DescriptorPolicy::release()
        };
        let admission = Admission::admit(policy, &row.encode()).unwrap();
        let pp = ProverPreprocessing::<WhirBits>::admitted(
            Arc::clone(source.shared_bytecode().bytecode()),
            source.image(),
            source.config(),
            (),
            &admission,
            source.program().metadata().entry_pc,
        )
        .unwrap();
        let checked = CheckedInputs::of_statement(
            &pp,
            &statement,
            witness.trace_exponent().unwrap(),
            witness.layout().log_K_ram() as u8,
            witness.final_pc(),
        )
        .unwrap();
        let tr = preamble::<WhirBits, RecordedTranscript>(&checked, set).unwrap();
        let session = Identity::from_preprocessing(pp.verifier(), set).session_id(false);
        let input = json!({
            "program": program.name(), "log_rows": log_rows, "suite": suite.id(),
            "set": set, "registration": hex(&row.digest().0),
        });
        let result = json!({
            "session_id": hex(&session),
            "initialization_bytes": tr.initialization_bytes().unwrap(),
            "state": state(&inspect_prover_lane(tr.inner())),
        });
        let bytes = prove(&pp, &statement, &witness, &BinaryJoltBackend::optimized()).unwrap();
        let reads = verified_reads(pp.verifier(), &statement, &bytes);
        streams.extend(stream::vectors(
            id,
            &checked,
            &bytes,
            &reads,
            input.clone(),
            &result,
        ));
        if set != TRACE_SET {
            continue;
        }
        preambles.push(case(
            "preamble",
            suite.id().to_string(),
            input.clone(),
            ok(result),
        ));
        if suite == HashSuite::Keccak256 {
            continue;
        }
        let commitment = reads.section_start(ReadSection::Body).unwrap();
        let opening = reads.section_start(ReadSection::MainOpening).unwrap();
        let mut base = input;
        base["bytes"] = json!(hex(&bytes));
        frames.push(case("frame", "registered", base, ok(())));
        let mut change = |id: &str, at: usize, remove: usize, insert: &[u8]| {
            let (input, changed) = splice("registered", &bytes, at, remove, insert, 0);
            let err = verify(request(pp.verifier(), &statement, &changed)).expect_err(id);
            let reason = match err {
                BinaryJoltVerifierError::ProofDecode(e) => format!("{e:?}"),
                e => format!("{e:?}"),
            };
            frames.push(case("frame", id, input, json!({"error":reason})));
        };
        // Execution commitments and openings have no length prefix in Epoch 5.
        for (name, at) in [("commitment", commitment), ("opening", opening)] {
            change(&format!("{name}_short"), at, 1, &[]);
            change(&format!("{name}_long"), at, 0, &[0]);
            change(&format!("{name}_corrupt_word"), at, 8, &[0xff; 8]);
            change(
                &format!("{name}_truncated_word"),
                at + 7,
                bytes.len() - at - 7,
                &[],
            );
        }
        change("trailing", bytes.len(), 0, &[0]);
        change("magic", 0, 1, &[0]);
        change("epoch", 4, 4, &3u32.to_le_bytes());
        change("retired_kind", 8, 1, &[1]);
        change("truncated_prefix", 8, bytes.len() - 8, &[]);
        change("wrong_digest", PREFIX_BYTES, 1, &[bytes[PREFIX_BYTES] ^ 1]);
        // The registration digest selects the parameter set for the entire stream.
        let other = default_row.digest().0;
        change("wrong_set", PREFIX_BYTES, other.len(), &other);
    }
    (preambles, frames, streams)
}
