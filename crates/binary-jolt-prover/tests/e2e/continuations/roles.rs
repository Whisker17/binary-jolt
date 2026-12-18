//! Replays of one arithmetic chunk's proof under another role, index, root or class count.
use binary_jolt_arith::{family::capacity::RecordType, integer::MOpcode};
use binary_jolt_transcript::inspect_prover_lane;
use binary_jolt_verifier::{
    admission::descriptor::DomainError,
    bitz::{
        bridge::certificate::PointerCertificate, front::FrontError, placement::commit_preamble,
        prime::PrimeError,
    },
    error::ProofDecodeError,
};
use jolt_verifier::VerifierError;

use super::*;

const RV64IM: Configuration = Configuration::RV64I.with(Addon::M);

fn assert_grind_failed(error: &BinaryJoltVerifierError, case: &str) {
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::Integer(FrontError::Prime(PrimeError::GrindFailed))
        ),
        "{case}: {error:?}"
    );
}

// keep: (e) a chunk's role and index enter its transcript before the integer prime
#[test]
fn staged_single_chunk_role_and_index_replays_have_typed_failures() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let fixture = Fixture::new(RV64IM, mode, 10, 1);
        let p = &fixture.preprocessing;
        let single = fixture.run(1);
        let header = single.header(0);
        let mut offered = fixture.statement.clone();
        offered.continuation = Some(Continuation::First {
            pc_in: p.program().metadata().entry_pc,
            t_c: 1 << header.log_T().get(),
            pc_out: header.final_pc(),
            r_out: vec![0; RV64IM.register_count()],
            snapshot_out: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
        });
        let error = verify_chunk(p, &offered, &single.chunks[0].proof);
        assert_grind_failed(&error.err().unwrap(), "Single offered as First");

        let fixture = Fixture::new(RV64IM, mode, 10, 3);
        let p = &fixture.preprocessing;
        let run = fixture.run(3);
        let error = verify_single(p, &fixture.statement, &run.chunks[0].proof).unwrap_err();
        assert!(
            matches!(
                error,
                BinaryJoltVerifierError::Wire {
                    at: 0,
                    error: ProofDecodeError::Length
                }
            ),
            "First offered as Single in {mode:?}: {error:?}"
        );
        let header = run.header(1);
        let state = |statement: &Statement| {
            let checked = CheckedInputs::of_record_header(
                p.verifier(),
                statement,
                header.log_T(),
                header.log_K_ram(),
                header.records().clone(),
                header.final_pc(),
                false,
            )
            .unwrap();
            let transcript =
                commit_preamble::<WhirBits, BinaryJoltTranscript>(&checked, header.parameter_set())
                    .unwrap();
            inspect_prover_lane(&transcript)
        };
        let original = &run.chunks[1].statement;
        let mut reindexed = original.clone();
        *c(&mut reindexed) = 2;
        let mut last = original.clone();
        last.continuation = join::retype(&run.chunks[1], Role::Last, 1);
        for changed in [&reindexed, &last] {
            assert_ne!(state(original), state(changed));
        }
    }
}

// keep: (e) the trace root, class counts, pointers and PIOP claims of one arithmetic chunk are bound
#[test]
fn staged_original_root_and_class_declaration_replays_reject_before_receipts() {
    let fixture = Fixture::new(RV64IM, ProgramMode::Public, 10, 3);
    let p = &fixture.preprocessing;
    let run = fixture.run(3);
    let (chunk, log) = (&run.chunks[1], &run.logs[1]);
    let reject = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut proof = chunk.proof.clone();
        edit(&mut proof);
        verify_chunk(p, &chunk.statement, &proof).err().unwrap()
    };
    let root = |index: usize| site(&run.logs[index], "trace.commitment");
    let error = reject(&|proof| {
        proof[root(1)..][..32].copy_from_slice(&run.chunks[0].proof[root(0)..][..32]);
    });
    assert_grind_failed(&error, "cross-chunk original root");

    let checked = inspect_checked(&chunk.proof, p.verifier(), &chunk.statement).unwrap();
    let block = RecordBlock::read(
        &chunk.proof,
        REGISTERED_PREFIX_BYTES + 2,
        checked.records().unwrap(),
    );
    let id = RecordType::M(MOpcode::MUL).id();
    let error = reject(&|proof| {
        for range in [block.capacity(id), block.count(id)] {
            proof[range.unwrap()].copy_from_slice(&(1_u32 << 11).to_le_bytes());
        }
    });
    assert!(matches!(
        error,
        BinaryJoltVerifierError::InvalidHeader(DomainError::Resource("live cycles"))
    ));

    let placement = checked.families().integer_placement().unwrap();
    let pointers = PointerCertificate::planned_read_count(placement);
    let widths = placement.pointer().unwrap().widths().len();
    let claims = checked.prepared_integer().unwrap().read_plan().len();
    for (batch, from_end) in [
        ("memory.bytecode", pointers - 1),
        ("memory.bytecode", pointers - widths - 1),
        ("router.cycles", claims - 1),
    ] {
        let at = outputs(log, batch).rev().nth(from_end).unwrap();
        let error = reject(&|proof| proof[at] ^= 1);
        assert!(
            matches!(
                &error,
                BinaryJoltVerifierError::Batch { batch: actual, source } if *actual == batch
                    && matches!(source.as_ref(), BinaryJoltVerifierError::Verifier(
                        VerifierError::StageClaimSumcheckFailed { .. }
                    ) | BinaryJoltVerifierError::TerminalMismatch { .. })
            ),
            "{batch}: {error:?}"
        );
    }

    let claims = |item: &&Item| item.label == "integer.piop.claims";
    let start = log.iter().find(claims).unwrap().range.start;
    let end = log.iter().rfind(claims).unwrap().range.end;
    let error = reject(&|proof| proof.truncate(end - 16));
    assert!(matches!(
        error,
        BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::Truncated } if at == start
    ));
}
