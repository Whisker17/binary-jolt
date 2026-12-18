use super::chunks::{check_pinned_groups, prove_run, Run, Wires};
use super::{genesis::delayed_read, Traced, ADVICE_IDENTITY_START};
use super::{wire::advised_native_start, RecordBlock};
use crate::advice::Fixture;
use binary_jolt_arith::{family::capacity::RecordType, integer::MOpcode, Configuration};
use binary_jolt_prover::prover::wire_log;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::join::group::AdmittedChunk;
use binary_jolt_verifier::join::{
    compose, group::GroupRequest, FlatBytes, FlatDecoded, NoObserver,
};
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::verifier::replay_chunk_bytes;
use binary_jolt_verifier::verifier::{Chunk, VerifyRequest};
use binary_jolt_verifier::{
    admission::{
        descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows, DomainError},
        Admission, ContinuationPolicy, DescriptorPolicy,
    },
    advice::AdvicePolicy,
    commitment::BitsCommitmentScheme,
    continuation::Continuation,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, PREFIX_BYTES},
    hash_suite::HashSuite,
    join::{
        group::{check_root, ContextKeys, Group, GroupContext},
        ChunkBytes, ChunkProof, ExecutionStatement, JoinError,
    },
    preprocessing::VerifierPreprocessing,
    proof::{
        header_probe, inspect,
        stream::{ProofReads, ReadSection},
    },
    statement::{PinnedIntegerRecipe, PinnedIntegerShape, Statement},
    test_utils::transcript_inventory::MixedPhaseInventory,
    transcript::RecordedTranscript,
    whir::WhirBits,
};
use jolt_transcript::TranscriptEvent;

impl Wires {
    pub(super) fn verify(
        &self,
        preprocessing: &VerifierPreprocessing<WhirBits>,
        execution: &ExecutionStatement,
        policy: AdvicePolicy,
    ) -> Result<(), JoinError> {
        assert_eq!(self.statements.len(), self.proofs.len());
        let chunks = self
            .statements
            .iter()
            .zip(&self.proofs)
            .map(|(statement, wire)| ChunkBytes {
                statement,
                proof: wire,
            })
            .collect::<Vec<_>>();
        let certs = self
            .certificates
            .iter()
            .map(Vec::as_slice)
            .collect::<Vec<_>>();
        compose(
            FlatBytes {
                preprocessing,
                execution,
                chunks: &chunks,
                certificates: &certs,
                policy,
                expected_advice: None,
                expected_halt_pc: None,
            },
            NoObserver,
        )
    }
}

pub(super) fn check_complete_run(traced: &Traced, run: &Run) {
    let execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: run.common.n_max(),
    };
    compose(
        FlatDecoded {
            preprocessing: traced.preprocessing.verifier(),
            execution: &execution,
            chunks: &run.chunks,
            certificates: &run.certificates,
            policy: AdvicePolicy::Require,
            expected_halt_pc: None,
        },
        NoObserver,
    )
    .unwrap();
    Wires::new(run)
        .verify(&traced.preprocessing, &execution, AdvicePolicy::Require)
        .unwrap();
}

// keep: (e) all chunks must use one advice identity and cap
#[test]
fn complete_package_checks_one_identity_cap_and_presence_before_decoding_bodies() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = [0x49; 4097];
    let traced = delayed_read(&row, &bytes, 6, 2);
    let mut run = prove_run(&traced, &bytes, 3).unwrap();
    assert_eq!(run.chunks.len(), 3);
    let pp = &traced.preprocessing;
    let execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: 3,
    };
    let wires = Wires::new(&run);
    let typed = |run: &Run, policy| {
        compose(
            FlatDecoded {
                preprocessing: pp.verifier(),
                execution: &execution,
                chunks: &run.chunks,
                certificates: &run.certificates,
                policy,
                expected_halt_pc: None,
            },
            NoObserver,
        )
    };
    for policy in [AdvicePolicy::Require, AdvicePolicy::Permit] {
        typed(&run, policy).unwrap();
        wires.verify(pp, &execution, policy).unwrap();
    }
    check_pinned_groups(&traced, &run, &wires, &execution);
    check_root_parity(&traced, &run, &execution);
    assert!(typed(&run, AdvicePolicy::Forbid).is_err());
    assert!(wires.verify(pp, &execution, AdvicePolicy::Forbid).is_err());

    let other = delayed_read(&row, &bytes, 6, 1);
    let other_pp = &other.preprocessing;
    assert_ne!(
        other_pp.verifier().snapshot_key_digest(),
        pp.verifier().snapshot_key_digest()
    );
    assert!(compose(
        FlatDecoded {
            preprocessing: other_pp.verifier(),
            execution: &execution,
            chunks: &run.chunks,
            certificates: &run.certificates,
            policy: AdvicePolicy::Require,
            expected_halt_pc: None
        },
        NoObserver
    )
    .is_err());
    assert!(wires
        .verify(other_pp, &execution, AdvicePolicy::Require)
        .is_err());

    let mut prefix = wires.clone();
    prefix.statements.truncate(2);
    prefix.proofs.truncate(2);
    prefix.certificates.truncate(1);
    assert!(matches!(
        prefix.verify(pp, &execution, AdvicePolicy::Require),
        Err(JoinError::Index { chunk: 1 })
    ));
    assert!(matches!(
        compose(
            FlatDecoded {
                preprocessing: pp.verifier(),
                execution: &execution,
                chunks: &run.chunks[..2],
                certificates: &run.certificates[..1],
                policy: AdvicePolicy::Require,
                expected_halt_pc: None
            },
            NoObserver
        ),
        Err(JoinError::Index { chunk: 1 })
    ));

    let identity = run.common.identity();
    let start = advised_native_start(&wires.proofs[1], identity.commitment().samples.len());
    run.chunks[1].proof = wires.proofs[1][start..].to_vec();
    assert!(typed(&run, AdvicePolicy::Permit).is_err());
    run.chunks[1].proof.clone_from(&wires.proofs[1]);
    for (index, byte) in [
        (0, 0),
        (1, PREFIX_BYTES),
        (1, PREFIX_BYTES + 1),
        (2, PREFIX_BYTES + 3),
        (0, PREFIX_BYTES + 4),
        (2, ADVICE_IDENTITY_START),
        (1, ADVICE_IDENTITY_START + 8),
    ] {
        let mut changed = wires.clone();
        changed.proofs[index][byte] ^= 1;
        assert!(
            changed
                .verify(pp, &execution, AdvicePolicy::Permit)
                .is_err(),
            "chunk {index}, byte {byte}"
        );
    }
    assert_eq!(identity.commitment().samples.len(), 2);
    for (at, policy) in [
        (ADVICE_IDENTITY_START + 8 + 2, AdvicePolicy::Permit),
        (ADVICE_IDENTITY_START + 8 + 34 + 16, AdvicePolicy::Require),
        (PREFIX_BYTES + 4, AdvicePolicy::Permit),
    ] {
        run.chunks[1].proof[at] ^= 1;
        assert!(typed(&run, policy).is_err());
        run.chunks[1].proof[at] ^= 1;
    }
    run.chunks[1].proof[PREFIX_BYTES..PREFIX_BYTES + 4]
        .copy_from_slice(&(execution.n_max + 1).to_le_bytes());
    assert!(typed(&run, AdvicePolicy::Permit).is_err());
    run.chunks[1].proof.clone_from(&wires.proofs[1]);
    let mut changed_sample = wires.clone();
    changed_sample.proofs[1][ADVICE_IDENTITY_START + 8 + 34 + 16] ^= 1;
    assert!(changed_sample
        .verify(pp, &execution, AdvicePolicy::Require)
        .is_err());
    let mut wrong = wires.clone();
    let Continuation::Last { r_in, .. } = wrong.statements[2].continuation.as_mut().unwrap() else {
        unreachable!()
    };
    r_in[2] ^= 1;
    assert!(matches!(
        wrong.verify(pp, &execution, AdvicePolicy::Require),
        Err(JoinError::Seam { cut: 2 })
    ));
    let mut bad = wires.clone();
    bad.certificates.swap(0, 1);
    assert!(bad.verify(pp, &execution, AdvicePolicy::Require).is_err());
    run.certificates.swap(0, 1);
    assert!(typed(&run, AdvicePolicy::Require).is_err());
    run.certificates.swap(0, 1);
    let mut foreign = bytes;
    foreign[0] ^= 1;
    let different = prove_run(&traced, &foreign, 3).unwrap();
    let foreign_wires = Wires::new(&different);
    let mut bad = wires.clone();
    bad.certificates[0] = foreign_wires.certificates[0].clone();
    assert!(bad.verify(pp, &execution, AdvicePolicy::Require).is_err());
    bad = wires.clone();
    bad.proofs[0] = foreign_wires.proofs[0].clone();
    assert!(bad.verify(pp, &execution, AdvicePolicy::Require).is_err());
    assert!(typed(&different, AdvicePolicy::Require).is_ok());
}

// keep: (b) the M continuation decoder reuses the class projection from preflight
#[test]
fn owned_m_continuation_projects_classes_once() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = [13; 9];
    let traced = delayed_read(&row, &bytes, 6, 2);
    let run = prove_run(&traced, &bytes, 3).unwrap();
    let wires = Wires::new(&run);
    let (decoded, projections) = header_probe::observe_class_projections(|| {
        AdmittedChunk::pinned(
            &wires.proofs[1],
            traced.preprocessing.verifier(),
            &wires.statements[1],
            &run.common,
            None,
        )
    });
    let _decoded = decoded.unwrap();
    assert_eq!(projections, 1);
}

// keep: (e) an M chunk cannot use the recipe for an Xbigint envelope
#[test]
fn m_chunk_rejects_an_xbigint_recipe_without_reading_a_bigint_header() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = [13; 9];
    let traced = delayed_read(&row, &bytes, 6, 2);
    let run = prove_run(&traced, &bytes, 3).unwrap();
    let wires = Wires::new(&run);
    let verifier = traced.preprocessing.verifier();
    let (statement, wire) = (&wires.statements[1], &wires.proofs[1]);
    let recipe = AdmittedChunk::pinned(wire, verifier, statement, &run.common, None)
        .unwrap()
        .pinned_recipe()
        .unwrap();
    let shape = recipe.shape();
    assert_eq!(shape.bigint, None);
    assert!(shape.matches_envelope(verifier.admission(), wire, statement));
    let as_xbigint = PinnedIntegerShape {
        bigint: Some(&Default::default()),
        ..shape
    };
    assert!(!as_xbigint.matches_envelope(verifier.admission(), wire, statement));
    let continuation = statement.continuation.as_ref().unwrap();
    assert!(matches!(
        AdmittedChunk::pinned(
            wire,
            verifier,
            statement,
            &run.common,
            Some(
                PinnedIntegerRecipe::from_continuation_image(
                    as_xbigint,
                    continuation.role(),
                    continuation.index(),
                    None,
                    None,
                )
                .unwrap()
            )
        ),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));
}

// keep: (e) malformed chunk sections fail before certificate verification
#[test]
fn package_framing_rejects_role_specific_section_errors_before_opening_a_certificate() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = [13; 9];
    let traced = delayed_read(&row, &bytes, 6, 2);
    let (run, logs) = wire_log::capture(|| prove_run(&traced, &bytes, 3).unwrap());
    let execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: 3,
    };
    let wires = Wires::new(&run);
    let pp = &traced.preprocessing;
    let identity = run.common.identity();
    let native = advised_native_start(&wires.proofs[0], identity.commitment().samples.len());
    for (i, body) in wires.proofs.iter().enumerate() {
        for n in [
            0,
            1,
            PREFIX_BYTES,
            PREFIX_BYTES + 3,
            PREFIX_BYTES + 4,
            ADVICE_IDENTITY_START - 1,
            native - 1,
            native + 31,
            inspect(body, pp, &wires.statements[i])
                .unwrap()
                .body_offset()
                - 1,
            body.len() - 1,
        ] {
            let mut changed = wires.clone();
            changed.proofs[i].truncate(n);
            assert!(
                changed
                    .verify(pp, &execution, AdvicePolicy::Permit)
                    .is_err(),
                "chunk {i}, length {n}"
            );
        }
        let mut changed = wires.clone();
        changed.proofs[i].push(0);
        assert!(changed
            .verify(pp, &execution, AdvicePolicy::Permit)
            .is_err());
        let mut changed = wires.clone();
        changed.proofs[i][native] ^= 1;
        assert!(changed
            .verify(pp, &execution, AdvicePolicy::Require)
            .is_err());
    }
    let mut retired = wires.clone();
    retired.proofs[0][0] = 7;
    assert!(retired
        .verify(pp, &execution, AdvicePolicy::Permit)
        .is_err());
    let mut mixed = wires.clone();
    mixed.proofs[1] = wires.proofs[1][native..].to_vec();
    assert!(mixed.verify(pp, &execution, AdvicePolicy::Permit).is_err());
    // Genesis opens its advice after the trace. Imported chunks carry neither the reduction nor the opening.
    let reduction = logs[0]
        .iter()
        .filter(|item| item.label.starts_with("advice."))
        .flat_map(|item| wires.proofs[0][item.range.clone()].iter().copied())
        .collect::<Vec<_>>();
    assert_ne!(reduction.len(), 0);
    let reads = ProofReads::capture(|| {
        binary_jolt_verifier::verifier::verify(VerifyRequest::chunk_bytes(
            pp,
            &wires.statements[0],
            &wires.proofs[0],
            Chunk(Some(&run.common)),
        ))
        .map(drop)
    })
    .unwrap();
    let start = reads.section_start(ReadSection::AdviceOpening).unwrap();
    let mut missing = wires.clone();
    missing.proofs[0].truncate(start);
    assert!(missing
        .verify(pp, &execution, AdvicePolicy::Permit)
        .is_err());
    assert_eq!(logs.len(), 3);
    for (imported, items) in logs.iter().enumerate().skip(1) {
        let mut injected = wires.clone();
        let target = &mut injected.proofs[imported];
        let before_snapshot = items
            .iter()
            .find(|item| item.label == "snapshot.in")
            .unwrap()
            .range
            .start;
        drop(target.splice(before_snapshot..before_snapshot, reduction.iter().copied()));
        target.extend_from_slice(&wires.proofs[0][start..]);
        assert!(injected
            .verify(pp, &execution, AdvicePolicy::Permit)
            .is_err());
    }
    for i in 0..wires.certificates.len() {
        for extra in [false, true] {
            let mut bad = wires.clone();
            if extra {
                bad.certificates[i].push(0);
            } else {
                bad.certificates[i].truncate(1);
            }
            assert!(bad.verify(pp, &execution, AdvicePolicy::Require).is_err());
        }
    }
    let mut early = wires.clone();
    *early.proofs[0].last_mut().unwrap() ^= 0xff;
    early.certificates[0] = vec![0xff];
    early.proofs[2].truncate(ADVICE_IDENTITY_START - 1);
    assert!(matches!(
        early.verify(pp, &execution, AdvicePolicy::Permit),
        Err(JoinError::Chunk { chunk: 2, .. })
    ));
}

// keep: (a) the certified block shape admits a different guest and enforces both horizon bounds
#[test]
fn release_admits_delayed_read_in_both_suites() {
    let configuration = Configuration::from_mask(63).unwrap();
    let [sha3, keccak] = HashSuite::ALL.map(|suite| {
        let mut boundaries = Vec::new();
        let row = rows::scoped_eth_block_for(configuration, suite).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        assert_eq!(
            admission.policy().continuation,
            ContinuationPolicy::RequireCertified
        );
        let bytes = [13; 9];
        let traced = delayed_read(&row, &bytes, 6, 2);
        let cap = row.fields().statement_caps.chunk_count_max;
        let run = prove_run(&traced, &bytes, cap).unwrap();
        assert_eq!(run.chunks.len(), 3);
        let wires = Wires::new(&run);
        let verifier = VerifierPreprocessing::committed(
            traced.preprocessing.key().unwrap().clone(),
            (),
            &admission,
        );
        for (chunk, wire) in run.chunks.iter().zip(&wires.proofs) {
            let statement = &chunk.statement;
            let record = |proof: &[u8]| {
                let checked = inspect_checked(proof, &verifier, statement).unwrap();
                let tape: RecordedTranscript = replay_chunk_bytes(VerifyRequest::chunk_bytes(
                    &verifier,
                    statement,
                    proof,
                    Chunk(Some(&run.common)),
                ))
                .unwrap();
                let phases = MixedPhaseInventory::from_recorded(&tape, &checked, proof).unwrap();
                if matches!(statement.continuation, Some(Continuation::First { .. })) {
                    // The first chunk executes MUL. Even a scalar outer identity
                    // needs the lambda draw and every bit-query round.
                    let layout = checked
                        .bigint_layout()
                        .or_else(|| checked.prepared_integer().unwrap().layout())
                        .unwrap();
                    assert_eq!(phases.fq_inner.phases.len(), 1 + layout.log_bits());
                    assert_eq!(
                        phases.fq_outer.phases.len(),
                        usize::from(layout.outer_draw_loss() != 0) + layout.log_slots()
                    );
                }
                // The seal extends the final opening squeeze.
                let end = phases.recorded.phases.last().unwrap();
                let seal = tape.draws().last().unwrap();
                assert!(seal.caller.file().ends_with("/src/continuation.rs"));
                assert_eq!(seal.fields, 2);
                assert_eq!(seal.event + 1, tape.events().len());
                assert!(matches!(
                    &tape.events()[seal.event - 1],
                    TranscriptEvent::Challenges(_)
                ));
                let draws = tape
                    .events()
                    .iter()
                    .rev()
                    .map_while(|e| {
                        if let TranscriptEvent::Challenges(values) = e {
                            Some(values.len())
                        } else {
                            None
                        }
                    })
                    .sum::<usize>();
                assert_eq!(end.field_draws, draws);
                assert_eq!(end.squeeze_bytes, 16 * draws + end.raw_squeeze_bytes);
                (tape, phases)
            };
            // Check the chunk and packaged forms against the same phase inventory.
            let (expected, source) = record(&chunk.proof);
            let (parsed, wire) = record(wire);
            assert_eq!(expected.events(), parsed.events());
            assert_eq!(source.fq_outer, wire.fq_outer);
            assert_eq!(source.fq_inner, wire.fq_inner);
            // Independent roots and challenges must give the same positional
            // grammar. Only the prime search has a variable stop in this guest.
            boundaries.push((
                wire.before_prime.phases,
                wire.prime.phases.len(),
                wire.fq_outer.phases,
                wire.fq_inner.phases,
                wire.after_prime.phases,
            ));
        }
        let mut execution = ExecutionStatement {
            statement: traced.statement,
            n_max: cap,
        };
        wires
            .verify(&verifier, &execution, AdvicePolicy::Require)
            .unwrap();
        for n_max in [2, cap + 1] {
            execution.n_max = n_max;
            assert!(matches!(
                wires.verify(&verifier, &execution, AdvicePolicy::Require),
                Err(JoinError::Shape)
            ));
        }
        boundaries
    });
    assert_eq!(sha3, keccak);
}

// keep: (e) package policy and cap checks precede integer admission
#[test]
fn package_policy_and_installed_cap_precede_local_integer_admission() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = [13; 9];
    let traced = delayed_read(&row, &bytes, 6, 2);
    let execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: 1 << 20,
    };
    let run = prove_run(&traced, &bytes, execution.n_max).unwrap();
    let pp = &traced.preprocessing;
    let mut wires = Wires::new(&run);
    wires.verify(pp, &execution, AdvicePolicy::Require).unwrap();
    let native = advised_native_start(
        &wires.proofs[0],
        run.common.identity().commitment().samples.len(),
    );
    assert_eq!(&wires.proofs[0][native..native + 32], &row.digest().0);
    let header = inspect(&wires.proofs[0], pp, &wires.statements[0]).unwrap();
    let start = native + REGISTERED_PREFIX_BYTES - PREFIX_BYTES + 2;
    let block = RecordBlock::read(&wires.proofs[0], start, header.records());
    let mul = block.capacity(RecordType::M(MOpcode::MUL).id()).unwrap();
    let over = (1_u32 << header.log_T().get()) + 1;
    wires.proofs[0][mul].copy_from_slice(&over.to_le_bytes());
    assert!(matches!(
        wires.verify(pp, &execution, AdvicePolicy::Require),
        Err(JoinError::Chunk { chunk: 0, source })
            if matches!(source.as_ref(), BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
    ));
    assert!(matches!(
        wires.verify(pp, &execution, AdvicePolicy::Forbid),
        Err(JoinError::Chunk { chunk: 0, source })
            if matches!(source.as_ref(), BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                FormatError::DisallowedKind(7)
            )))
    ));
    let excessive = ExecutionStatement {
        statement: execution.statement.clone(),
        n_max: execution.n_max + 1,
    };
    assert!(matches!(
        wires.verify(pp, &excessive, AdvicePolicy::Require),
        Err(JoinError::Shape)
    ));
    wires.proofs[2][0] = 0xff;
    assert!(matches!(
        wires.verify(pp, &execution, AdvicePolicy::Forbid),
        Err(JoinError::Chunk { chunk: 0, source })
            if matches!(source.as_ref(), BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                FormatError::DisallowedKind(7)
            )))
    ));
}

/// Verifies one Single as a group under its own preprocessing, then roots the
/// interval under each of `roots`.
fn root_single<S: BitsCommitmentScheme>(
    own: &VerifierPreprocessing<S>,
    roots: &[&VerifierPreprocessing<S>],
    statement: &Statement,
    proof: Vec<u8>,
    policy: AdvicePolicy,
) -> Vec<Result<(), JoinError>> {
    let execution = ExecutionStatement {
        statement: statement.clone(),
        n_max: 1,
    };
    let header = inspect(&proof, own, statement).unwrap();
    let context = GroupContext {
        preprocessing: own,
        execution: &execution,
        chunk_count: 1,
        genesis_log_T: header.log_T(),
        genesis_log_ram: header.log_K_ram(),
        keys: ContextKeys::Legacy(&[]),
        policy,
        expected_halt_pc: None,
    };
    let chunks = [ChunkProof {
        statement: statement.clone(),
        proof,
    }];
    let interval = compose(
        GroupRequest {
            context: &context,
            group: Group {
                start: 0,
                chunks: &chunks,
                certificates: &[],
                incoming: None,
            },
        },
        NoObserver,
    )
    .unwrap();
    roots
        .iter()
        .map(|&preprocessing| {
            check_root(
                &GroupContext {
                    preprocessing,
                    ..context
                },
                &interval,
            )
        })
        .collect()
}

/// Each row's interval was accepted by a group under some caller's admission. A row
/// with a refusal predicate roots it under an application whose own inputs make the
/// group refuse it; a row without one must be accepted.
///
/// A `TransparentBits` interval rooted as `WhirBits` has no row: `check_root<S>`
/// takes `VerifiedInterval<NativeAdmission<S>>`, so the mismatch does not compile.
fn check_root_parity(traced: &Traced, run: &Run, execution: &ExecutionStatement) {
    let preprocessing = traced.preprocessing.verifier();
    let first = &run.chunks[0];
    let header = inspect(&first.proof, preprocessing, &first.statement).unwrap();
    let context = GroupContext {
        preprocessing,
        execution,
        chunk_count: run.chunks.len() as u32,
        genesis_log_T: header.log_T(),
        genesis_log_ram: header.log_K_ram(),
        keys: ContextKeys::Legacy(&[]),
        policy: AdvicePolicy::Require,
        expected_halt_pc: None,
    };
    let whole = compose(
        GroupRequest {
            context: &context,
            group: Group {
                start: 0,
                chunks: &run.chunks,
                certificates: &run.certificates,
                incoming: None,
            },
        },
        NoObserver,
    )
    .unwrap();
    // The same row under a two-chunk cap keeps the key but refuses the three-chunk horizon.
    let capped = DescriptorPolicy {
        continuation: ContinuationPolicy::Experimental { chunk_cap: 2 },
        ..*preprocessing.admission().policy()
    };
    let row = preprocessing.registration().unwrap().unwrap();
    let unprofiled = VerifierPreprocessing::committed(
        preprocessing.key().unwrap().clone(),
        (),
        &Admission::admit(capped, &row.encode()).unwrap(),
    );
    let mut chunked = execution.statement.clone();
    chunked
        .continuation
        .clone_from(&run.chunks[0].statement.continuation);
    let chunked = ExecutionStatement {
        statement: chunked,
        n_max: execution.n_max,
    };

    let bytes = [0x41; 8];
    let advised = Fixture::new(&bytes, 8, 7, None, true);
    let advised_own = advised.preprocessing.verifier();
    let release = Admission::admit(
        DescriptorPolicy::release(),
        &rows::fixture(Configuration::RV64I, 2).unwrap().encode(),
    )
    .unwrap();
    let production =
        VerifierPreprocessing::committed(advised_own.key().unwrap().clone(), (), &release);
    let [advised_single] = root_single(
        advised_own,
        &[&production],
        &advised.statement,
        advised.proof(&bytes),
        AdvicePolicy::Require,
    )
    .try_into()
    .unwrap();

    let root_under = |root: &GroupContext<'_, WhirBits>| check_root(root, &whole);
    type Refusal = Option<fn(&JoinError) -> bool>;
    let table: [(&str, Result<(), JoinError>, Refusal); 5] = [
        (
            "control: the group's own application",
            root_under(&context),
            None,
        ),
        (
            "(a) advised RV64I Single under production",
            advised_single,
            Some(|error| matches!(error, JoinError::Registration(DomainError::NotAdmitted))),
        ),
        (
            "(b) three-chunk advised package over a two-chunk cap",
            root_under(&GroupContext {
                preprocessing: &unprofiled,
                ..context
            }),
            Some(|error| matches!(error, JoinError::UncertifiedProfile)),
        ),
        (
            "(c) genesis statement carrying the first chunk's continuation",
            root_under(&GroupContext {
                execution: &chunked,
                ..context
            }),
            Some(|error| matches!(error, JoinError::Shape)),
        ),
        (
            "three-chunk package under production",
            root_under(&GroupContext {
                preprocessing: &VerifierPreprocessing::committed(
                    preprocessing.key().unwrap().clone(),
                    (),
                    &release,
                ),
                ..context
            }),
            Some(|error| matches!(error, JoinError::Registration(DomainError::NotAdmitted))),
        ),
    ];
    for (row, outcome, refusal) in table {
        match (refusal, outcome) {
            (None, Ok(())) => {}
            (Some(refused), Err(error)) => assert!(refused(&error), "{row}: {error:?}"),
            (None, Err(error)) => panic!("{row}: refused with {error:?}"),
            (Some(_), Ok(())) => panic!("{row}: accepted"),
        }
    }
}
