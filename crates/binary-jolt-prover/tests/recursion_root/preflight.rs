use allocation_watch::watch;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::statement::PinnedIntegerRecipe;
use common::jolt_device::MemoryConfig;
use continuation::request::CONTEXT_MISMATCH;
use continuation_group::Phase as GroupPhase;
use jolt_transcript::PROTOCOL_ID;
use outer::{Input as OuterInput, OUTER_MAGIC};

const FOREIGN_EPOCH: u32 = FORMAT_EPOCH ^ 0x0102_0304;

fn foreign_epoch(frame: &mut [u8]) {
    frame[PREFIX_BYTES - 5..PREFIX_BYTES - 1].copy_from_slice(&FOREIGN_EPOCH.to_le_bytes());
}

fn wrong_epoch(status: u64) -> FrameError {
    FrameError::Format {
        status,
        error: FormatError::WrongEpoch {
            expected: FORMAT_EPOCH,
            received: FOREIGN_EPOCH,
        },
    }
}

fn outer_request(inputs: &[u8], max_input: u64, proof: &[u8]) -> Vec<u8> {
    let memory = MemoryConfig {
        max_input_size: max_input,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 4096,
        program_size: Some(4096),
    };
    let mut frame = vec![0; size_of::<u64>()];
    frame.extend_from_slice(OUTER_MAGIC);
    frame.extend_from_slice(&PROTOCOL_ID);
    for word in [
        u64::from(Configuration::RV64I.with(Addon::Xkeccak).mask()),
        0,
        memory.max_input_size,
        memory.max_output_size,
        memory.max_trusted_advice_size,
        memory.max_untrusted_advice_size,
        memory.stack_size,
        memory.heap_size,
        memory.program_size.unwrap(),
    ] {
        frame.extend_from_slice(&word.to_le_bytes());
    }
    for blob in [inputs, &[0x10; 16], &[0x20], &[]] {
        frame.extend_from_slice(&(blob.len() as u64).to_le_bytes());
        frame.extend_from_slice(blob);
    }
    frame.resize(frame.len().next_multiple_of(8), 0);
    frame.extend_from_slice(&(proof.len() as u64).to_le_bytes());
    frame.extend_from_slice(proof);
    let len = frame.len() as u64;
    *frame.first_chunk_mut().unwrap() = len.to_le_bytes();
    frame
}

// keep: (e) outer profiling input checks declared bounds and proof epoch before copying I/O
#[test]
fn outer_request_checks_limits_and_epoch_before_allocation() {
    let inputs = [0x42; 512];
    let mut proof = Vec::new();
    ProofKind::RegisteredNative.write(&mut proof);
    let valid = outer_request(&inputs, inputs.len() as u64, &proof);
    assert_eq!(
        OuterInput::parse(&valid, None)
            .unwrap()
            .statement
            .device
            .inputs,
        inputs
    );
    let oversized = outer_request(&inputs, inputs.len() as u64 - 1, &proof);
    let (result, count) = watch(|| OuterInput::parse_checked(&oversized, None));
    assert_eq!(result.err(), Some(FrameError::Wire(46)));
    assert_eq!(count, 0, "oversized outer request allocated");

    foreign_epoch(&mut proof);
    let foreign = outer_request(&inputs, inputs.len() as u64, &proof);
    let (result, count) = watch(|| OuterInput::parse_checked(&foreign, None));
    assert_eq!(result.err(), Some(wrong_epoch(53)));
    assert_eq!(count, 0, "foreign outer proof allocated");
}

// keep: (e) the guest readers reject malformed envelopes under the authorized route
#[test]
fn guest_readers_refuse_tampered_envelopes() {
    let mut wrong_kind = Vec::new();
    ProofKind::Integer.write(&mut wrong_kind);
    let wrong_outer = outer_request(&[], 0, &wrong_kind);
    assert_eq!(
        OuterInput::parse_checked(&wrong_outer, None).err(),
        Some(FrameError::Format {
            status: 53,
            error: FormatError::DisallowedKind(3),
        })
    );

    let (context, frame) = fresh::joint_requests().first().unwrap();
    let request = Request::parse(frame, context).unwrap();
    let _ = request.verify_native(BENCHMARK).unwrap();
    let authorize = |wire: &[u8]| {
        if wire == context.as_slice() {
            Ok(())
        } else {
            Err(CONTEXT_MISMATCH)
        }
    };
    let check = |proof: &[u8], expected| {
        let changed = request.replace_proof(proof).unwrap();
        assert_eq!(
            Request::parse_checked(&changed, authorize).err(),
            Some(expected)
        );
    };
    let mut changed = request.proof.to_vec();
    changed[8] = 4;
    check(
        &changed,
        FrameError::Format {
            status: 70,
            error: FormatError::DisallowedKind(4),
        },
    );
    changed[8] = 7;
    foreign_epoch(&mut changed);
    check(&changed, wrong_epoch(70));
    // The guest checks the prefix at ingress and the body during streamed verification.
    let body_error = |proof: &[u8]| {
        let changed = request.replace_proof(proof).unwrap();
        let ingress = Request::parse_checked(&changed, authorize).unwrap();
        assert_eq!(ingress.verify_native(BENCHMARK).err(), Some(76));
        ingress
            .with_admission(BENCHMARK, |preprocessing, common| {
                verify_execution(VerifyRequest::chunk_bytes(
                    &preprocessing,
                    &ingress.statement,
                    ingress.proof,
                    Chunk(Some(common)),
                ))
                .map(drop)
                .unwrap_err()
            })
            .unwrap()
    };
    assert!(matches!(
        body_error(&request.proof[..request.proof.len() - 1]),
        BinaryJoltVerifierError::Wire {
            error: ProofDecodeError::Truncated,
            ..
        }
    ));
    let mut trailing = request.proof.to_vec();
    trailing.push(0);
    assert!(matches!(
        body_error(&trailing),
        BinaryJoltVerifierError::Wire {
            at,
            error: ProofDecodeError::TrailingBytes,
        } if at == request.proof.len()
    ));

    let old = with_old_joint_count_buckets(&request);
    let changed = request.replace_proof(&old).unwrap();
    let ingress = Request::parse_checked(&changed, authorize).unwrap();
    let decoded = ingress
        .with_admission(BENCHMARK, |preprocessing, common| {
            binary_jolt_verifier::proof::admit_integer_chunk(
                ingress.proof,
                &preprocessing,
                &ingress.statement,
                Some(common),
                None,
            )
            .map(drop)
        })
        .unwrap();
    assert!(matches!(
        decoded,
        Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
    ));
}

// keep: (e) a continuation request checks both key and enclosed proof epochs before allocation
#[test]
fn continuation_checks_key_and_proof_epochs_before_allocation() {
    let (context, bytes) = fresh::joint_requests().first().unwrap();
    let request = Request::parse(bytes, context).unwrap();
    let mut foreign_context = context.clone();
    let key_at = embedded_offset(context, request.key);
    foreign_epoch(&mut foreign_context[key_at..]);
    let with_foreign_key = request.replace_context(&foreign_context).unwrap();
    let (result, count) = watch(|| Request::parse_checked(&with_foreign_key, |_| Ok(())));
    assert_eq!(result.err(), Some(wrong_epoch(71)));
    assert_eq!(count, 0, "foreign continuation key allocated");

    let mut with_foreign_proof = bytes.clone();
    foreign_epoch(&mut with_foreign_proof[request.proof_offset()..]);
    let (result, count) = watch(|| Request::parse_checked(&with_foreign_proof, |_| Ok(())));
    assert_eq!(result.err(), Some(wrong_epoch(70)));
    assert_eq!(count, 0, "foreign continuation proof allocated");
}

// keep: (b) standalone pinned verification checks the shape before key replay
#[test]
fn continuation_selects_shapes_before_key_replay() {
    const UNSCHEDULED: u64 = u64::MAX;
    let packets = fresh::joint_requests();
    let (context, bytes) = packets.first().unwrap();
    let request = Request::parse(bytes, context).unwrap();
    let key_at = embedded_offset(context, request.key);
    let mut changed_context = context.clone();
    changed_context[key_at + request.key.len() - 1] ^= 1;
    let changed_bytes = request.replace_context(&changed_context).unwrap();
    let changed = Request::parse(&changed_bytes, &changed_context).unwrap();
    let replay = changed.with_admission(BENCHMARK, |_, _| ()).err();
    assert!(replay.is_some_and(|code| code != UNSCHEDULED));
    let unscheduled = |_: &Request<'_>, _: &Admission| Err::<PinnedIntegerRecipe, _>(UNSCHEDULED);
    assert_eq!(
        changed.verify_pinned(BENCHMARK, unscheduled, |_| {}).err(),
        Some(UNSCHEDULED)
    );
}

// keep: (e) group verification checks the sibling's proof prefix before decoding either body
#[test]
fn continuation_group_checks_sibling_prefix_before_decoding() {
    let packets = fresh::joint_requests();
    let (first_context, first_request) = packets.first().unwrap();
    let (last_context, last_request) = packets.last().unwrap();
    let mut foreign = Request::parse(last_request, last_context)
        .unwrap()
        .proof
        .to_vec();
    foreign_epoch(&mut foreign);
    let frame = continuation_group::encode(&[first_request, last_request]).unwrap();
    let mut phases = Vec::new();
    let result = continuation_group::verify(
        &frame,
        &[[0; 32]; 2],
        BENCHMARK,
        |bytes| {
            if bytes == last_request.as_slice() {
                let mut sibling = Request::parse(bytes, last_context)?;
                sibling.proof = &foreign;
                Ok(sibling)
            } else {
                Request::parse(bytes, first_context)
            }
        },
        |phase| phases.push(phase),
    );
    assert_eq!(result.err(), Some(75));
    assert_eq!(phases, [GroupPhase::Prepare]);
}

// keep: (e) a continuation request checks the declared horizon before allocation
#[test]
fn continuation_checks_declared_chunk_horizon_before_allocation() {
    let (context, bytes) = fresh::joint_requests().first().unwrap();
    let request = Request::parse(bytes, context).unwrap();
    let mut oversized = context.clone();
    // The cap follows the magic, protocol, configuration and genesis RAM exponent.
    let cap_at = size_of::<u64>() + PROTOCOL_ID.len() + 2;
    let cap = &mut oversized[cap_at..][..size_of::<u32>()];
    assert_eq!(cap, &request.chunk_cap.to_le_bytes());
    cap.copy_from_slice(&u32::MAX.to_le_bytes());
    let bytes = request.replace_context(&oversized).unwrap();
    let (result, count) = watch(|| Request::parse_checked(&bytes, |_| Ok(())));
    assert_eq!(result.err(), Some(FrameError::Wire(72)));
    assert_eq!(count, 0, "oversized continuation horizon allocated");
}

// keep: (e) a root's enclosed foreign proof fails before trusted Group or Upper key replay
#[test]
fn root_checks_enclosed_proof_epoch_before_key_replay() {
    let root = fresh::root();
    assert!(verify_two_key_root(root, root.legacy_keys()).is_ok());
    let foreign = change_root(root, |node| {
        let mut proof = node.proof.to_vec();
        foreign_epoch(&mut proof);
        encode_child(&root.upper_key, node.statement, &proof).unwrap()
    });
    let (result, count) = watch(|| verify(&root.inputs(&foreign)));
    assert_eq!(result.err(), Some(RootError::Frame(wrong_epoch(90))));
    assert_eq!(
        count, 0,
        "foreign root reached receipt decoding or key replay"
    );
    let keys = RootKeys::GroupAndUnion {
        group: &root.group_key()[..PREFIX_BYTES + 32],
        upper: &root.upper_key,
    };
    assert_eq!(
        verify(&RootInputs {
            keys,
            ..root.inputs(&foreign)
        })
        .err(),
        Some(RootError::Frame(wrong_epoch(90)))
    );
}
