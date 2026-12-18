use super::chunks::{
    check_pinned_groups, insert_count, mixed_trace, prove_run, xbigint_configuration, Wires,
};
use crate::p1_count_header::{
    allocation_watch::watch,
    wire::{advised_native_start, RecordBlock},
};
use binary_jolt_arith::{family::capacity::RecordType, integer::MOpcode};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::proof::{admit_integer_chunk, inspect};
use binary_jolt_verifier::{
    admission::{
        descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows, DomainError},
        Admission,
    },
    bitz::{front::FrontError, plan::PlanError, prepared::PinnedArithmetic, prime::PrimeError},
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, FORMAT_EPOCH, PREFIX_BYTES},
    join::ExecutionStatement,
    proof::header_probe::{self, Entries},
    statement::{PinnedIntegerRecipe, PinnedIntegerShape},
    verifier::{verify, Chunk, VerifyRequest},
};
#[expect(
    unused_imports,
    clippy::unreadable_literal,
    reason = "the emitter writes one import list and plain literals for every schedule"
)]
const OCCUPIED_XBIGINT_SCHEDULE: Option<fn() -> Result<PinnedArithmetic, PlanError>> =
    include!("xbigint_schedule.rs");

// keep: (d) the First-role online and pinned readers each project the record block once
#[test]
fn pinned_xbigint_chunks_match_native_groups_and_bind_their_bigint_header() {
    let configuration = xbigint_configuration();
    let row = rows::continuation_advice_benchmark(configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let traced = mixed_trace(&admission, false);
    let run = prove_run(&traced, &2_u64.to_le_bytes(), 8).unwrap();
    let verifier = traced.preprocessing.verifier();
    let execution = ExecutionStatement {
        statement: traced.statement.clone(),
        n_max: 8,
    };
    let wires = Wires::new(&run);
    check_pinned_groups(&traced, &run, &wires, &execution);

    let class = BigintFlavour::from_slot(0, false).unwrap();
    let statement = wires.statements.first().unwrap();
    let wire = wires.proofs.first().unwrap();
    let continuation = statement.continuation.as_ref().unwrap();
    assert_eq!(continuation.role(), Role::First);
    let native = advised_native_start(wire, run.common.identity().commitment().samples.len());
    assert_eq!(wire[native..native + 32], row.digest().0);

    let (decoded, projections) = header_probe::observe_class_projections(|| {
        admit_integer_chunk(wire, verifier, statement, Some(&run.common), None)
    });
    let decoded = decoded.unwrap();
    assert_eq!(projections, 1);
    assert!(decoded
        .pinned_continuation_geometry_source()
        .unwrap()
        .is_none());
    let recipe = decoded.pinned_recipe().unwrap();
    let shape = recipe.shape();
    let header = decoded.header().counts().unwrap();
    assert!(header.counts.iter().all(|&count| count == 0));
    assert_eq!(
        header.integer_counts,
        MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL))
    );
    assert_eq!(shape.bigint, Some(&header.counts));
    assert_eq!(shape.counts, header.integer_counts);
    assert!(shape.matches_envelope(&admission, wire, statement));
    let arithmetic = recipe.arithmetic().unwrap();
    let image = |shape: PinnedIntegerShape<'_>, arithmetic: PinnedArithmetic| {
        PinnedIntegerRecipe::from_continuation_image(
            shape,
            continuation.role(),
            continuation.index(),
            None,
            Some(arithmetic),
        )
        .map_err(BinaryJoltVerifierError::from)
    };
    let pinned = |shape, arithmetic| {
        admit_integer_chunk(
            wire,
            verifier,
            statement,
            Some(&run.common),
            Some(image(shape, arithmetic)?),
        )
        .map(drop)
    };
    let (pinned_result, projections) =
        header_probe::observe_class_projections(|| pinned(shape, arithmetic.clone()));
    pinned_result.unwrap();
    assert_eq!(projections, 1);

    let _ = admit_integer_chunk(wire, verifier, statement, Some(&run.common), None).unwrap();
    let received = FORMAT_EPOCH ^ (1 << 24);
    let mut foreign = wire.clone();
    foreign.extend_from_slice(&u64::MAX.to_le_bytes());
    foreign[4..8].copy_from_slice(&received.to_le_bytes());
    let mut prepared = false;
    assert!(matches!(
        verify(VerifyRequest::chunk_bytes(verifier,statement,&foreign,Chunk(Some(&run.common))).on_decoded(||prepared=true)),
        Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
            FormatError::WrongEpoch { expected: FORMAT_EPOCH, received: actual }
        ))) if actual == received
    ));
    assert!(!prepared);

    let receipt = verify(VerifyRequest::pinned_chunk(
        verifier,
        statement,
        wire,
        image(shape, arithmetic.clone()).unwrap(),
        &run.common,
    ))
    .unwrap();
    assert_eq!(
        run.chunks.first().unwrap().proof.as_slice(),
        wire.as_slice()
    );
    let native_receipt = verify(VerifyRequest::chunk_bytes(
        verifier,
        statement,
        wire,
        Chunk(Some(&run.common)),
    ))
    .unwrap();
    assert!(native_receipt.seal().is_some());
    assert_eq!(
        (receipt.seal(), receipt.request_in(), receipt.request_out()),
        (
            native_receipt.seal(),
            native_receipt.request_in(),
            native_receipt.request_out(),
        )
    );

    // The previous occupied Xbigint schedule cannot replace the scalar M schedule: its
    // layout differs from the one its plan places for these counts, so the recipe does
    // not load. A forged Xbigint count below fails the same load check.
    let occupied = OCCUPIED_XBIGINT_SCHEDULE.unwrap()().unwrap();
    assert!(matches!(
        pinned(shape, occupied),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));

    // An M recipe never reads the Xbigint envelope, even with the same M counts.
    let as_m = PinnedIntegerShape {
        bigint: None,
        ..shape
    };
    assert!(!as_m.matches_envelope(&admission, wire, statement));
    assert!(matches!(
        pinned(as_m, arithmetic.clone()),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));
    let mut forged = header.counts;
    forged[usize::from(class.index())] += 1;
    let forged_shape = PinnedIntegerShape {
        bigint: Some(&forged),
        ..shape
    };
    assert!(!forged_shape.matches_envelope(&admission, wire, statement));
    assert!(matches!(
        pinned(forged_shape, arithmetic.clone()),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));

    let trace = native + REGISTERED_PREFIX_BYTES - PREFIX_BYTES;
    let start = trace + 2;
    let block = RecordBlock::read(wire, start, decoded.header().records());
    assert!(block.count(RecordType::Bigint(class).id()).is_none());

    // With an intact header and an empty body both readers must reach the first
    // commitment. Malformed counts must fail before any commitment read.
    let readers = |changed: &[u8]| {
        let pinned = || {
            verify(VerifyRequest::pinned_chunk(
                verifier,
                statement,
                changed,
                image(shape, arithmetic.clone()).unwrap(),
                &run.common,
            ))
            .map(drop)
        };
        let native = || {
            verify(VerifyRequest::chunk_bytes(
                verifier,
                statement,
                changed,
                Chunk(Some(&run.common)),
            ))
            .map(drop)
        };
        [observe(pinned), observe(native)]
    };
    let commitment = inspect(wire, verifier, statement).unwrap().body_offset();
    let mut prefix_allocations = Vec::new();
    for (error, entries, allocations) in readers(&wire[..commitment]) {
        assert!(
            matches!(error,BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated} if at==commitment),
            "valid header: {error:?}"
        );
        assert_eq!(entries.scheme, 1);
        assert!(entries.count_geometry > 0);
        prefix_allocations.push(allocations);
    }
    let rewrite = |is_bigint: bool, count: u32| {
        let changed = if is_bigint {
            insert_count(wire, start, &block, class, count)
        } else {
            let mut changed = wire.clone();
            let id = RecordType::M(MOpcode::MUL).id();
            for field in [block.capacity(id).unwrap(), block.count(id).unwrap()] {
                assert_eq!(&wire[field.clone()], &1_u32.to_le_bytes());
                changed[field].copy_from_slice(&count.to_le_bytes());
            }
            changed
        };
        assert!(!shape.matches_envelope(&admission, &changed, statement));
        changed
    };
    let over_rows = (1 << wire[trace]) + 1;
    for count in [1, 2] {
        let changed = rewrite(true, count);
        // A pinned recipe rejects a different in-budget count at the header. The
        // native reader admits it, then checks the proof against the new transcript.
        let start = inspect(&changed, verifier, statement)
            .unwrap()
            .body_offset();
        let check_readers = |wire: &[u8]| {
            let [(pinned, entries, _), (native, native_entries, _)] = readers(wire);
            assert_eq!(entries, Entries::default(), "Xbigint count {count}");
            assert!(
                matches!(
                    pinned,
                    BinaryJoltVerifierError::ProofDecode(ProofDecodeError::ProofShape)
                ),
                "Xbigint count {count}: {pinned:?}"
            );
            assert!(native_entries.count_geometry > 0);
            assert_eq!(native_entries.scheme, 1);
            native
        };
        assert!(matches!(
            check_readers(&changed[..start]),
            BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::Truncated } if at == start
        ));
        let native = check_readers(&changed);
        assert!(
            matches!(
                native,
                BinaryJoltVerifierError::Integer(FrontError::Prime(PrimeError::GrindFailed))
            ),
            "Xbigint count {count}: {native:?}"
        );
    }
    // Both readers refuse excess capacity before geometry, commitment decode
    // or any allocation beyond the count-independent prefix.
    let mut rejected_allocations = [None; 2];
    for is_bigint in [true, false] {
        for count in [over_rows, u32::MAX >> 1] {
            let changed = rewrite(is_bigint, count);
            for (reader, (error, entries, allocations)) in readers(&changed).into_iter().enumerate()
            {
                assert!(
                    matches!(
                        error,
                        BinaryJoltVerifierError::InvalidHeader(DomainError::Resource(
                            "live cycles"
                        ))
                    ),
                    "Xbigint = {is_bigint}, count {count}: {error:?}"
                );
                assert_eq!(entries, Entries::default(), "Xbigint = {is_bigint}");
                assert!(allocations < prefix_allocations[reader]);
                let fixed = rejected_allocations[reader].get_or_insert(allocations);
                assert_eq!(*fixed, allocations, "Xbigint = {is_bigint}, count {count}");
            }
        }
    }
}

/// Runs one reader and returns its error, its early-boundary entries and its allocations.
fn observe(
    read: impl FnOnce() -> Result<(), BinaryJoltVerifierError>,
) -> (BinaryJoltVerifierError, Entries, usize) {
    let ((result, entries), allocations) = watch(|| header_probe::observe(read));
    (result.unwrap_err(), entries, allocations)
}

// keep: (e) the borrowed guest reader rejects a foreign key or proof before verification
#[test]
fn borrowed_guest_rejects_cross_epoch() {
    use crate::guest_continuation::{
        request::{encode, EncodeRequest},
        KeyRoute, Phase, Request,
    };
    const BENCHMARK: KeyRoute<'static> = KeyRoute::Benchmark(DescriptorPolicy::experimental());
    let configuration = xbigint_configuration();
    let row = rows::continuation_advice_benchmark(configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let traced = mixed_trace(&admission, false);
    let run = prove_run(&traced, &2_u64.to_le_bytes(), 8).unwrap();
    let first = run.chunks.first().unwrap();
    let pp = traced.preprocessing.verifier();
    let key = pp.key().unwrap().to_bytes();
    let proof = first.proof.clone();
    let decoded =
        admit_integer_chunk(&proof, pp, &first.statement, Some(&run.common), None).unwrap();
    let (context, frame) = encode(EncodeRequest {
        configuration,
        key: &key,
        genesis: &traced.statement,
        genesis_log_ram: decoded.header().log_K_ram(),
        chunk: &first.statement,
        chunk_count: u32::try_from(run.chunks.len()).unwrap(),
        advice: &run.common,
        proof: &proof,
        incoming: None,
    })
    .unwrap();
    let request = Request::parse(&frame, &context).unwrap();
    let recipe = |_: &Request<'_>, _: &Admission| Ok(decoded.pinned_recipe().unwrap());
    assert!(request.verify_pinned(BENCHMARK, recipe, |_| {}).is_ok());
    let proof_at = request.proof_offset();
    assert_eq!(proof_at, 24 + context.len().next_multiple_of(8));
    for pad in 16 + context.len()..proof_at - 8 {
        assert_eq!(frame[pad], 0);
        let mut changed = frame.clone();
        changed[pad] = 1;
        assert!(Request::parse(&changed, &context).is_err());
    }
    let key_at = frame
        .windows(key.len())
        .position(|window| window == key)
        .unwrap();
    let foreign = (FORMAT_EPOCH ^ 0x0100_0000).to_le_bytes();
    let mut changed_proof = proof.clone();
    changed_proof[4..8].copy_from_slice(&foreign);
    let mut changed_request = Request::parse(&frame, &context).unwrap();
    changed_request.proof = &changed_proof;
    let mut entered_decoder = false;
    assert_eq!(
        changed_request
            .verify_pinned(BENCHMARK, recipe, |_| entered_decoder = true)
            .err(),
        Some(75)
    );
    assert!(!entered_decoder);
    for (offset, expected) in [(key_at, 71), (proof_at, 70)] {
        let mut changed = frame.clone();
        changed[offset + 4..offset + 8].copy_from_slice(&foreign);
        let mut changed_context = context.clone();
        if offset == key_at {
            let start = context
                .windows(key.len())
                .position(|window| window == key)
                .unwrap();
            changed_context[start + 4..start + 8].copy_from_slice(&foreign);
        }
        let mut verified = false;
        let result = Request::parse(&changed, &changed_context).and_then(|request| {
            request.verify_pinned(BENCHMARK, recipe, |phase| {
                verified |= matches!(phase, Phase::Verify);
            })
        });
        assert_eq!(result.err(), Some(expected));
        assert!(!verified);
    }
}
