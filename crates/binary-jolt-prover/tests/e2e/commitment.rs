//! Commitment scheme contracts and the commitment's place in the transcript.

use crate::{prepare::preprocessing_in, support};
use binary_jolt_arith::{BitsRow, Configuration, SHEET_COLUMNS};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{
        transparent::{
            TransparentBits, TransparentCommitment, TransparentError, TransparentOpening,
            TransparentState, TransparentStaticOpening,
        },
        BitsCommitmentProver, PcsDispatchError,
    },
    prover::prove_with_transcript,
};
use binary_jolt_transcript::{schedule::Output, ScriptedLaneInspection};
use binary_jolt_verifier::{
    admission::wire_bound::BackendWireBound,
    commitment::{
        squeeze_bytes, BitsCommitmentScheme, BitsGeometry, BitsOpening, BitsWire, CommittedInput,
        OpeningInput, OpeningRequest, StaticGeometry, StaticOpening,
    },
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::VectorProver,
    hash_suite::HashSuite,
    points::equality_table,
    program::ProgramMode,
    proof::{inspect, inspect_checked, stream::Stream},
    stages::spartan::lane,
    transcript::{preamble, recorded_fixture, PreparedTranscript, RecordedTranscript},
    verifier::{replay_bytes, ByteAdmission, Single, VerifyRequest},
    whir::{
        error::{WhirError, WhirPart},
        merkle::MerkleScratch,
        params::TraceOpening,
        WhirBits,
    },
};
use jolt_field::{One, Zero, F128};
use jolt_transcript::{protocol_tag, FieldTranscript, Transcript, TranscriptEvent};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::Arc;
use thiserror::Error;

fn basis(point: &[F128], index: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(bit, value)| {
            if (index >> bit) & 1 == 0 {
                F128::one() + *value
            } else {
                *value
            }
        })
        .product()
}
fn columns(bits: &[BitsRow], cycle: &[F128]) -> Vec<F128> {
    let weights = equality_table(cycle).unwrap();
    (0..SHEET_COLUMNS)
        .map(|column| {
            bits.iter()
                .zip(&weights)
                .map(|(row, weight)| {
                    if (row[column / 64] >> (column % 64)) & 1 == 0 {
                        F128::zero()
                    } else {
                        *weight
                    }
                })
                .sum()
        })
        .collect()
}

/// `opening` with one part malformed at a time.
fn malformed<'a>(opening: &BitsOpening<'a>) -> [BitsOpening<'a>; 4] {
    let shorter = |values: &'a [F128]| &values[..values.len() - 1];
    [
        BitsOpening {
            geometry: BitsGeometry {
                log_rows: opening.geometry.log_rows + 1,
            },
            ..*opening
        },
        BitsOpening {
            column_point: shorter(opening.column_point),
            ..*opening
        },
        BitsOpening {
            row_point: shorter(opening.row_point),
            ..*opening
        },
        BitsOpening {
            columns: shorter(opening.columns),
            ..*opening
        },
    ]
}

fn lifecycle<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>() {
    let mut random = StdRng::seed_from_u64(0x080c_0128);
    for log_rows in [3, 6] {
        let geometry = BitsGeometry { log_rows };
        let bits: Arc<[BitsRow]> = (0..1_usize << log_rows)
            .map(|_| random.gen::<BitsRow>())
            .collect();
        let mut prover = recorded_fixture(b"bits-shared-contract");
        let mut verifier = recorded_fixture(b"bits-shared-contract");
        for transcript in [&mut prover, &mut verifier] {
            transcript.append(&(log_rows as u64));
        }
        let (commitment, state) = S::commit(
            &(),
            HashSuite::Sha3_256,
            &Default::default(),
            geometry,
            TraceOpening::Public,
            &bits,
            &mut prover,
        )
        .unwrap();
        let retained = S::verify_commit(
            &(),
            HashSuite::Sha3_256,
            geometry,
            TraceOpening::Public,
            &commitment,
            &mut verifier,
        )
        .unwrap();
        assert_eq!(prover.events(), verifier.events());
        assert_eq!(prover.state(), verifier.state());
        let cycle = prover.challenge_vector(log_rows).unwrap();
        assert_eq!(cycle, verifier.challenge_vector(log_rows).unwrap());
        let values = columns(&bits, &cycle);
        for value in &values {
            prover.append(value);
            verifier.append(value);
        }
        let rho = prover.challenge_vector(8).unwrap();
        assert_eq!(rho, verifier.challenge_vector(8).unwrap());
        let opening = BitsOpening {
            geometry,
            column_point: &rho,
            row_point: &cycle,
            columns: &values,
        };
        let column_weights: Vec<_> = (0..SHEET_COLUMNS)
            .map(|column| basis(&rho, column))
            .collect();
        let bit_by_bit: F128 = bits
            .iter()
            .enumerate()
            .map(|(j, row)| {
                let cycle_weight = basis(&cycle, j);
                (0..SHEET_COLUMNS)
                    .filter(|column| row[column / 64] >> (column % 64) & 1 == 1)
                    .map(|column| column_weights[column] * cycle_weight)
                    .sum::<F128>()
            })
            .sum();
        assert_eq!(opening.value(), bit_by_bit);
        let proof = S::open(&(), state, &opening, &mut prover).unwrap();
        S::verify_opening(&(), retained, &opening, &proof, &mut verifier).unwrap();
        assert_eq!(prover.events(), verifier.events());
        assert_eq!(prover.state(), verifier.state());
    }
}

// keep: (a) the transparent scheme runs the generic commitment contract
#[test]
fn shared_commitment_contract_transparent() {
    lifecycle::<TransparentBits>();
}

// keep: (a) the WHIR scheme runs the generic commitment contract
#[test]
fn shared_commitment_contract_whir() {
    lifecycle::<WhirBits>();
}

// keep: (e) the WHIR prover refuses a malformed request before it touches the transcript
#[test]
fn whir_open_rejects_malformed_requests_without_absorption() {
    let empty: Arc<[BitsRow]> = Arc::from([]);
    let mut transcript = recorded_fixture(b"whir-adapter-shapes");
    for exponent in [0, 33] {
        assert_eq!(
            WhirBits::commit(
                &(),
                HashSuite::Sha3_256,
                &Default::default(),
                BitsGeometry { log_rows: exponent },
                TraceOpening::Public,
                &empty,
                &mut transcript
            )
            .err()
            .unwrap(),
            WhirError::UnsupportedGeometry { log_rows: exponent },
        );
    }
    let geometry = BitsGeometry { log_rows: 3 };
    assert_eq!(
        WhirBits::commit(
            &(),
            HashSuite::Sha3_256,
            &Default::default(),
            geometry,
            TraceOpening::Public,
            &empty,
            &mut transcript
        )
        .err()
        .unwrap(),
        WhirError::Shape {
            part: WhirPart::Rows,
            expected: 8,
            actual: 0
        },
    );

    let bits: Arc<[BitsRow]> = Arc::from([[0; 4]; 8]);
    let cycle = [F128::one(); 3];
    let opening = BitsOpening {
        geometry,
        column_point: &[F128::one(); 8],
        row_point: &cycle,
        columns: &columns(&bits, &cycle),
    };
    let shape = |part, expected, actual| WhirError::Shape {
        part,
        expected,
        actual,
    };
    let expected = [
        WhirError::GeometryMismatch {
            expected: geometry,
            actual: BitsGeometry { log_rows: 4 },
        },
        shape(WhirPart::ColumnPoint, 8, 7),
        shape(WhirPart::RowPoint, 3, 2),
        shape(WhirPart::Columns, 256, 255),
    ];
    for (request, expected) in malformed(&opening).into_iter().zip(expected) {
        let (_, state) = WhirBits::commit(
            &(),
            HashSuite::Sha3_256,
            &Default::default(),
            geometry,
            TraceOpening::Public,
            &bits,
            &mut transcript,
        )
        .unwrap();
        let before = transcript.state();
        let error = WhirBits::open(&(), state, &request, &mut transcript).err();
        assert_eq!(error, Some(expected));
        assert_eq!(transcript.state(), before);
    }
}

// keep: (e) each malformed or inconsistent transparent opening has its own typed error
#[test]
fn transparent_scheme_rejects_changed_bits_columns_geometry_and_point_shapes() {
    let geometry = BitsGeometry { log_rows: 3 };
    let bits: Arc<[BitsRow]> = (0..8_u64)
        .map(|j| [j.wrapping_mul(0x9137), !j, j.rotate_left(13), 0])
        .collect();
    let rho: Vec<_> = (0..8).map(|i| F128::from_raw(0x100 + i)).collect();
    let cycle: Vec<_> = (0..3).map(|i| F128::from_raw(0x200 + i)).collect();
    let values = columns(&bits, &cycle);
    let opening = BitsOpening {
        geometry,
        column_point: &rho,
        row_point: &cycle,
        columns: &values,
    };
    let mut transcript = recorded_fixture(b"bits-stand-in");
    let (commitment, state) = TransparentBits::commit(
        &(),
        HashSuite::Sha3_256,
        &Default::default(),
        geometry,
        TraceOpening::Public,
        &bits,
        &mut transcript,
    )
    .unwrap();
    let proof = TransparentBits::open(&(), state, &opening, &mut transcript).unwrap();
    assert!(Arc::ptr_eq(&proof.0, &bits));
    let mut verify = |opening: &BitsOpening<'_>, proof: &TransparentOpening| {
        TransparentBits::verify_opening(
            &(),
            (geometry, commitment),
            opening,
            proof,
            &mut transcript,
        )
    };
    verify(&opening, &proof).unwrap();

    let mut changed_bits = bits.to_vec();
    changed_bits[0][0] ^= 1;
    assert!(matches!(
        verify(&opening, &TransparentOpening(changed_bits.into())),
        Err(TransparentError::Digest)
    ));
    // Two column errors that cancel in the folded value.
    let mut cancelling = values.clone();
    cancelling[0] += basis(&rho, 1);
    cancelling[1] += basis(&rho, 0);
    let mut changed_values = values.clone();
    changed_values[0] += F128::one();
    let mut other_cycle = cycle.clone();
    other_cycle[0] += F128::one();
    for wrong in [
        BitsOpening {
            columns: &cancelling,
            ..opening
        },
        BitsOpening {
            columns: &changed_values,
            ..opening
        },
        BitsOpening {
            row_point: &other_cycle,
            ..opening
        },
    ] {
        assert!(matches!(
            verify(&wrong, &proof),
            Err(TransparentError::Evaluation)
        ));
    }
    let [other_geometry, shapes @ ..] = malformed(&opening);
    assert!(matches!(
        verify(&other_geometry, &proof),
        Err(TransparentError::Geometry)
    ));
    for shape in shapes {
        assert!(matches!(
            verify(&shape, &proof),
            Err(TransparentError::OpeningShape)
        ));
    }
    let oversized = BitsGeometry { log_rows: 21 };
    let unsupported = BitsOpening {
        geometry: oversized,
        ..opening
    };
    assert!(matches!(
        verify(&unsupported, &proof),
        Err(TransparentError::Dimension { log_rows: 21 })
    ));
    let (_, state) = TransparentBits::commit(
        &(),
        HashSuite::Sha3_256,
        &Default::default(),
        geometry,
        TraceOpening::Public,
        &bits,
        &mut transcript,
    )
    .unwrap();
    assert!(matches!(
        TransparentBits::open(&(), state, &unsupported, &mut transcript),
        Err(TransparentError::Dimension { log_rows: 21 })
    ));
}

// keep: (d) wire lengths and the size cap are checked before a table is allocated
#[test]
fn transparent_wire_lengths_and_unsupported_exponents_are_rejected_before_table_allocation() {
    let geometry = BitsGeometry { log_rows: 3 };
    let bytes = vec![0; 257];
    for length in 0..bytes.len() {
        assert_eq!(
            TransparentOpening::read(&bytes[..length], geometry).is_some(),
            length == 256
        );
        assert_eq!(
            TransparentCommitment::read(&bytes[..length], geometry).is_some(),
            length == 32
        );
    }
    assert!(TransparentOpening::read(&bytes, geometry).is_none());
    let unsupported = BitsGeometry { log_rows: 21 };
    let bits: Arc<[BitsRow]> = Arc::from([]);
    let mut transcript = recorded_fixture(b"bits-stand-in-bound");
    assert!(matches!(
        TransparentBits::commit(
            &(),
            HashSuite::Sha3_256,
            &Default::default(),
            unsupported,
            TraceOpening::Public,
            &bits,
            &mut transcript
        ),
        Err(TransparentError::Dimension { log_rows: 21 })
    ));
    assert!(matches!(
        TransparentBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            unsupported,
            TraceOpening::Public,
            &TransparentCommitment([0; 32]),
            &mut transcript
        ),
        Err(TransparentError::Dimension { log_rows: 21 })
    ));
    assert!(TransparentOpening::read(&[], unsupported).is_none());
    assert!(TransparentCommitment::read(&[0; 32], unsupported).is_none());
}

// keep: (e) the trace commitment is absorbed before the first front-end challenge
#[test]
fn trace_commitment_precedes_every_challenge() {
    let (statement, source, witness) = support::counting_loop();
    for program in [ProgramMode::Public, ProgramMode::Committed] {
        let preprocessing = preprocessing_in::<TransparentBits, _>(&source, program);
        let (proof, transcript) = prove_with_transcript::<TransparentBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
        let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
        let commitment = TransparentBits::read_stream_commitment(
            &mut header.stream(),
            BitsGeometry {
                log_rows: checked.log_T(),
            },
            checked.trace_opening(),
            header.parameter_set(),
        )
        .unwrap();
        let events = transcript.events();
        let absorbed = events
            .iter()
            .position(
                |event| matches!(event, TranscriptEvent::Absorb(bytes) if bytes.ends_with(&commitment.0)),
            )
            .unwrap();
        let drawn = events
            .iter()
            .position(|event| matches!(event, TranscriptEvent::Challenges(_)))
            .unwrap();
        assert!(absorbed < drawn, "{program:?}");
    }
}

#[derive(Debug, Error)]
enum LifecycleError {
    #[error(transparent)]
    Transparent(#[from] TransparentError),
    #[error("commitment message does not bind the scheme's challenge")]
    Message,
    #[error("partial opening {index} differs from the committed table")]
    Partial { index: usize },
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct LifecycleCommitment {
    digest: TransparentCommitment,
    message: [u8; 24],
}
impl BitsWire for LifecycleCommitment {
    fn write(&self, out: &mut Vec<u8>) {
        self.digest.write(out);
        out.extend_from_slice(&self.message);
    }
    fn read(bytes: &[u8], geometry: BitsGeometry) -> Option<Self> {
        let (digest, message) = bytes.split_at_checked(32)?;
        Some(Self {
            digest: TransparentCommitment::read(digest, geometry)?,
            message: message.try_into().ok()?,
        })
    }
}
struct LifecycleBits;
impl LifecycleBits {
    fn message<T: FieldTranscript<F128>>(transcript: &mut T) -> [u8; 24] {
        let mut message = [0; 24];
        squeeze_bytes(transcript, &mut message).unwrap();
        message
    }
    fn append_message<T: FieldTranscript<F128>>(transcript: &mut T, message: &[u8; 24]) {
        transcript.append(&protocol_tag(b"lifecycle-bits-test-message"));
        transcript.append_bytes(message);
    }
    fn partials(opening: &BitsOpening<'_>, bits: &[BitsRow]) -> Result<(), LifecycleError> {
        let weights: [F128; 4] =
            std::array::from_fn(|word| basis(&opening.column_point[6..], word));
        for index in 0..64 {
            let from_columns: F128 = opening.columns[index..]
                .iter()
                .step_by(64)
                .zip(weights)
                .map(|(value, weight)| *value * weight)
                .sum();
            let from_table: F128 = bits
                .iter()
                .enumerate()
                .map(|(j, row)| {
                    let value: F128 = row
                        .iter()
                        .zip(weights)
                        .filter_map(|(word, weight)| ((word >> index) & 1 != 0).then_some(weight))
                        .sum();
                    basis(opening.row_point, j) * value
                })
                .sum();
            if from_columns != from_table {
                return Err(LifecycleError::Partial { index });
            }
        }
        Ok(())
    }
}
impl BitsCommitmentScheme for LifecycleBits {
    const BACKEND_ID: Option<u16> = TransparentBits::BACKEND_ID;

    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        opening: TraceOpening,
        parameter_set: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        let digest =
            TransparentBits::read_stream_commitment(stream, geometry, opening, parameter_set)?;
        let message = stream
            .take(24)?
            .try_into()
            .map_err(|_| stream.error(ProofDecodeError::Scheme))?;
        Ok(LifecycleCommitment { digest, message })
    }

    fn verify_trace_stream<T: FieldTranscript<F128>>(
        setup: &Self::VerifierSetup,
        state: Self::VerifierState,
        static_state: Option<&Self::StaticState>,
        request: &OpeningRequest<'_>,
        stream: &mut Stream<'_>,
        session: (&mut T, &mut MerkleScratch),
    ) -> Result<(), BinaryJoltVerifierError> {
        let proof = (
            TransparentOpening::read_stream(stream, state.0)?,
            TransparentStaticOpening,
        );
        let input = match request.statics {
            Some(_) => OpeningInput::Committed(CommittedInput::Owned(&proof)),
            None => OpeningInput::Public(&proof.0),
        };
        Self::verify_trace_opening_in(setup, state, static_state, request, input, session)
    }

    fn trace_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        parameter_set: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        let mut bound =
            TransparentBits::trace_backend_bound(geometry, statics, configuration, parameter_set)?;
        if let Some(backend) = &mut bound {
            backend.framed_commitment_bytes += 24;
        }
        Ok(bound)
    }

    type CommittedOpeningProof = <TransparentBits as BitsCommitmentScheme>::CommittedOpeningProof;
    fn write_committed_opening(
        proof: &Self::CommittedOpeningProof,
        out: &mut Vec<u8>,
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &LifecycleCommitment,
    ) -> Result<(), LifecycleError> {
        Ok(TransparentBits::write_committed_opening(
            proof,
            out,
            geometry,
            static_geometry,
            configuration,
            &commitment.digest,
        )?)
    }
    fn read_committed_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        static_geometry: StaticGeometry,
        configuration: Configuration,
        commitment: &LifecycleCommitment,
    ) -> Option<Self::CommittedOpeningProof> {
        TransparentBits::read_committed_opening(
            bytes,
            geometry,
            static_geometry,
            configuration,
            &commitment.digest,
        )
    }
    fn verify_committed_opening<T: FieldTranscript<F128>>(
        setup: &(),
        state: Self::VerifierState,
        static_state: &Self::StaticState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        transcript: &mut T,
    ) -> Option<Result<(), LifecycleError>> {
        let CommittedInput::Owned(proof) = proof else {
            return None;
        };
        let verified = TransparentBits::verify_committed_opening(
            setup,
            state,
            static_state,
            opening,
            statics,
            CommittedInput::Owned(proof),
            transcript,
        )?;
        let (trace, _) = proof;
        Some(
            verified
                .map_err(LifecycleError::from)
                .and_then(|()| Self::partials(opening, &trace.0)),
        )
    }
    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
        commitment: &Self::Commitment,
    ) -> Option<Self::OpeningProof> {
        TransparentBits::read_opening(bytes, geometry, opening, &commitment.digest)
    }

    type StaticKey = <TransparentBits as BitsCommitmentScheme>::StaticKey;
    type StaticState = <TransparentBits as BitsCommitmentScheme>::StaticState;
    type StaticOpeningProof = <TransparentBits as BitsCommitmentScheme>::StaticOpeningProof;
    fn verify_static_commit<T: FieldTranscript<F128>>(
        setup: &(),
        suite: HashSuite,
        geometry: StaticGeometry,
        key: &Self::StaticKey,
        transcript: &mut T,
    ) -> Result<Self::StaticState, Self::Error> {
        Ok(TransparentBits::verify_static_commit(
            setup, suite, geometry, key, transcript,
        )?)
    }

    type VerifierSetup = ();
    type Commitment = LifecycleCommitment;
    type VerifierState = <TransparentBits as BitsCommitmentScheme>::VerifierState;
    type OpeningProof = TransparentOpening;
    type Error = LifecycleError;
    fn verify_commit<T: FieldTranscript<F128>>(
        setup: &(),
        suite: HashSuite,
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        commitment: &LifecycleCommitment,
        transcript: &mut T,
    ) -> Result<Self::VerifierState, Self::Error> {
        let state = TransparentBits::verify_commit(
            setup,
            suite,
            geometry,
            trace_opening,
            &commitment.digest,
            transcript,
        )?;
        let challenge = Self::message(transcript);
        if challenge != commitment.message {
            return Err(LifecycleError::Message);
        }
        Self::append_message(transcript, &commitment.message);
        Ok(state)
    }
    fn verify_opening<T: FieldTranscript<F128>>(
        setup: &(),
        state: Self::VerifierState,
        opening: &BitsOpening<'_>,
        proof: &TransparentOpening,
        transcript: &mut T,
    ) -> Result<(), Self::Error> {
        TransparentBits::verify_opening(setup, state, opening, proof, transcript)?;
        Self::partials(opening, &proof.0)
    }
}
impl BitsCommitmentProver for LifecycleBits {
    fn open_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        let trace = Self::open_dispatched(setup, state, opening, transcript)?;
        wire.hint_words("trace.rows", trace.0.as_ref().as_flattened());
        Ok(())
    }

    fn open_committed_dispatched_stream<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: Self::DispatchState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<(), PcsDispatchError> {
        Self::open_dispatched_stream(setup, state, opening, transcript, wire)?;
        Self::open_static(setup, static_state, statics, transcript)
            .map(|_| ())
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
    fn open_committed_dispatched<T: PreparedTranscript>(
        setup: &(),
        state: TransparentState,
        static_state: &Self::StaticProverState,
        opening: &BitsOpening<'_>,
        statics: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::CommittedOpeningProof, PcsDispatchError> {
        TransparentBits::open_committed_dispatched(
            setup,
            state,
            static_state,
            opening,
            statics,
            transcript,
        )
    }
    type StaticProverState = <TransparentBits as BitsCommitmentProver>::StaticProverState;
    fn verifier_setup(setup: &()) -> &() {
        setup
    }
    fn commit_static<T: PreparedTranscript>(
        setup: &(),
        suite: HashSuite,
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        transcript: &mut T,
    ) -> Result<(Self::StaticKey, Self::StaticProverState), Self::Error> {
        Ok(TransparentBits::commit_static(
            setup, suite, geometry, rows, transcript,
        )?)
    }

    fn open_static<T: PreparedTranscript>(
        setup: &Self::ProverSetup,
        state: &Self::StaticProverState,
        opening: &StaticOpening<'_>,
        transcript: &mut T,
    ) -> Result<Self::StaticOpeningProof, Self::Error> {
        Ok(TransparentBits::open_static(
            setup, state, opening, transcript,
        )?)
    }

    type ProverSetup = ();
    type TraceParameters = ();
    type ProverState = TransparentState;
    fn commit<T: PreparedTranscript>(
        setup: &(),
        suite: HashSuite,
        parameters: &(),
        geometry: BitsGeometry,
        trace_opening: TraceOpening,
        bits: &Arc<[BitsRow]>,
        transcript: &mut T,
    ) -> Result<(LifecycleCommitment, Self::ProverState), Self::Error> {
        let (digest, state) = TransparentBits::commit(
            setup,
            suite,
            parameters,
            geometry,
            trace_opening,
            bits,
            transcript,
        )?;
        let message = Self::message(transcript);
        Self::append_message(transcript, &message);
        Ok((LifecycleCommitment { digest, message }, state))
    }
    fn open<T: PreparedTranscript>(
        setup: &(),
        state: TransparentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<TransparentOpening, Self::Error> {
        let proof = TransparentBits::open(setup, state, opening, transcript)?;
        Self::partials(opening, &proof.0)?;
        Ok(proof)
    }
    type DispatchState = TransparentState;
    fn open_dispatched<T: PreparedTranscript>(
        setup: &(),
        state: TransparentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<TransparentOpening, PcsDispatchError> {
        Self::open(setup, state, opening, transcript)
            .map_err(|error| PcsDispatchError::Scheme(Box::new(error)))
    }
}

// keep: (e) the verifier must bind the second commitment message before drawing tau
#[test]
fn interactive_commitment_checks_all_partials_and_rejects_late_replay() {
    let (statement, source, witness) = support::counting_loop();
    let preprocessing = preprocessing_in::<LifecycleBits, _>(&source, ProgramMode::Committed);
    let (proof, prover) = prove_with_transcript::<_, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let verifier = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(prover.state(), verifier.state());

    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let geometry = BitsGeometry {
        log_rows: checked.log_T(),
    };
    let mut stream = header.stream();
    let start = stream.position();
    let commitment = LifecycleBits::read_stream_commitment(
        &mut stream,
        geometry,
        checked.trace_opening(),
        header.parameter_set(),
    )
    .unwrap();
    assert_eq!(stream.position() - start, 56);
    let replay = |transcript: &mut RecordedTranscript| {
        LifecycleBits::verify_commit(
            preprocessing.verifier().scheme(),
            preprocessing.verifier().hash_suite(),
            geometry,
            checked.trace_opening(),
            &commitment,
            transcript,
        )
    };
    let start = || preamble(&checked, header.parameter_set()).unwrap();
    let _on_time = replay(&mut start()).unwrap();
    let mut late = start();
    let _outer = lane::verify::from_log_T(
        checked.log_T(),
        &mut late,
        &mut VectorProver::for_statement(checked.phase_plan().unwrap()),
    )
    .unwrap();
    assert!(matches!(replay(&mut late), Err(LifecycleError::Message)));
}
