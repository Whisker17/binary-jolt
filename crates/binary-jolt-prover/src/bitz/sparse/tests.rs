#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::wildcard_enum_match_arm,
    reason = "finite catalog fixtures and verifier rejection assertions"
)]

use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
use binary_jolt_verifier::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
use binary_jolt_verifier::bitz::leaves::{
    compile, AdviceKind, BoundPiece, CompiledLeaves, LeavesError, Piece, PieceClass, PieceWeight,
    SparseEndpoints,
};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::{
    plan, BitzVersion, IntegerClass, IntegerShape, Levels, Placement,
};
use binary_jolt_verifier::bitz::sparse::{EndpointValues, SparseGeometry, SparsePrologue};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use jolt_field::{One, Zero, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, FieldTranscript, Keccak,
    ProverTranscript, ScriptedTranscript, Transcript, TranscriptEvent, VerifierTranscript,
};
use std::error::Error;
use std::sync::Arc;

use super::{members, prologue, RecordSource};
use crate::bitz::piop::Witness;

pub(super) const SESSION: &[u8] = b"bitz-sparse-tests";

pub(super) fn element(seed: usize) -> F128 {
    F128::from_raw((seed as u128 + 3).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
}

fn boolean(index: usize, length: usize) -> Vec<F128> {
    (0..length)
        .map(|bit| F128::from_raw(((index >> bit) & 1) as u128))
        .collect()
}

pub(super) fn fixture(classes: &[(MOpcode, usize)]) -> (Witness, IntegerLayout, Option<Placement>) {
    fixture_at(classes, 12)
}

/// [`fixture`] placed in a trace of `2^log_t` cycles.
pub(super) fn fixture_at(
    classes: &[(MOpcode, usize)],
    log_t: u8,
) -> (Witness, IntegerLayout, Option<Placement>) {
    let inputs = [
        (91, 7),
        (u64::MAX - 22, 5),
        (17, 0),
        (1 << 63, u64::MAX),
        (1 << 31, u64::MAX),
        (0, 13),
        (u64::MAX, 1 << 63),
        (123_456, 113),
    ];
    let mut witness = Witness::default();
    let mut counts = [0u64; IntegerClass::COUNT];
    for &(opcode, count) in classes {
        witness.records[opcode as usize] = (0..count)
            .map(|index| {
                let (left, right) = inputs[index % inputs.len()];
                opcode.encode(left, right)
            })
            .collect();
        let catalog = IntegerClass::of_opcode(opcode);
        counts[IntegerClass::ALL
            .iter()
            .position(|&c| c == catalog)
            .unwrap()] = count as u64;
    }
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let placement = plan(
        &IntegerShape {
            counts,
            log_T: log_t,
        },
        &BitzVersion::DEFAULT,
    )
    .unwrap()
    .unwrap()
    .late;
    (witness, layout, placement)
}

pub(super) fn packed(record: Record, opcode: MOpcode, quotient: bool) -> u64 {
    let width = opcode.width().bits();
    if u32::from(record.position) >= width {
        return 0;
    }
    let word = opcode.width().truncate(record.advice);
    if quotient {
        word >> record.position
    } else {
        word & ((1u64 << record.position) - 1)
    }
}

fn omega(log_records: usize, seed: usize) -> Omega {
    let low = usize::from(log_records != 0);
    let table = (0..64usize << low)
        .map(|index| element(seed + index * 7))
        .collect();
    let tensor = OmegaTensor::new(
        0,
        (low..log_records)
            .map(|index| element(seed + index + 101))
            .collect(),
        TableBits::Word,
        table,
    )
    .unwrap();
    let mut omega = Omega::tensors(vec![tensor]).unwrap();
    omega.add_scaled(
        element(seed + 51),
        &Omega::tensors(vec![OmegaTensor::word_window(
            0,
            (0..log_records)
                .map(|index| element(seed + index + 81))
                .collect(),
            &std::array::from_fn(|index| element(seed + index + 91)),
        )
        .unwrap()
        .scaled(element(seed + 71))])
        .unwrap(),
    );
    omega
}

fn source(record: Record, source: SourceId) -> u64 {
    match source {
        SourceId::Rs1Value => record.rs1,
        SourceId::Rs2Value => record.rs2,
        SourceId::RdOut => record.rd,
        SourceId::ShouldBranch => u64::from(record.zero_divisor),
        SourceId::JalrLowBit => u64::from(record.overflow),
        SourceId::KeysDiffer => u64::from(record.keys_differ),
        SourceId::Position(digit) => u64::from((record.position >> (3 * digit.get())) & 7),
        SourceId::PositionOneHot(digit) => 1 << ((record.position >> (3 * digit.get())) & 7),
        _ => panic!("not a sparse primitive"),
    }
}

pub(super) fn weighted(
    omega: &Omega,
    records: &[Record],
    log_records: usize,
    word: impl Fn(Record) -> u64,
) -> F128 {
    records
        .iter()
        .copied()
        .enumerate()
        .map(|(index, record)| {
            let value = word(record);
            (0..64)
                .filter(|bit| value >> bit & 1 != 0)
                .map(|bit| {
                    omega
                        .evaluate(&boolean(index, log_records), &boolean(bit, 6))
                        .unwrap()
                })
                .sum::<F128>()
        })
        .sum()
}

pub(super) fn inputs(witness: &Witness, layout: &IntegerLayout) -> Vec<BoundPiece> {
    layout
        .m_blocks()
        .filter(|&(opcode, _)| IntegerClass::of_opcode(opcode).descriptor().decoder)
        .flat_map(|(opcode, block)| {
            [true, false].map(|quotient| {
                let omega = omega(block.log_capacity, usize::from(!quotient) * 139 + 11);
                let value = weighted(
                    &omega,
                    &witness.records[opcode as usize],
                    block.log_capacity,
                    |record| packed(record, opcode, quotient),
                );
                BoundPiece {
                    piece: Piece {
                        class: if quotient {
                            PieceClass::Quotient(opcode)
                        } else {
                            PieceClass::Gap(opcode)
                        },
                        weight: PieceWeight::Original(omega),
                    },
                    value,
                }
            })
        })
        .collect()
}

pub(super) fn endpoints_hold(
    endpoints: &SparseEndpoints,
    witness: &Witness,
    layout: &IntegerLayout,
) -> bool {
    let mut endpoints = endpoints.clone();
    endpoints.native.extend(
        endpoints
            .positions
            .drain(..)
            .map(|p| p.normalize().unwrap()),
    );
    endpoints.native.iter().all(|endpoint| {
        let (_, block) = layout
            .m_blocks()
            .find(|&(opcode, _)| opcode == endpoint.opcode)
            .unwrap();
        endpoint.claim.value
            == weighted(
                &endpoint.claim.omega,
                &witness.records[endpoint.opcode as usize],
                block.log_capacity,
                |record| source(record, endpoint.claim.source),
            )
    }) && endpoints.advice.iter().all(|endpoint| {
        let AdviceKind::M(opcode) = endpoint.kind else {
            panic!("expected M advice endpoint");
        };
        let (_, block) = layout.m_blocks().find(|&(op, _)| op == opcode).unwrap();
        endpoint.value
            == weighted(
                &endpoint.omega,
                &witness.records[opcode as usize],
                block.log_capacity,
                |record| opcode.width().truncate(record.advice),
            )
    })
}

#[derive(Clone)]
struct SparseRecording {
    prologue_nonce: Option<u64>,
    rounds: CompressedSumcheckProof<F128>,
    endpoints: Vec<EndpointValues>,
}

fn prove_sparse<T: FieldTranscript<F128> + ProverTranscript>(
    layout: &IntegerLayout,
    decoder: &[BoundPiece],
    witness: &Witness,
    transcript: &mut T,
) -> Result<(SparseRecording, SparseEndpoints), Box<dyn Error>> {
    let geometry = SparseGeometry::new(layout, decoder.len(), None)?;
    let (prologue_nonce, prologue) = prologue(layout, &geometry, decoder, transcript)?;
    let records: Arc<dyn RecordSource + Send> = Arc::new(witness.clone());
    let members = members(&prologue, Some(&records))?;
    let widths = geometry.degrees().collect::<Vec<_>>();
    let schedule = HostSchedule::standalone(&widths)?.into_schedule();
    let (rounds, outcomes) =
        crate::stages::hosted::prove_standalone(members, schedule, transcript)?;
    let endpoints = prologue
        .members()
        .iter()
        .zip(&outcomes)
        .map(|(member, outcome)| member.endpoint_shape().from_values(&outcome.output_claims))
        .collect::<Result<Vec<_>, _>>()?;
    let registered = prologue.register(
        outcomes.iter().map(|outcome| outcome.point.as_slice()),
        &endpoints,
    )?;
    Ok((
        SparseRecording {
            prologue_nonce,
            rounds: rounds.proof,
            endpoints,
        },
        registered,
    ))
}

fn verify_sparse<T: FieldTranscript<F128>>(
    layout: &IntegerLayout,
    decoder: &[BoundPiece],
    proof: &SparseRecording,
    transcript: &mut T,
) -> Result<SparseEndpoints, Box<dyn Error>> {
    let geometry = SparseGeometry::new(layout, decoder.len(), None)?;
    let prologue = SparsePrologue::verify(
        layout,
        &geometry,
        decoder.iter(),
        proof.prologue_nonce,
        transcript,
    )?;
    let checks = prologue.checks(&proof.endpoints)?;
    let members = checks
        .iter()
        .map(|check| check as &dyn HostedMember)
        .collect::<Vec<_>>();
    let schedule =
        HostSchedule::standalone(&geometry.degrees().collect::<Vec<_>>())?.into_schedule();
    let outcomes = verify_standalone("sparse", &members, &schedule, &proof.rounds, transcript)?;
    Ok(prologue.register(
        outcomes.iter().map(|outcome| outcome.point.as_slice()),
        &proof.endpoints,
    )?)
}

pub(super) fn bind_inputs<T: Transcript>(decoder: &[BoundPiece], transcript: &mut T) {
    transcript.append_values(&decoder.iter().map(|input| input.value).collect::<Vec<_>>());
}

fn round_trip(
    witness: &Witness,
    layout: &IntegerLayout,
    decoder: &[BoundPiece],
) -> (SparseRecording, SparseEndpoints) {
    let tag = protocol_tag(SESSION);
    let mut prover = prover_transcript::<Keccak>(&tag, b"");
    bind_inputs(decoder, &mut prover);
    let (proof, endpoints) = prove_sparse(layout, decoder, witness, &mut prover).unwrap();
    let narg = prover.narg_string().to_vec();
    let mut verifier = verifier_transcript::<Keccak>(&tag, b"", &narg);
    bind_inputs(decoder, &mut verifier);
    let verified = verify_sparse(layout, decoder, &proof, &mut verifier).unwrap();
    verifier.check_eof().unwrap();
    assert_eq!(verified, endpoints);
    assert!(endpoints_hold(&endpoints, witness, layout));
    let geometry = SparseGeometry::new(layout, decoder.len(), None).unwrap();
    let schedule = HostSchedule::standalone(&geometry.degrees().collect::<Vec<_>>()).unwrap();
    assert_eq!(
        proof
            .rounds
            .round_polynomials
            .iter()
            .map(|round| round.coeffs_except_linear_term().len())
            .collect::<Vec<_>>(),
        schedule.degrees()
    );
    (proof, endpoints)
}

#[test]
fn every_opcode_closes_sparse_claims_and_emits_hosted_widths() {
    for opcode in MOpcode::ALL {
        for count in [1, 7] {
            let (witness, layout, placement) = fixture(&[(opcode, count)]);
            let (proof, _) = round_trip(&witness, &layout, &inputs(&witness, &layout));
            if placement.is_none() && opcode.class().sign_extension().is_none() {
                assert_eq!(proof.prologue_nonce, None);
            }
        }
    }
}

#[test]
fn joint_prefixes_and_unequal_record_suffixes_match_hosted_widths() {
    for classes in [
        vec![(MOpcode::DIVU, 1), (MOpcode::REM, 7)],
        vec![(MOpcode::DIVU, 7), (MOpcode::REM, 1)],
        vec![(MOpcode::DIVW, 3), (MOpcode::REMW, 7)],
        vec![(MOpcode::DIVW, 7), (MOpcode::REMW, 3)],
        vec![(MOpcode::REM, 3), (MOpcode::REMW, 7)],
    ] {
        let (witness, layout, _) = fixture(&classes);
        let _ = round_trip(&witness, &layout, &inputs(&witness, &layout));
    }
}

#[test]
fn zero_record_padding_keeps_native_endpoint_claims_unscaled() {
    let (witness, layout, _) = fixture(&[(MOpcode::DIVU, 1), (MOpcode::REM, 7)]);
    let decoder = inputs(&witness, &layout);
    let tag = protocol_tag(SESSION);
    let mut setup = ScriptedTranscript::<_, F128>::new(prover_transcript::<Keccak>(&tag, b""));
    bind_inputs(&decoder, &mut setup);
    let geometry = SparseGeometry::new(&layout, decoder.len(), None).unwrap();
    let (_, prologue) = prologue(&layout, &geometry, &decoder, &mut setup).unwrap();
    let setup_fields = setup
        .events()
        .iter()
        .filter_map(|event| {
            if let TranscriptEvent::Challenges(values) = event {
                Some(values.len())
            } else {
                None
            }
        })
        .sum::<usize>();
    let widths = geometry.degrees().collect::<Vec<_>>();
    let rounds = HostSchedule::standalone(&widths).unwrap().rounds();
    let mut script = vec![element(701); setup_fields + prologue.members().len() + rounds];
    script[setup_fields + prologue.members().len()] = F128::one();
    let mut prover =
        ScriptedTranscript::with_script(prover_transcript::<Keccak>(&tag, b""), script.clone());
    bind_inputs(&decoder, &mut prover);
    let (proof, endpoints) = prove_sparse(&layout, &decoder, &witness, &mut prover).unwrap();
    assert!(endpoints_hold(&endpoints, &witness, &layout));
    let narg = prover.narg_string().to_vec();
    let mut verifier =
        ScriptedTranscript::with_script(verifier_transcript::<Keccak>(&tag, b"", &narg), script);
    bind_inputs(&decoder, &mut verifier);
    assert_eq!(
        verify_sparse(&layout, &decoder, &proof, &mut verifier).unwrap(),
        endpoints
    );
    verifier.check_eof().unwrap();
}

#[test]
fn remw_out_of_range_positions_decode_to_zero() {
    let (mut witness, layout, _) = fixture(&[(MOpcode::REMW, 3)]);
    for (record, position) in witness.records[MOpcode::REMW as usize]
        .iter_mut()
        .zip([32, 47, 63])
    {
        record.position = position;
        record.advice = 0xffff_ffef;
    }
    let decoder = inputs(&witness, &layout);
    assert!(decoder.iter().all(|piece| piece.value.is_zero()));
    let _ = round_trip(&witness, &layout, &decoder);
}

#[test]
fn wrong_comparison_bit_and_wrong_packed_values_are_rejected() {
    let (mut witness, layout, _) = fixture(&[(MOpcode::DIVU, 3)]);
    witness.records[MOpcode::DIVU as usize][0].keys_differ ^= true;
    let mut transcript = prover_transcript::<Keccak>(&protocol_tag(SESSION), b"");
    assert!(prove_sparse(&layout, &[], &witness, &mut transcript).is_err());

    let (witness, layout, _) = fixture(&[(MOpcode::REM, 3)]);
    for changed in 0..2 {
        let mut decoder = inputs(&witness, &layout);
        decoder[changed].value += F128::one();
        let mut transcript = prover_transcript::<Keccak>(&protocol_tag(SESSION), b"");
        bind_inputs(&decoder, &mut transcript);
        assert!(prove_sparse(&layout, &decoder, &witness, &mut transcript).is_err());
    }
}

#[test]
fn altered_terminal_comparison_or_decoder_values_are_rejected() {
    for classes in [vec![(MOpcode::DIV, 3)], vec![(MOpcode::REM, 3)]] {
        let (witness, layout, _) = fixture(&classes);
        let decoder = inputs(&witness, &layout);
        let tag = protocol_tag(SESSION);
        let mut prover = prover_transcript::<Keccak>(&tag, b"");
        bind_inputs(&decoder, &mut prover);
        let (proof, _) = prove_sparse(&layout, &decoder, &witness, &mut prover).unwrap();
        let narg = prover.narg_string().to_vec();
        for coordinate in 0..proof.endpoints[0].values().len() {
            let mut changed = proof.clone();
            match &mut changed.endpoints[0] {
                EndpointValues::Comparison(values) => values[coordinate] += F128::one(),
                EndpointValues::SignedComparison(values) => values[coordinate] += F128::one(),
                EndpointValues::Decoder(values) => values[coordinate] += F128::one(),
            }
            let mut verifier = verifier_transcript::<Keccak>(&tag, b"", &narg);
            bind_inputs(&decoder, &mut verifier);
            assert!(verify_sparse(&layout, &decoder, &changed, &mut verifier).is_err());
        }
    }
}

#[test]
fn sign_extension_mismatch_is_a_false_early_gather_claim() {
    let (mut witness, layout, _) = fixture(&[(MOpcode::MULW, 3)]);
    witness.records[MOpcode::MULW as usize][0].rd ^= 1 << 55;
    let tag = protocol_tag(SESSION);
    let mut prover = prover_transcript::<Keccak>(&tag, b"");
    let (proof, endpoints) = prove_sparse(&layout, &[], &witness, &mut prover).unwrap();
    assert!(!endpoints_hold(&endpoints, &witness, &layout));
    let narg = prover.narg_string().to_vec();
    let mut verifier = verifier_transcript::<Keccak>(&tag, b"", &narg);
    let _ = verify_sparse(&layout, &[], &proof, &mut verifier).unwrap();
    verifier.check_eof().unwrap();
}

#[test]
fn advice_endpoints_ignore_inactive_storage_and_uncommitted_word_high_bits() {
    let (witness, layout, _) = fixture(&[(MOpcode::DIVUW, 3), (MOpcode::REMW, 5)]);
    let (_, endpoints) = round_trip(&witness, &layout, &inputs(&witness, &layout));
    assert_ne!(endpoints.advice.len(), 0);
    for endpoint in endpoints.advice {
        let AdviceKind::M(opcode) = endpoint.kind else {
            panic!("expected M advice endpoint");
        };
        let (_, block) = layout.m_blocks().find(|&(op, _)| op == opcode).unwrap();
        let live = &witness.records[opcode as usize];
        let expected = weighted(&endpoint.omega, live, block.log_capacity, |record| {
            record.advice
        });
        let mut raw = live.clone();
        raw.resize(1usize << block.log_capacity, opcode.dummy());
        for (index, record) in raw.iter_mut().enumerate() {
            record.advice |= 0xa5a5_5a5a_0000_0000;
            if index >= live.len() {
                record.advice = (index as u64 + 11).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
        }
        assert_eq!(
            weighted(&endpoint.omega, &raw, block.log_capacity, |record| record
                .advice),
            expected
        );
        for index in 0..raw.len() {
            for bit in 32..64 {
                assert_eq!(
                    endpoint
                        .omega
                        .evaluate(&boolean(index, block.log_capacity), &boolean(bit, 6))
                        .unwrap(),
                    F128::zero()
                );
            }
        }
    }
}

#[test]
fn malformed_sparse_endpoint_and_round_shapes_are_rejected() {
    let (witness, layout, _) = fixture(&[(MOpcode::DIVUW, 3), (MOpcode::REMW, 5)]);
    let decoder = inputs(&witness, &layout);
    let tag = protocol_tag(SESSION);
    let mut prover = prover_transcript::<Keccak>(&tag, b"");
    bind_inputs(&decoder, &mut prover);
    let (proof, _) = prove_sparse(&layout, &decoder, &witness, &mut prover).unwrap();
    let narg = prover.narg_string().to_vec();
    let rejected = |changed: &SparseRecording| {
        let mut verifier =
            ScriptedTranscript::<_, F128>::new(verifier_transcript::<Keccak>(&tag, b"", &narg));
        bind_inputs(&decoder, &mut verifier);
        assert!(verify_sparse(&layout, &decoder, changed, &mut verifier).is_err());
    };
    let mut changed = proof.clone();
    let _ = changed.endpoints.pop();
    rejected(&changed);
    let mut changed = proof.clone();
    let comparison = changed
        .endpoints
        .iter_mut()
        .find(|values| matches!(values, EndpointValues::Comparison(_)))
        .unwrap();
    *comparison = EndpointValues::Decoder([F128::zero(); 3]);
    rejected(&changed);
    let mut changed = proof.clone();
    let rounds = &mut changed.rounds;
    let _ = rounds.round_polynomials.pop();
    rejected(&changed);
    let mut changed = proof.clone();
    let rounds = &mut changed.rounds;
    let coefficients = rounds.round_polynomials[0].coeffs_except_linear_term();
    let mut wider = coefficients.to_vec();
    wider.push(F128::one());
    rounds.round_polynomials[0] = CompressedPoly::new(wider);
    rejected(&changed);
    let mut changed = proof.clone();
    let rounds = &mut changed.rounds;
    rounds.round_polynomials[0] = CompressedPoly::new(Vec::new());
    rejected(&changed);
    let mut changed = proof.clone();
    let rounds = &mut changed.rounds;
    rounds.round_polynomials[0] = CompressedPoly::new(vec![F128::one()]);
    rejected(&changed);
    let mut changed = proof.clone();
    let rounds = &mut changed.rounds;
    assert!(rounds.pow_nonces.pop().is_some());
    rejected(&changed);
    let mut changed = proof.clone();
    let rounds = &mut changed.rounds;
    rounds.pow_nonces.push(0);
    rejected(&changed);
    let mut changed = proof.clone();
    changed.rounds = Default::default();
    rejected(&changed);
    let mut changed = proof.clone();
    assert!(changed.prologue_nonce.take().is_some());
    rejected(&changed);
}

#[test]
fn sparse_zero_loss_rejects_a_setup_nonce_before_absorption() {
    let (_, layout, placement) = fixture(&[(MOpcode::MUL, 1)]);
    assert!(placement.is_none());
    let proof = SparseRecording {
        prologue_nonce: Some(0),
        rounds: Default::default(),
        endpoints: Vec::new(),
    };
    let tag = protocol_tag(SESSION);
    let mut transcript =
        ScriptedTranscript::<_, F128>::new(verifier_transcript::<Keccak>(&tag, b"", &[]));
    let before = transcript.events().to_vec();
    assert!(verify_sparse(&layout, &[], &proof, &mut transcript).is_err());
    assert_eq!(transcript.events(), before);
}

fn piece_value(piece: &Piece, witness: &Witness, layout: &IntegerLayout) -> F128 {
    let (opcode, source) = match piece.class {
        PieceClass::Native { opcode, source } => (opcode, Some(source)),
        PieceClass::Advice(opcode) | PieceClass::Quotient(opcode) | PieceClass::Gap(opcode) => {
            (opcode, None)
        }
        PieceClass::BigintAdvice { .. } | PieceClass::BigintNative { .. } => {
            panic!("M fixture has no bigint advice")
        }
        PieceClass::Auxiliary(_) => panic!("fixture has no auxiliary table"),
    };
    let (_, block) = layout.m_blocks().find(|&(op, _)| op == opcode).unwrap();
    let PieceWeight::Original(omega) = &piece.weight else {
        panic!("original piece required");
    };
    weighted(
        omega,
        &witness.records[opcode as usize],
        block.log_capacity,
        |record| match piece.class {
            PieceClass::Native { .. } => self::source(record, source.unwrap()),
            PieceClass::Advice(_) => record.advice,
            PieceClass::Quotient(_) => packed(record, opcode, true),
            PieceClass::Gap(_) => packed(record, opcode, false),
            PieceClass::BigintAdvice { .. } | PieceClass::BigintNative { .. } => {
                panic!("M fixture has no bigint advice")
            }
            PieceClass::Auxiliary(_) => panic!("fixture has no auxiliary table"),
        },
    )
}

fn compiled(witness: &Witness, layout: &IntegerLayout) -> (CompiledLeaves, Vec<F128>) {
    let levels = Levels::checked(
        layout.log_bits() as u8,
        &[layout.log_bits().min(8) as u8],
        &BitzVersion::DEFAULT,
    )
    .unwrap();
    let term = TensorTerm {
        table: 0,
        rows: (0..64).map(|index| element(index + 5)).collect(),
        columns: (6..layout.log_bits())
            .map(|index| element(index + 73))
            .collect(),
    };
    let columns = equality_table(&term.columns).unwrap();
    let mut value = F128::zero();
    for rectangle in layout.rectangles() {
        let block = layout.blocks()[rectangle.block];
        let opcode = block.opcode().unwrap();
        let first = layout.rank_start(rectangle.block) as usize;
        for index in 0..1usize << block.log_capacity {
            let record = witness.records[opcode as usize]
                .get(first + index)
                .copied()
                .unwrap_or_else(|| opcode.dummy());
            for view in opcode.class().views() {
                let word = view.kind.value(opcode.width(), &record);
                for bit in 0..view.kind.width(opcode.width()) {
                    let logical = view.offset + bit;
                    if logical >= rectangle.first_bit
                        && logical - rectangle.first_bit < 1 << rectangle.log_width
                        && word >> bit & 1 != 0
                    {
                        let at = rectangle.offset as usize
                            + (index << rectangle.log_width)
                            + (logical - rectangle.first_bit) as usize;
                        value += term.rows[at % 64] * columns[at / 64];
                    }
                }
            }
        }
    }
    let compiled = compile(
        layout,
        &levels,
        &[BitClaim {
            kind: ClaimKind::Parity,
            level: 0,
            terms: vec![term],
            value,
        }],
    )
    .unwrap();
    let splits = compiled
        .claims()
        .iter()
        .filter(|claim| claim.pieces().len() > 1)
        .flat_map(|claim| {
            claim
                .pieces()
                .iter()
                .map(|piece| piece_value(piece, witness, layout))
        })
        .collect();
    (compiled, splits)
}

#[test]
fn split_values_are_bound_before_decoder_coefficients_are_drawn() {
    let (witness, layout, _) = fixture(&[(MOpcode::REM, 3)]);
    let (compiled, splits) = compiled(&witness, &layout);
    let tag = protocol_tag(SESSION);
    let mut prover = prover_transcript::<Keccak>(&tag, b"");
    let bound = compiled.clone().bind(&splits, &mut prover).unwrap();
    let mut proof = None;
    let normalized = bound
        .normalize(|decoder| {
            let (sent, endpoints) = prove_sparse(&layout, decoder, &witness, &mut prover)
                .map_err(|_| LeavesError::Primitive)?;
            proof = Some(sent);
            Ok(endpoints)
        })
        .unwrap();
    let narg = prover.narg_string().to_vec();
    let mut verifier = verifier_transcript::<Keccak>(&tag, b"", &narg);
    let verified = compiled
        .clone()
        .bind(&splits, &mut verifier)
        .unwrap()
        .normalize(|decoder| {
            verify_sparse(&layout, decoder, proof.as_ref().unwrap(), &mut verifier)
                .map_err(|_| LeavesError::Primitive)
        })
        .unwrap();
    verifier.check_eof().unwrap();
    assert_eq!(verified, normalized);

    let pieces = compiled.claims()[0].pieces();
    let q = pieces
        .iter()
        .position(|p| matches!(p.class, PieceClass::Quotient(_)))
        .unwrap();
    let g = pieces
        .iter()
        .position(|p| matches!(p.class, PieceClass::Gap(_)))
        .unwrap();
    let mut changed = splits.clone();
    changed[q] += F128::one();
    changed[g] += F128::one();
    let mut transcript = prover_transcript::<Keccak>(&tag, b"");
    let bound = compiled.clone().bind(&changed, &mut transcript).unwrap();
    assert!(bound
        .normalize(|decoder| {
            prove_sparse(&layout, decoder, &witness, &mut transcript)
                .map(|(_, endpoints)| endpoints)
                .map_err(|_| LeavesError::Primitive)
        })
        .is_err());

    changed[g] += F128::one();
    let mut transcript = prover_transcript::<Keccak>(&tag, b"");
    assert!(compiled.bind(&changed, &mut transcript).is_err());
}
