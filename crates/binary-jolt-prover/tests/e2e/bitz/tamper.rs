//! Mutations of complete integer proofs, and the relation that rejects each one.
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_prover::test_programs::asm;
use binary_jolt_transcript::{schedule::Item, RegrindingTranscript};
use binary_jolt_verifier::{
    admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError},
    bitz::{
        auxiliary::{self, AuxSource},
        bigint::BigintHeader,
        bridge::certificate::PointerCertificate,
        exponent::{self, BitzError, PublicInput},
        front::FrontError,
        leaves::{self, CompiledLeaves, LeavesError, PieceClass},
        piop::PiopError,
        placement::commit_preamble,
        plan::{BitzVersion, PrimeSource},
        prime::{self, PrimeError},
    },
    commitment::{BitsCommitmentScheme, BitsGeometry},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::GrindBits,
    hash_suite::HashSuite,
    program::ProgramMode,
    proof::write_header,
    statement::CheckedInputs,
    transcript::{
        with_recorded_absorb_override, BinaryJoltVerifierTranscript, RecordedTranscript,
        SessionTranscript,
    },
    verifier::{replay_bytes, ByteAdmission, Single, VerifyRequest},
    whir::{error::WhirError, WhirBits},
};
use jolt_field::F128;
use jolt_verifier::VerifierError;
use rayon::ThreadPoolBuilder;

use super::{
    support::{
        checked,
        guest::{self, instruction, multilevel},
        header, integer, outputs, recorded, replay, roundtrip, selected, site, Prepared, MODES,
        RV64IM,
    },
    tamper_matrix::{change_original_opening, Subject, Tamper},
};

type Error = BinaryJoltVerifierError;
/// Recognizes the relation that must reject a mutation.
type Relation = fn(&Error) -> bool;

const MIXED: &[(MOpcode, usize)] = &[(MOpcode::MUL, 3), (MOpcode::DIV, 3), (MOpcode::REM, 3)];

fn prepare(population: &[(MOpcode, usize)], lhs: i32, mode: ProgramMode) -> Prepared {
    let mut words = guest::operands(lhs, 3);
    for &(opcode, count) in population {
        words.extend(std::iter::repeat_n(instruction(opcode, 10), count));
    }
    words.push(asm::jolt_success());
    guest::prepare(&words, RV64IM, mode)
}

fn weight(log: &[Item], checked: &CheckedInputs<'_, WhirBits>) -> usize {
    let plan = checked.prepared_integer().unwrap();
    outputs(log, "router.cycles")
        .rev()
        .nth(plan.read_plan().len() + plan.record_draws() - 2)
        .unwrap()
}

fn split_values(bytes: &[u8], log: &[Item]) -> Vec<F128> {
    let splits = log.iter().find(|item| item.label == "bitz.splits").unwrap();
    let (cells, tail) = bytes[splits.range.clone()].as_chunks::<16>();
    assert_eq!(tail.len(), 0);
    cells
        .iter()
        .map(|&bytes| F128::from_raw(u128::from_le_bytes(bytes)))
        .collect()
}

/// Batch `name` rejects in its sum-check: a round failure or its terminal mismatch.
fn batch(error: &Error, name: &str) -> bool {
    matches!(error, Error::Batch { batch, source } if *batch == name && match source.as_ref() {
        Error::Verifier(VerifierError::StageClaimSumcheckFailed { .. }) => true,
        Error::TerminalMismatch { batch } => *batch == name,
        _ => false,
    })
}

fn opening(error: &Error) -> bool {
    matches!(error, Error::Opening(source) if matches!(source.downcast_ref::<WhirError>(), Some(WhirError::MerkleAuthentication { level: 0 })))
}

fn assert_failure(label: &str, error: Error, expected: impl FnOnce(&Error) -> bool) {
    assert!(expected(&error), "{label}: {error:?}");
}

fn rejects(prepared: &Prepared, proof: &[u8], label: &str, expected: impl FnOnce(&Error) -> bool) {
    assert_failure(label, integer(prepared, proof).unwrap_err(), expected);
}

fn flipped(proof: &[u8], at: usize) -> Vec<u8> {
    let mut changed = proof.to_vec();
    changed[at] ^= 1;
    changed
}

/// The exponent field passes every grind once the nonces are fresh, and fails its layer product.
fn rejects_exponent_field(prepared: &Prepared, native: &[u8], log: &[Item], label: &str) {
    let changed = flipped(native, site(log, label));
    let error = replay::<RegrindingTranscript>(prepared, &changed)
        .err()
        .unwrap();
    assert_failure(label, error, |error| {
        matches!(
            error,
            Error::Integer(FrontError::Exponent(BitzError::LayerProduct { layer: 0 }))
        )
    });
}

/// Replays `native` against another program's preprocessing.
fn rejects_preprocessing(
    prepared: &Prepared,
    foreign: &Prepared,
    native: &[u8],
    label: &str,
    expected: impl FnOnce(&Error) -> bool,
) {
    let replayed = replay_bytes::<BinaryJoltVerifierTranscript<'static>, _>(VerifyRequest::bytes(
        foreign.preprocessing.verifier(),
        &prepared.statement,
        native,
        ByteAdmission::Integer,
        Single::default(),
    ));
    assert_failure(label, replayed.err().unwrap(), expected);
}

#[test]
fn integer_and_original_opening_mutations_fail_their_relations() {
    for mode in MODES {
        let prepared = prepare(MIXED, -21, mode);
        let (native, log) = roundtrip(&prepared);
        let descriptor = checked(&prepared, &native);
        let plan = selected(&prepared, &native).unwrap();
        let _ = replay::<RegrindingTranscript>(&prepared, &native).unwrap();
        assert_eq!(plan.schedule.levels.len(), 1);
        assert!(!log.iter().any(|item| item.label == "bitz.roots"));
        rejects_exponent_field(&prepared, &native, &log, "bitz.children");

        if let PrimeSource::Sampled {
            projection_grind, ..
        } = plan.schedule.prime
        {
            if let Some(bits) = GrindBits::new(u32::from(projection_grind)) {
                let mut changed = native.clone();
                let offset = site(&log, "integer.prime");
                changed[offset..offset + 8].copy_from_slice(&bits.nonce_bound().to_le_bytes());
                rejects(
                    &prepared,
                    &changed,
                    "prime nonce bound",
                    |error| matches!(error, Error::Wire { at, error: ProofDecodeError::ProofShape } if *at == offset),
                );
            }
        }
        if !log.iter().any(|item| item.label == "integer.prime") {
            let mut changed = native.clone();
            let piop = |item: &&Item| item.label.starts_with("integer.piop");
            let offset = log.iter().find(piop).unwrap().range.start;
            drop(changed.splice(offset..offset, [0; 8]));
            assert!(integer(&prepared, &changed).is_err());
        }
        let round = site(&log, "integer.piop.round");
        let mut changed = native.clone();
        changed[round..round + 16].fill(0xff);
        rejects(
            &prepared,
            &changed,
            "noncanonical Fq round",
            |error| matches!(error, Error::Wire { at, error: ProofDecodeError::ProofShape } if *at == round),
        );

        let placement = descriptor.families().integer_placement().unwrap();
        let reads = PointerCertificate::planned_read_count(placement);
        let digits = placement.pointer().unwrap().widths().len();
        let last = |label| outputs(&log, label).next_back().unwrap();
        let pointer = |index: usize| {
            let mut outputs = outputs(&log, "memory.bytecode").rev();
            outputs.nth(reads - index - 1).unwrap()
        };
        let outer: Relation = |error| batch(error, "spartan.outer");
        let cycles: Relation = |error| batch(error, "router.cycles");
        let bytecode: Relation = |error| batch(error, "memory.bytecode");
        let flips: [(&str, usize, Relation); 9] = [
            ("Fq round coefficient", round, |error| {
                matches!(
                    error,
                    Error::Integer(FrontError::Piop(PiopError::OuterSumcheck))
                )
            }),
            ("split sum", site(&log, "bitz.splits"), |error| {
                matches!(
                    error,
                    Error::Integer(FrontError::Leaves(LeavesError::SplitSum { claim: 0 }))
                )
            }),
            ("hosted comparison endpoint", last("spartan.outer"), outer),
            ("pushed native weight", weight(&log, &descriptor), cycles),
            ("native source read", last("router.cycles"), cycles),
            (
                "coverage contribution",
                site(&log, "integer.coverage"),
                |error| {
                    matches!(error, Error::Verifier(VerifierError::StageClaimSumcheckFailed { stage, reason })
                        if stage == "router.cycles" && reason == "advice coverage disagrees with Advice(r_3)")
                },
            ),
            ("direct pointer", pointer(0), bytecode),
            ("mirrored pointer", pointer(digits), bytecode),
            ("pointer padding", pointer(reads - 1), bytecode),
        ];
        for (label, at, expected) in flips {
            rejects(&prepared, &flipped(&native, at), label, expected);
        }
        for static_source in [false, true] {
            if static_source && mode == ProgramMode::Public {
                continue;
            }
            let mut changed = native.clone();
            assert!(change_original_opening(
                &mut changed,
                &log,
                static_source,
                &descriptor
            ));
            rejects(&prepared, &changed, "original root opening", opening);
        }

        let foreign = prepare(MIXED, -22, mode);
        rejects_preprocessing(&prepared, &foreign, &native, "foreign program", |error| {
            matches!(
                error,
                Error::Integer(FrontError::Prime(PrimeError::GrindFailed))
            )
        });
        let other = match mode {
            ProgramMode::Public => ProgramMode::Committed,
            ProgramMode::Committed => ProgramMode::Public,
        };
        let foreign = prepare(MIXED, -21, other);
        rejects_preprocessing(&prepared, &foreign, &native, "program mode", |error| {
            matches!(
                error,
                Error::ProofDecode(ProofDecodeError::Descriptor(DomainError::Context(
                    "header registration"
                )))
            )
        });
        if mode == ProgramMode::Public {
            let mut changed = native.clone();
            let start = weight(&log, &descriptor);
            drop(changed.drain(start..start + 16));
            rejects(&prepared, &changed, "missing coverage weight", cycles);
        }
    }
}

// keep: (e) the public opening authenticates the trace before auxiliary claims
#[test]
fn root_sample_and_split_tampering_public() {
    check_tamper_matrix(ProgramMode::Public);
}

// keep: (e) committed proofs also exercise the static leaf and pinned verifier
#[test]
fn root_sample_and_split_tampering_committed() {
    check_tamper_matrix(ProgramMode::Committed);
}

fn check_tamper_matrix(mode: ProgramMode) {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        let prepared = multilevel(mode);
        let (native, log) = roundtrip(&prepared);
        let plan = selected(&prepared, &native).unwrap();
        assert!(plan.schedule.levels.len() > 1);
        rejects_exponent_field(&prepared, &native, &log, "bitz.roots");
        let subject = Subject::new(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            native,
            log,
        );
        for case in Tamper::ALL {
            let present = case != Tamper::StaticLeaf || mode == ProgramMode::Committed;
            assert_eq!(subject.check(case), present, "{mode:?} {case:?}");
        }
    });
}

/// This fixture isolates F128 closing relations; it does not test ordinary
/// Fiat–Shamir security. Fq draws/absorptions bypass RecordedTranscript's log
/// and absorb hooks and run on the same native state on both sides. No state
/// is reconstructed from that incomplete log. Native send/grind implementations
/// also bypass the override; nonce messages keep their bytes.
fn fixed_absorptions<R>(run: impl FnOnce() -> R) -> R {
    with_recorded_absorb_override(
        |bytes| {
            if bytes.len() != 8 {
                bytes.fill(0);
            }
        },
        run,
    )
}

fn controlled(prepared: &Prepared, native: &[u8]) -> Result<RecordedTranscript, Error> {
    replay(prepared, native)
}

fn compiled(
    prepared: &Prepared,
    native: &[u8],
    log: &[Item],
) -> (CompiledLeaves, RecordedTranscript) {
    let checked = checked(prepared, native);
    let integer = checked.prepared_integer().unwrap();
    let plan = integer.plan().unwrap();
    let layout = integer.layout().unwrap();
    let header = header(prepared, native);
    let mut stream = header.stream();
    let geometry = BitsGeometry {
        log_rows: checked.families().placement().log_rows(),
    };
    let commitment = WhirBits::read_stream_commitment(
        &mut stream,
        geometry,
        checked.trace_opening(),
        header.parameter_set(),
    )
    .unwrap();
    let mut transcript =
        commit_preamble::<WhirBits, RecordedTranscript>(&checked, header.parameter_set()).unwrap();
    let _ = WhirBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        geometry,
        checked.trace_opening(),
        &commitment,
        &mut transcript,
    )
    .unwrap();
    let modulus = prime::verify(
        &mut transcript,
        plan.schedule.prime,
        &BitzVersion::DEFAULT.sampler,
        stream
            .nonce(GrindBits::new(integer.prime_nonce_bits().unwrap()))
            .unwrap(),
    )
    .unwrap();
    let compiled = modulus
        .with_lease(|fq| {
            let query = transcript
                .integer_query_stream(&fq, layout, &mut stream)
                .unwrap();
            let tensor = leaves::query_tensor(&fq, layout, &query).unwrap();
            let source = AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref()).unwrap();
            assert!(source.is_none());
            let _ = auxiliary::commit_session(source, None, &mut transcript).unwrap();
            let partials = stream
                .raw_u128(
                    log.iter()
                        .filter(|item| item.label == "bitz.partial")
                        .count(),
                )
                .unwrap();
            let exponent = &native[stream.position()..site(log, "bitz.splits")];
            let claims = exponent::verify(
                &PublicInput {
                    prime: fq,
                    tensor: &tensor.tensor,
                    target: tensor.target,
                    levels: &plan.schedule.levels,
                },
                &partials,
                exponent,
                &mut transcript,
            )
            .unwrap();
            leaves::combine(layout, &plan.schedule.levels, &claims, &mut transcript).unwrap()
        })
        .unwrap();
    (compiled, transcript)
}

#[test]
fn controlled_transcript_rejects_aggregate_preserving_split_and_authenticated_source_mutations() {
    fixed_absorptions(|| {
        for mode in MODES {
            let prepared = prepare(&[(MOpcode::MUL, 3)], -21, mode);
            let (native, log, _) = recorded(&prepared);
            let _ = controlled(&prepared, &native).unwrap();
            let (compiled, mut prelude) = compiled(&prepared, &native, &log);
            let first = &compiled.claims()[0];
            let native_piece = first
                .pieces()
                .iter()
                .position(|piece| matches!(piece.class, PieceClass::Native { .. }))
                .unwrap();
            let advice_piece = first
                .pieces()
                .iter()
                .position(|piece| matches!(piece.class, PieceClass::Advice(_)))
                .unwrap();
            assert!(first.split_count() > 1 && native_piece != advice_piece);
            let mut changed = native.clone();
            let mut splits = split_values(&native, &log);
            let before = splits[..first.split_count()].iter().copied().sum::<F128>();
            splits[native_piece] += F128::from_raw(1);
            splits[advice_piece] += F128::from_raw(1);
            assert_eq!(before, splits[..first.split_count()].iter().copied().sum());
            let _ = compiled.clone().bind(&splits, &mut prelude).unwrap();
            for index in [native_piece, advice_piece] {
                changed[site(&log, "bitz.splits") + 16 * index] ^= 1;
            }
            assert_eq!(split_values(&changed, &log), splits);
            assert_failure(
                "aggregate-preserving native/advice split",
                controlled(&prepared, &changed).err().unwrap(),
                |error| batch(error, "router.cycles"),
            );
            let changed = flipped(&native, weight(&log, &checked(&prepared, &native)));
            assert_failure(
                "controlled native source weight",
                controlled(&prepared, &changed).err().unwrap(),
                |error| batch(error, "router.cycles"),
            );
        }
    });
}

#[test]
fn controlled_advice_only_splits_reach_original_root_closure() {
    fixed_absorptions(|| {
        for mode in MODES {
            let prepared = prepare(&[(MOpcode::MUL, 3), (MOpcode::DIV, 3)], -21, mode);
            let (native, log, _) = recorded(&prepared);
            let _ = controlled(&prepared, &native).unwrap();
            let (leaves, mut honest_transcript) = compiled(&prepared, &native, &log);
            let mut offset = 0;
            let pair = leaves
                .claims()
                .iter()
                .find_map(|claim| {
                    let start = offset;
                    offset += claim.split_count();
                    if claim.split_count() == 0 {
                        return None;
                    }
                    let advice: Vec<_> = claim
                        .pieces()
                        .iter()
                        .enumerate()
                        .filter_map(|(index, piece)| {
                            matches!(piece.class, PieceClass::Advice(_)).then_some(start + index)
                        })
                        .collect();
                    (advice.len() >= 2).then(|| [advice[0], advice[1]])
                })
                .unwrap();
            let honest = leaves
                .clone()
                .bind(&split_values(&native, &log), &mut honest_transcript)
                .unwrap();
            let mut changed = native.clone();
            let mut splits = split_values(&native, &log);
            for index in pair {
                splits[index] += F128::from_raw(1);
                changed[site(&log, "bitz.splits") + 16 * index] ^= 1;
            }
            let (_, mut changed_transcript) = compiled(&prepared, &native, &log);
            assert_eq!(split_values(&changed, &log), splits);
            let changed_bound = leaves.bind(&splits, &mut changed_transcript).unwrap();
            let mut advice_changes = 0;
            for (before, after) in honest.pieces().iter().zip(changed_bound.pieces()) {
                assert_eq!(before.piece, after.piece);
                if matches!(before.piece.class, PieceClass::Advice(_)) {
                    advice_changes += usize::from(before.value != after.value);
                } else {
                    assert_eq!(before, after);
                }
            }
            assert_eq!(advice_changes, 2);
            assert_failure(
                "isolated advice closing relation",
                controlled(&prepared, &changed).err().unwrap(),
                |error| matches!(error, Error::Batch { batch: "reduce.cycles", source } if matches!(source.as_ref(), Error::TerminalMismatch { batch: "reduce.cycles" })),
            );
        }
    });
}

/// `body` behind the header of a proof that declares `counts`.
fn with_header(
    checked: &CheckedInputs<'_, WhirBits>,
    counts: &BigintHeader,
    body: &[u8],
) -> Vec<u8> {
    let mut proof = Vec::new();
    write_header(checked, None, counts, |_, _, bytes| {
        proof.extend_from_slice(bytes);
    })
    .unwrap();
    proof.extend_from_slice(body);
    proof
}

#[test]
fn integer_counts_suppression_and_empty_coverage_remain_bound() {
    for mode in MODES {
        let prepared = prepare(&[(MOpcode::MUL, 3)], -21, mode);
        let (native, log) = roundtrip(&prepared);
        let descriptor = checked(&prepared, &native);
        let header = header(&prepared, &native);
        let body = header.body_offset();
        let mut counts = *header.counts().unwrap();
        counts.integer_counts[MOpcode::MUL as usize] = 0;
        counts.integer_counts[MOpcode::MULH as usize] = 3;
        let changed = with_header(&descriptor, &counts, &native[body..]);
        rejects(&prepared, &changed, "opcode count relabel", |error| {
            matches!(
                error,
                Error::Integer(FrontError::Prime(PrimeError::GrindFailed))
            )
        });
        let mut changed = native.clone();
        for entry in log.iter().rev().filter(|item| {
            item.label.starts_with("bitz.")
                || item.label.starts_with("integer.piop")
                || item.label == "integer.prime"
        }) {
            drop(changed.drain(entry.range.clone()));
        }
        assert!(integer(&prepared, &changed).is_err());

        // A prover that claims no records also drops every integer claim from the native batches.
        let plan = descriptor.prepared_integer().unwrap();
        let placement = descriptor.families().integer_placement().unwrap();
        let mut omitted = vec![site(&log, "integer.coverage"), weight(&log, &descriptor)];
        omitted.extend(
            outputs(&log, "router.cycles")
                .rev()
                .take(plan.read_plan().len() + plan.record_draws() - 1),
        );
        omitted.extend(
            outputs(&log, "memory.bytecode")
                .rev()
                .take(PointerCertificate::planned_read_count(placement)),
        );
        let exit = |item: &&Item| item.label == "router.slots" && item.kind == "exit";
        omitted.push(log.iter().find(exit).unwrap().range.start);
        let kept = log.iter().filter(|item| {
            item.range.start >= body
                && !item.label.starts_with("integer.")
                && !item.label.starts_with("bitz.")
                && !omitted.contains(&item.range.start)
        });
        let kept: Vec<u8> = kept
            .flat_map(|item| native[item.range.clone()].iter().copied())
            .collect();
        counts.integer_counts.fill(0);
        assert!(integer(&prepared, &with_header(&descriptor, &counts, &kept)).is_err());

        let empty = prepare(&[], -21, mode);
        let (mut native, _) = roundtrip(&empty);
        assert_eq!(native.remove(REGISTERED_PREFIX_BYTES + 2), 0);
        assert!(integer(&empty, &native).is_err());
    }
}
