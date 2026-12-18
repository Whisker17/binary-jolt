#[path = "replay_json.rs"]
mod replay_json;
use super::*;
use binary_jolt_verifier::transcript::with_recorded_statement;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use hex::encode as hex;
use support::program_scheme::program_fixture_under_with_scheme;

use binary_jolt_arith::Configuration;
use binary_jolt_prover::{
    plane::BinaryJoltWitness,
    prover::mutant::{prove_mutant_recorded, rejection_name, Change},
};
use binary_jolt_verifier::test_utils::dump::{decoded_work, verify_dump, Dump, Key, Site, Value};
use binary_jolt_verifier::test_utils::rejection::{inventory, Coverage, BATCHES};
use binary_jolt_verifier::{
    grinding::{FrontEndSite, GrindBits, PhaseSite},
    statement::CheckedInputs,
    whir::{
        error::WhirPhase,
        params::{OpeningSite, Schedule, TraceOpening},
        WhirBits,
    },
};
use std::{cell::RefCell, collections::BTreeSet};

#[derive(Default)]
struct Observed(RefCell<BTreeSet<String>>);

impl Observed {
    fn record(&self, err: &BinaryJoltVerifierError) -> String {
        let name = rejection_name(err);
        let _ = self.0.borrow_mut().insert(name.clone());
        name
    }

    fn check(self, fixture: Coverage) {
        let mut expected = BTreeSet::new();
        let actual = self.0.into_inner();
        for (name, coverage) in inventory() {
            if let Coverage::Exempt(reason) = coverage {
                assert!(
                    !reason.is_empty() && !actual.contains(&name),
                    "{name}: {reason}"
                );
            } else if coverage == fixture {
                assert!(expected.insert(name));
            }
        }
        // Both commitment schemes exercise the first native grind.
        if fixture == Coverage::Batches {
            assert!(expected.insert("spartan.outer.pow.0".into()));
        }
        assert_eq!(actual, expected);
    }
}

fn rejection_prefix<'a>(reference: &'a Dump, name: &str) -> &'a [(Key, Value)] {
    // The first omitted key belongs to the step after the failing check.
    let next = match name {
        "open.whir.closing.identity"
        | "open.transparent.digest"
        | "open.transparent.evaluation" => {
            return reference;
        }
        "memory.bytecode.halt" => key("memory.bytecode", "draw"),
        "open.whir.final.code" => key("open", "whir.closing.round"),
        "open.whir.level.0.authentication" => key("open", "whir.folded"),
        "open.whir.level.1.authentication" => Key {
            index: 1,
            ..key("open", "whir.folded")
        },
        _ => {
            let batch = name.strip_suffix(".terminal").unwrap();
            let stage = BATCHES.into_iter().find(|&s| s == batch).unwrap();
            key(stage, "claimed")
        }
    };
    let end = reference.iter().position(|(k, _)| *k == next).unwrap();
    &reference[..end]
}

fn offsets(items: &[Item]) -> impl Iterator<Item = usize> + '_ {
    items
        .iter()
        .filter(|i| i.kind == "nonce")
        .map(|i| i.range.start)
}

fn check_recording<S: BitsCommitmentProver>(
    checked: &CheckedInputs<'_, S>,
    proof: &[u8],
    dump: &Dump,
    tape: &RecordedTranscript,
    items: &[Item],
    rejection: Option<(&Dump, &str)>,
) {
    let (reference, complete) = match rejection {
        Some((reference, name)) => {
            let expected = rejection_prefix(reference, name);
            assert_eq!(dump.len(), expected.len(), "{name}");
            let mut positions = None;
            for ((key, value), (want, kind)) in dump.iter().zip(expected) {
                assert_eq!(key, want, "{name}");
                match (value, kind) {
                    (Value::Positions(indices), Value::Positions(_)) => {
                        positions = Some((key.index, indices.len()));
                    }
                    (Value::Fields(actual), Value::Fields(expected)) => {
                        if key.name == "whir.folded" {
                            assert_eq!(positions.take(), Some((key.index, actual.len())));
                        } else {
                            assert_eq!(actual.len(), expected.len(), "{key:?}");
                        }
                    }
                    _ => assert_eq!(
                        std::mem::discriminant(value),
                        std::mem::discriminant(kind),
                        "{key:?}"
                    ),
                }
            }
            (reference, expected.len() == reference.len())
        }
        None => (dump, true),
    };
    let scheduled = decoded_work(checked, proof, offsets(items)).unwrap();
    assert_eq!(scheduled.len(), tape.grinds().len());
    // A change can alter the answers and hints, but not the schedule.
    let mut event = 0;
    let mut sites = reference.iter().filter_map(|(key, value)| match value {
        Value::Work { bits, .. } => Some((key, event, *bits)),
        Value::Absorb { .. } | Value::Squeeze(_) | Value::Challenges(_) => {
            event += 1;
            None
        }
        _ => None,
    });
    for (expected, actual) in scheduled.iter().zip(tape.grinds()) {
        let (key, at, bits) = sites.next().unwrap();
        assert_eq!(
            (actual.event, actual.bits),
            (at, bits),
            "{key:?} {:?}",
            expected.site
        );
        assert_eq!(
            (expected.bits, expected.nonce),
            (actual.bits, actual.nonce),
            "{:?}",
            expected.site
        );
        tape.inner_at(actual.event)
            .check_public_grind(expected.bits, expected.nonce)
            .unwrap();
    }
    assert!(sites.next().is_none());
    let mut work = Vec::new();
    let mut events = Vec::new();
    for (_, value) in dump {
        match value {
            Value::Work { bits, nonce } => work.push((events.len(), *bits, *nonce)),
            Value::Absorb { bytes, .. } => events.push(Event::Absorb(bytes.clone())),
            Value::Challenges(values) => events.push(Event::Challenges(values.clone())),
            Value::Squeeze(bytes) => events.push(Event::Squeeze(bytes.len())),
            _ => {}
        }
    }
    let end = events.len();
    assert!(end <= tape.events().len());
    for (i, (a, b)) in events.iter().zip(tape.events()).enumerate() {
        assert_eq!(a, b, "event {i}");
    }
    assert_eq!(
        work,
        tape.grinds()
            .iter()
            .take_while(|g| complete || g.event < end)
            .map(|g| (g.event, g.bits, g.nonce))
            .collect::<Vec<_>>()
    );
    if complete {
        assert_eq!(end, tape.events().len());
    }
    if rejection.is_none() {
        for (i, event) in events.iter().enumerate() {
            if let Event::Challenges(values) = event {
                let actual: Vec<F128> = tape.inner_at(i).challenge_vector(values.len()).unwrap();
                assert_eq!(&actual, values);
            }
        }
    }
}

fn observed<S: BitsCommitmentProver>(
    pp: &ProverPreprocessing<S>,
    st: &Statement,
    witness: &BinaryJoltWitness,
) -> (Vec<u8>, Dump, Vec<Item>, RecordedTranscript) {
    let ((proof, tape), items) = wire::capture(|| {
        prove_with_transcript::<S, RecordedTranscript>(
            pp,
            st,
            witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let proof = copy(pp.verifier(), st, &proof);
    let reads = wire::check(&proof, pp.verifier(), st);
    assert!(reads
        .nonce_offsets()
        .map(|(offset, _)| offset)
        .eq(offsets(&items)));
    let (result, dump) = verify_dump(VerifyRequest::bytes(
        pp.verifier(),
        st,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ));
    result.unwrap();
    let checked = inspect_checked(&proof, pp.verifier(), st).unwrap();
    check_recording(&checked, &proof, &dump, &tape, &items, None);
    if checked.log_T() == 8 {
        let inputs = replay_json::inputs(pp, &checked, witness);
        assert_eq!(
            inputs["bits"].as_array().unwrap().len(),
            witness.bits().len()
        );
    }
    check_keys(&proof, &items, &dump, &checked);
    (proof, dump, items, tape)
}

fn check_keys<S: BitsCommitmentProver>(
    proof: &[u8],
    items: &[Item],
    dump: &Dump,
    checked: &CheckedInputs<'_, S>,
) {
    replay_json::check_keys(dump, checked);
    let fields = |name| {
        dump.iter()
            .find_map(|(k, v)| match v {
                Value::Fields(f) if *k == key("spartan.outer", name) => Some(f.as_slice()),
                _ => None,
            })
            .unwrap()
    };
    let point = fields("point");
    assert_eq!(point, [fields("rho_1"), fields("r_1")].concat());
    let eq = point
        .iter()
        .zip(fields("tau"))
        .fold(F128::one(), |a, (&x, &y)| a * (F128::one() + x + y));
    let [az, bz, cz]: [F128; 3] = wire::outputs(proof, items, "spartan.outer")
        .try_into()
        .unwrap();
    assert_eq!(fields("claim.output"), [eq * (az * bz + cz)]);
    let json = replay_json::entries(dump);
    for (k, item) in dump.iter().map(|(k, _)| k).zip(&json) {
        assert_eq!(item["stage"], k.stage);
        assert_eq!(item["name"], k.name);
        assert_eq!(item["index"], k.index);
    }
    let outer = json
        .iter()
        .find(|v| v["stage"] == "spartan.outer" && v["name"] == "claim.output")
        .unwrap();
    assert_eq!(
        outer["value"][0],
        format!("{:032x}", (eq * (az * bz + cz)).to_raw())
    );
}

fn compare<S: BitsCommitmentProver>(
    seen: &Observed,
    pp: &ProverPreprocessing<S>,
    st: &Statement,
    witness: &BinaryJoltWitness,
    proof: &[u8],
    dump: &Dump,
    key: Key,
) -> (String, String) {
    let change = Change {
        key,
        byte: 0,
        xor: 1,
    };
    let plain = change.patch(pp, st, proof, dump).unwrap();
    let ((altered, tape), items) = wire::capture(|| {
        prove_mutant_recorded(
            pp,
            st,
            witness,
            &pp.registered_parameters().unwrap(),
            dump,
            change,
        )
        .unwrap()
    });
    assert_ne!(proof, altered);
    let (err, partial) = recorded_rejection(seen, pp, st, &altered, &tape, &items, dump);
    let other = rejection(pp.verifier(), st, &plain);

    assert!(partial.iter().any(|(k, _)| k.stage == key.stage));
    (err, seen.record(&other))
}

fn recorded_rejection<S: BitsCommitmentProver>(
    seen: &Observed,
    pp: &ProverPreprocessing<S>,
    st: &Statement,
    proof: &[u8],
    tape: &RecordedTranscript,
    items: &[Item],
    reference: &Dump,
) -> (String, Dump) {
    let err = rejection(pp.verifier(), st, proof);
    let (result, partial) = verify_dump(VerifyRequest::bytes(
        pp.verifier(),
        st,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ));
    assert_eq!(result.unwrap_err().to_string(), err.to_string());
    let name = seen.record(&err);
    check_recording(
        &inspect_checked(proof, pp.verifier(), st).unwrap(),
        proof,
        &partial,
        tape,
        items,
        Some((reference, &name)),
    );
    (name, partial)
}

fn key(stage: &'static str, name: &'static str) -> Key {
    Key {
        stage,
        name,
        index: 0,
    }
}

// keep: (e) transcript-consistent mutations reach the terminal equations of all native public batches
#[test]
fn public_batches() {
    let seen = Observed::default();
    let (st, pp, witness) =
        support::program_fixture_in(Program::Separating, 8, ProgramMode::Public);
    let (proof, dump, items, _) = observed(&pp, &st, &witness);
    for stage in BATCHES {
        assert_eq!(
            compare(
                &seen,
                &pp,
                &st,
                &witness,
                &proof,
                &dump,
                key(stage, "round")
            ),
            (format!("{stage}.terminal"), format!("{stage}.sumcheck"))
        );
    }
    let check = |k| compare(&seen, &pp, &st, &witness, &proof, &dump, k);
    assert_eq!(
        check(key("spartan.outer", "claimed")),
        (
            "spartan.outer.terminal".into(),
            "spartan.outer.terminal".into()
        )
    );
    assert_eq!(
        check(key("commit", "commitment")),
        (
            "open.transparent.digest".into(),
            "spartan.outer.pow.0".into()
        )
    );

    use binary_jolt_verifier::{hash_suite::SuiteHasher, transcript::with_recorded_change};
    let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
    hash.update(8u64.to_le_bytes());
    hash.update([0; 32 * 256]);
    let digest = hash.finalize();
    let commitment = wire::ranges(&items, "trace.commitment", "digest")
        .next()
        .unwrap();
    let mask: Vec<_> = digest
        .iter()
        .zip(&proof[commitment.clone()])
        .map(|(a, b)| a ^ b)
        .collect();
    let ((mut zero, tape), items) = wire::capture(|| {
        with_recorded_change(0, 0, &mask, || {
            prove_with_transcript::<TransparentBits, RecordedTranscript>(
                &pp,
                &st,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
        })
        .unwrap()
    });
    zero[commitment].copy_from_slice(&digest);
    let rows = items.iter().find(|i| i.label == "trace.rows").unwrap();
    zero[rows.range.clone()].fill(0);
    assert_eq!(
        recorded_rejection(
            &seen,
            &pp,
            &st,
            &copy(pp.verifier(), &st, &zero),
            &tape,
            &items,
            &dump
        )
        .0,
        "open.transparent.evaluation"
    );
    seen.check(Coverage::Batches);
}

fn wire_error<S: BitsCommitmentProver>(
    seen: &Observed,
    pp: &ProverPreprocessing<S>,
    s: &Statement,
    b: &[u8],
) -> String {
    seen.record(&rejection(pp.verifier(), s, b))
}

fn level_zero(proof: &[u8], items: &[Item], dump: &Dump, t: u8) {
    let fields = |name| {
        dump.iter()
            .find_map(|(k, v)| match v {
                Value::Fields(f) if *k == key("open", name) => Some(f.as_slice()),
                _ => None,
            })
            .unwrap()
    };
    let z = *fields("trace.column").last().unwrap();
    let columns = wire::outputs(proof, items, "reduce.cycles");
    let slices: [F128; 128] =
        std::array::from_fn(|i| columns[i] + z * (columns[i] + columns[i + 128]));
    let alpha = fields("whir.alpha")[0];
    let bridge = (0..128).rev().fold(F128::zero(), |acc, bit| {
        let raw = slices.iter().enumerate().fold(0u128, |word, (i, x)| {
            word | (((x.to_raw() >> bit) & 1u128) << i)
        });
        acc * alpha + F128::from_raw(raw)
    });
    let gamma = fields("whir.gamma")[0];
    let samples = wire::ranges(items, "trace.commitment.samples", "fields")
        .flat_map(|range| wire::values(proof, range))
        .collect::<Vec<_>>();
    assert_eq!(samples.len(), if t == 11 { 0 } else { 2 });
    let ood = samples
        .iter()
        .rev()
        .fold(F128::zero(), |a, &y| gamma * (a + y));
    assert_eq!(fields("whir.level0"), [bridge + ood]);
    assert_eq!(fields("whir.batched"), [bridge + ood]);
}

// The stream derives hint lengths from the positions. Check the count errors
// at the Merkle boundary, where the verifier still accepts separate slices.
fn check_hint_counts(seen: &Observed, dump: &Dump, schedule: &Schedule, suite: HashSuite) {
    use binary_jolt_verifier::whir::merkle::{digest_lanes, verify_multiproof, Leaves};
    let mut roots = dump.iter().filter_map(|(key, value)| match value {
        Value::Absorb { bytes, .. } if matches!(key.name, "commitment" | "whir.root") => {
            Some(bytes.as_slice().try_into().unwrap())
        }
        _ => None,
    });
    for (level, params) in schedule.levels().iter().enumerate() {
        let get = |name| {
            &dump
                .iter()
                .find(|(k, _)| {
                    *k == Key {
                        stage: "open",
                        name,
                        index: level,
                    }
                })
                .unwrap()
                .1
        };
        let Value::Positions(positions) = get("whir.positions") else {
            panic!()
        };
        let Value::Bytes(rows) = get("whir.leaves") else {
            panic!()
        };
        let Value::Bytes(siblings) = get("whir.siblings") else {
            panic!()
        };
        let width = params.leaf_bytes / 8;
        let leaves = Leaves::new(
            rows.as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(u64::from_le_bytes)
                .collect(),
            width,
        )
        .unwrap();
        let digests: Vec<_> = siblings
            .as_chunks::<32>()
            .0
            .iter()
            .map(digest_lanes)
            .collect();
        let root = roots.next().unwrap();
        let verify = |rows, siblings| {
            verify_multiproof(
                suite,
                root,
                params.d,
                params.leaf_bytes,
                positions,
                rows,
                siblings,
                level,
            )
        };
        verify(&leaves, &digests).unwrap();
        let short = Leaves::new(leaves.lanes()[width..].to_vec(), width).unwrap();
        for (part, error) in [
            ("leaves", verify(&short, &digests).unwrap_err()),
            ("digests", verify(&leaves, &digests[1..]).unwrap_err()),
        ] {
            assert_eq!(
                seen.record(&BinaryJoltVerifierError::Opening(Box::new(error))),
                format!("open.whir.level.{level}.count.{part}")
            );
        }
    }
}

// keep: (e) exact and Johnson openings distinguish authentication, final code and closing failures
#[test]
fn public_whir() {
    let seen = Observed::default();
    for t in [11, 12, 15] {
        let (st, pp, witness) = program_fixture_under_with_scheme::<WhirBits>(
            Program::Separating,
            t,
            ProgramMode::Public,
            Configuration::RV64I,
        );
        let (proof, dump, items, tape) = observed(&pp, &st, &witness);
        let check = |k| compare(&seen, &pp, &st, &witness, &proof, &dump, k);
        level_zero(&proof, &items, &dump, t);
        let checked = inspect_checked(&proof, pp.verifier(), &st).unwrap();
        let work = decoded_work(&checked, &proof, offsets(&items)).unwrap();
        let reject_nonce = |site, expected| {
            let ((_, grind), at) = work
                .iter()
                .zip(tape.grinds())
                .filter(|(w, _)| w.nonce.is_some())
                .zip(offsets(&items))
                .filter(|((w, _), _)| match w.site {
                    Site::Native(FrontEndSite::Phase(phase)) => site == (Some(phase), None),
                    Site::Whir(OpeningSite::Grind { phase, level, .. }) => {
                        site == (None, Some((phase, level)))
                    }
                    _ => false,
                })
                .last()
                .unwrap();
            let state = tape.inner_at(grind.event);
            let pow = binary_jolt_transcript::prepare_public_grind(&state).unwrap();
            let bound = GrindBits::new(grind.bits).unwrap().nonce_bound();
            let nonce = (0..bound)
                .find(|word| pow.check_word(*word).trailing_zeros() < grind.bits)
                .unwrap();
            let mut q = proof.clone();
            q[at..at + 8].copy_from_slice(&nonce.to_le_bytes());
            assert_eq!(wire_error(&seen, &pp, &st, &q), expected);
        };
        if t == 11 {
            reject_nonce(
                (None, Some((WhirPhase::Closing, 1))),
                "open.whir.level.1.closing.pow",
            );
        }
        if t == 12 {
            let last = Key {
                index: Schedule::new(BitsGeometry { log_rows: t.into() })
                    .unwrap()
                    .res()
                    - 1,
                ..key("open", "whir.closing.round")
            };
            assert_eq!(
                check(last),
                (
                    "open.whir.closing.identity".into(),
                    "open.whir.level.1.closing.pow".into()
                )
            );
            for (stage, name, hook, plain) in [
                (
                    "commit",
                    "commitment",
                    "level.0.authentication",
                    "spartan.outer.pow.0",
                ),
                (
                    "commit",
                    "whir.ood",
                    "closing.identity",
                    "spartan.outer.pow.0",
                ),
                (
                    "open",
                    "whir.round",
                    "closing.identity",
                    "open.whir.level.0.fold.pow",
                ),
                (
                    "open",
                    "whir.final",
                    "final.code",
                    "open.whir.level.0.positions.pow",
                ),
                (
                    "open",
                    "whir.overflow",
                    "final.code",
                    "open.whir.level.0.positions.pow",
                ),
                (
                    "open",
                    "whir.leaves",
                    "level.0.authentication",
                    "open.whir.level.0.authentication",
                ),
                (
                    "open",
                    "whir.siblings",
                    "level.0.authentication",
                    "open.whir.level.0.authentication",
                ),
            ] {
                assert_eq!(
                    check(key(stage, name)),
                    (format!("open.whir.{hook}"), plain.into()),
                    "{name}"
                );
            }
        }
        if t == 15 {
            assert_eq!(
                check(key("open", "whir.root")),
                (
                    "open.whir.level.1.authentication".into(),
                    "open.whir.level.0.positions.pow".into()
                )
            );
            assert_eq!(
                check(key("open", "whir.ood")),
                (
                    "open.whir.closing.identity".into(),
                    "open.whir.level.0.positions.pow".into()
                )
            );
            reject_nonce((Some(PhaseSite::F2), None), "spartan.outer.pow.0");
            reject_nonce((Some(PhaseSite::Output), None), "memory.read.pow.1");
            for (phase, level, name) in [
                (WhirPhase::Bridge, 0, "open.whir.level.0.bridge.pow"),
                (WhirPhase::Closing, 2, "open.whir.level.2.closing.pow"),
                (WhirPhase::Batch, 1, "open.whir.level.1.batch.pow"),
                (WhirPhase::Fold, 1, "open.whir.level.1.fold.pow"),
                (WhirPhase::Positions, 1, "open.whir.level.1.positions.pow"),
            ] {
                reject_nonce((None, Some((phase, level))), name);
            }
            let schedule = Schedule::new(BitsGeometry { log_rows: t.into() }).unwrap();
            check_hint_counts(&seen, &dump, &schedule, pp.verifier().hash_suite());
            for label in ["whir.leaves", "whir.siblings"] {
                let hints: Vec<_> = items.iter().filter(|item| item.label == label).collect();
                assert_eq!(hints.len(), 2);
                for hint in hints {
                    assert!(!hint.range.is_empty());
                    assert!(
                        matches!(rejection(pp.verifier(), &st, &proof[..hint.range.end - 1]),
                        BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated} if at==hint.range.start)
                    );
                }
            }
        }
    }
    seen.check(Coverage::Whir);
}

// keep: (e) structural rejection names have witnesses at the actual wire and statement boundary
#[test]
fn public_rejections() {
    let seen = Observed::default();
    let (st, pp, w) = support::program_fixture_in(Program::Separating, 8, ProgramMode::Public);
    let ((proof, _), items) = wire::capture(|| {
        prove_with_transcript::<TransparentBits, BinaryJoltTranscript>(
            &pp,
            &st,
            &w,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let (result, dump) = verify_dump(VerifyRequest::bytes(
        pp.verifier(),
        &st,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ));
    result.unwrap();
    let bytes = proof;
    let inspected = inspect(&bytes, pp.verifier(), &st).unwrap();
    let header_range = wire::ranges(&items, "proof.header", "header")
        .next()
        .unwrap();
    // The header fixes the parameter set before the stream passes it to the scheme.
    let body = inspected.body_offset();
    let mut input = Stream::new(&bytes[body..], body);
    let scheme_error = TransparentBits::read_stream_commitment(
        &mut input,
        BitsGeometry { log_rows: 8 },
        TraceOpening::Public,
        0,
    )
    .unwrap_err();
    assert_eq!(seen.record(&scheme_error), "decode.scheme");
    assert_eq!(input.position(), body);
    let pc_at = header_range.end - 8;
    let trace_at = REGISTERED_PREFIX_BYTES;
    let ram_at = trace_at + 1;
    let check = |b: &[u8]| wire_error(&seen, &pp, &st, b);
    for (at, v, name) in [
        (0, 0, "format.magic"),
        (4, 0, "format.epoch"),
        (8, 1, "format.kind"),
        (8, 3, "format.route"),
        (9, bytes[9] ^ 1, "header.registration"),
        (trace_at, 0, "decode.dimensions"),
        (trace_at, 255, "header.trace_limit"),
        (trace_at, 30, "header.trace"),
        (ram_at, 10, "statement.ram_size"),
        (ram_at, 32, "header.ram"),
    ] {
        let mut b = bytes.clone();
        b[at] = v;
        assert_eq!(check(&b), name);
    }
    for (at, v, name) in [
        (pc_at, 1u64, "header.pc_alignment"),
        (pc_at, 0, "header.pc_base"),
        (pc_at, u64::MAX - 3, "header.pc_range"),
    ] {
        let mut b = bytes.clone();
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
        assert_eq!(check(&b), name);
    }
    let padding = wire::ranges(&items, "proof.header", "padding")
        .next()
        .unwrap();
    assert_eq!(padding, header_range.end..body);
    for at in padding {
        let mut b = bytes.clone();
        b[at] = 1;
        assert_eq!(check(&b), "decode.shape");
    }
    for end in [0, 4, 8] {
        assert_eq!(check(&bytes[..end]), "format.truncated");
    }
    assert_eq!(check(&bytes[..12]), "decode.truncated");
    let mut b = bytes.clone();
    b.push(0);
    assert_eq!(check(&b), "decode.length");
    assert_eq!(check(&bytes[..bytes.len() - 1]), "decode.truncated");
    let mut b = bytes.clone();
    let at = offsets(&items).next().unwrap();
    b[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(check(&b), "decode.shape");
    let (whir_st, whir_pp, whir_witness) = program_fixture_under_with_scheme::<WhirBits>(
        Program::Separating,
        12,
        ProgramMode::Public,
        Configuration::RV64I,
    );
    let (mut trailing, _) = prove_with_transcript::<WhirBits, BinaryJoltTranscript>(
        &whir_pp,
        &whir_st,
        &whir_witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    trailing.push(0);
    assert_eq!(
        wire_error(&seen, &whir_pp, &whir_st, &trailing),
        "decode.trailing"
    );
    let pc = pp.program().metadata().entry_pc;
    let header = CheckedInputs::of_statement(
        pp.verifier(),
        &st,
        inspected.log_T(),
        inspected.log_K_ram(),
        pc,
    )
    .unwrap();
    let ((mut wrong, tape), items) = wire::capture(|| {
        with_recorded_statement(&header, || {
            prove_with_transcript::<TransparentBits, RecordedTranscript>(
                &pp,
                &st,
                &w,
                &BinaryJoltBackend::optimized(),
            )
        })
        .unwrap()
        .unwrap()
    });
    wrong[pc_at..pc_at + 8].copy_from_slice(&pc.to_le_bytes());
    assert_eq!(
        recorded_rejection(
            &seen,
            &pp,
            &st,
            &copy(pp.verifier(), &st, &wrong),
            &tape,
            &items,
            &dump
        )
        .0,
        "memory.bytecode.halt"
    );
    for (input, image, offset, lower_ram, name) in [
        (512, vec![(128, 1)], 0, None, "statement.io_range"),
        (8, vec![(3, 1)], 0, None, "statement.image_io"),
        (8, vec![(32, 1)], 0, None, "statement.image_range"),
        (8, vec![(4, 1)], 256, None, "statement.code"),
        (8, vec![(4, 1), (36, 1)], 0, Some(5), "header.context"),
    ] {
        let mut s = st.clone();
        let m = &mut s.device.memory_layout;
        *m = MemoryLayout::new(&MemoryConfig {
            max_input_size: input,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: 1024,
            program_size: Some(8),
        });
        let pc = pc + offset;
        let (_, code) = support::least_bytecode(
            &[(pc, 0x6f)],
            8,
            m.get_lowest_address(),
            Configuration::RV64I,
        );
        let variant = ProverPreprocessing::<TransparentBits>::new(
            Arc::new(code),
            image,
            MachineConfig {
                program: ProgramMode::Public,
                ..MachineConfig::default()
            },
            (),
            pc,
        )
        .unwrap();
        let mut b = bytes.clone();
        b[pc_at..pc_at + 8].copy_from_slice(&pc.to_le_bytes());
        if let Some(ram) = lower_ram {
            let _admitted =
                CheckedInputs::of_statement(variant.verifier(), &s, inspected.log_T(), 7, pc)
                    .unwrap();
            b[ram_at] = ram;
        }
        assert_eq!(wire_error(&seen, &variant, &s, &b), name);
    }
    let caps = pp
        .verifier()
        .registration()
        .unwrap()
        .unwrap()
        .fields()
        .statement_caps;
    let mut excessive = st.clone();
    excessive
        .device
        .inputs
        .resize(caps.public_io_words_max as usize * 8 + 1, 0);
    assert_eq!(wire_error(&seen, &pp, &excessive, &bytes), "descriptor");
    for (i, name) in [
        "statement.advice",
        "statement.canonical",
        "statement.layout",
        "statement.inputs",
        "statement.outputs",
        "statement.address",
    ]
    .into_iter()
    .enumerate()
    {
        let mut s = st.clone();
        let d = &mut s.device;
        match i {
            0 => d.trusted_advice.push(0),
            1 => d.memory_layout.input_start += 1,
            2 => d.memory_layout.max_input_size = u64::MAX,
            3 => d
                .inputs
                .resize(d.memory_layout.max_input_size as usize + 1, 0),
            4 => d
                .outputs
                .resize(d.memory_layout.max_output_size as usize + 1, 0),
            _ => {
                d.memory_layout = MemoryLayout::new(&MemoryConfig {
                    program_size: Some(1024),
                    ..MemoryConfig::default()
                });
            }
        }
        assert_eq!(wire_error(&seen, &pp, &s, &bytes), name);
    }
    seen.check(Coverage::Wire);
}
