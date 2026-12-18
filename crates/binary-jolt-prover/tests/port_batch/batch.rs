//! The stage-level batch: honest runs, the transcript, a zero-round record
//! suffix and soundness rejections.

use crate::key::{stacked, Key, KECCAK};
use crate::records::Bound;
use crate::stage::{ported, Kind, Ported, RecordedPortBatch};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::reduce::ports::PortFamily;
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_transcript::{Transcript, TranscriptEvent, WORD_BYTES};

const MIXED: [Kind; 2] = [
    Kind::Keccak { records: 3 },
    Kind::Mulmod {
        records: 2,
        live: 3,
    },
];

fn transcript() -> RecordedTranscript {
    recorded_fixture(b"rf-ports")
}

fn rects(families: &[PortFamily]) -> Vec<Vec<Rect>> {
    families.iter().map(|family| stacked(family, 6)).collect()
}

fn key() -> Key {
    Key::new(Configuration::RV64I, ProgramMode::Committed)
}

fn honest(ported: &Ported<'_>) -> RecordedPortBatch {
    ported.prove(&mut transcript()).unwrap().0
}

/// One transcript event: an absorb of these bytes or a draw of this many fields.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Step {
    Absorb(Vec<u8>),
    Squeeze(usize),
    Draw(usize),
}

fn steps(events: &[TranscriptEvent<F128>]) -> Vec<Step> {
    (events.iter())
        .map(|event| match event {
            TranscriptEvent::Absorb(bytes) => Step::Absorb(bytes.clone()),
            TranscriptEvent::Squeeze(bytes) => Step::Squeeze(*bytes),
            TranscriptEvent::Challenges(values) => Step::Draw(values.len()),
        })
        .collect()
}

/// The bytes the transcript absorbs for `value`.
fn absorbed(value: F128) -> Step {
    let mut probe = transcript();
    probe.append(&value);
    steps(probe.events()).remove(0)
}

// keep: (c) both parties follow the batch schedule on the mixed key: the shared late draws, the bound targets as inputs, one coefficient per member, then the sent fields
#[test]
fn prover_and_verifier_transcripts_match_event_by_event() {
    let key = key();
    for protected in [false, true] {
        let ported = ported(&key, &MIXED, protected, rects);
        let mut prover = transcript();
        let (proof, claims) = ported.prove(&mut prover).unwrap();
        let mut verifier = transcript();
        assert_eq!(ported.verify(&proof, &mut verifier).unwrap(), claims);
        assert_eq!(prover.events(), verifier.events());
        let events = verifier.events();

        // The shared late draws per family in key order: μ under protection, μ′ for the
        // output, τ over m_P, η over the ports, then one (β, β″) pair per base digit.
        let geometries = ported.checked.port_families().families();
        let mut parameters = Vec::new();
        for geometry in geometries {
            let family = &geometry.family;
            parameters.push((protected, "mu"));
            parameters.push((true, "mu'"));
            parameters.push((true, "tau"));
            parameters.push((true, "eta"));
            parameters.extend(family.bases.iter().map(|_| (true, "base")));
        }
        let sizes = geometries.iter().flat_map(|geometry| {
            let family = &geometry.family;
            let bases = family.bases.iter().map(|base| 2 * base.chunks().len());
            [1, 1, family.records, family.bases.len()]
                .into_iter()
                .chain(bases)
        });
        let parameters: Vec<_> = (parameters.into_iter().zip(sizes))
            .filter(|((present, _), _)| *present)
            .map(|((_, name), size)| (name, size))
            .collect();
        let [TranscriptEvent::Absorb(nonce), TranscriptEvent::Squeeze(check)] = &events[..2] else {
            panic!("Ports grinding precedes the parameter draws");
        };
        assert_eq!((nonce.len(), *check), (WORD_BYTES, WORD_BYTES));
        let drawn: Vec<_> = (events[2..2 + parameters.len()].iter())
            .map(|event| match event {
                TranscriptEvent::Challenges(values) => values.clone(),
                other => panic!("a parameter draw, not {other:?}"),
            })
            .collect();
        assert_eq!(
            drawn.iter().map(Vec::len).collect::<Vec<_>>(),
            parameters.iter().map(|&(_, size)| size).collect::<Vec<_>>()
        );
        // μ and μ′ of family `index`, in draw order.
        let mut scalars = (parameters.iter().zip(&drawn))
            .filter(|((name, _), _)| matches!(*name, "mu" | "mu'"))
            .map(|((name, _), values)| (*name, values[0]));
        let mut take = |name| scalars.next().filter(|(n, _)| *n == name).unwrap().1;
        let (keccak, mulmod) = (&ported.cases[0], &ported.cases[1]);
        let mu_keccak = protected.then(|| take("mu"));
        let mu_prime_keccak = take("mu'");
        let mu_mulmod = protected.then(|| take("mu"));
        let mu_prime = take("mu'");
        let write = |bound: &Bound, mu: Option<F128>, mu_prime: Option<F128>| {
            bound.written.unwrap()
                + mu.map_or(F128::zero(), |mu| mu * bound.protected.unwrap())
                + mu_prime.map_or(F128::zero(), |mu| mu * bound.residual.unwrap())
        };
        // Member table order: access, write, bounds and one-hot.
        let targets = [
            keccak.bound.access,
            write(&keccak.bound, mu_keccak, Some(mu_prime_keccak)),
            F128::zero(),
            F128::zero(),
            mulmod.bound.access,
            write(&mulmod.bound, mu_mulmod, Some(mu_prime)),
            F128::zero(),
            F128::zero(),
        ];
        let start = 2 + parameters.len();
        let inputs = &events[start..start + targets.len()];
        assert_eq!(steps(inputs), targets.map(absorbed));
        let mixing = &events[start + targets.len()..start + 2 * targets.len()];
        assert_eq!(steps(mixing), vec![Step::Draw(1); targets.len()]);

        let outputs: Vec<_> = proof
            .proof
            .body
            .fields
            .iter()
            .flatten()
            .map(|&v| absorbed(v))
            .collect();
        let tail = steps(&events[events.len() - outputs.len()..]);
        assert_eq!(tail, outputs);
        let rounds = &events[start + 2 * targets.len()..events.len() - tail.len()];
        let challenges = steps(rounds)
            .into_iter()
            .filter(|s| matches!(s, Step::Draw(_)));
        let members = &ported.checked.port_families().schedule().members;
        let width = members.iter().map(|degrees| degrees.len()).max();
        assert_eq!(
            challenges.collect::<Vec<_>>(),
            vec![Step::Draw(1); width.unwrap_or(0)]
        );
    }
}

// keep: (c) an m_P = 0 family's endpoint has an empty record suffix beside an m_P = 2 family, and the mixed batch verifies
#[test]
fn zero_round_record_suffix_verifies() {
    let key = key();
    let kinds = [
        Kind::Keccak { records: 2 },
        Kind::Mulmod {
            records: 0,
            live: 1,
        },
    ];
    let ported = ported(&key, &kinds, true, rects);
    let (proof, claims) = ported.prove(&mut transcript()).unwrap();
    assert_eq!(ported.verify(&proof, &mut transcript()).unwrap(), claims);
    let bound: Vec<_> = ported.cases.iter().map(|case| case.bound).collect();
    let endpoints = ported.endpoints(&proof, &bound, &mut transcript()).unwrap();
    let records: Vec<_> = endpoints
        .iter()
        .map(|endpoint| endpoint.record.len())
        .collect();
    assert_eq!(records, [2, 0]);
}

// keep: (b) a single-flavour Keccak family can have fewer sumcheck lane bits than its five-bit word segments (SHA3_256_64 alone has two and reads message words 4-7), and admission rejected it
#[test]
fn each_single_keccak_flavour_is_admitted_and_verifies() {
    let key = key();
    for flavour in 0..KECCAK.len() {
        let kinds = [Kind::Single {
            flavour,
            records: 1,
        }];
        let ported = ported(&key, &kinds, true, rects);
        let (proof, claims) = ported.prove(&mut transcript()).unwrap();
        let verified = ported.verify(&proof, &mut transcript()).unwrap();
        assert_eq!(verified, claims, "flavour {flavour}");
    }
}

// keep: (e) compensating changes to two families' bound values do not cancel in the mixed batch
#[test]
fn equal_and_opposite_changes_in_two_families_reject() {
    let key = key();
    let ported = ported(&key, &MIXED, true, rects);
    let proof = honest(&ported);
    let mut bound: Vec<_> = ported.cases.iter().map(|case| case.bound).collect();
    let delta = F128::from_raw(0x1234_5678);
    bound[0].access += delta;
    bound[1].access -= delta;
    assert!(ported
        .verify_with(&proof, &bound, &mut transcript())
        .is_err());
}

// keep: (e) the verifier rejects a changed sent endpoint field in either family
#[test]
fn a_changed_endpoint_field_rejects() {
    let key = key();
    let ported = ported(&key, &MIXED, true, rects);
    let proof = honest(&ported);
    for family in 0..2 {
        let mut changed = proof.clone();
        let last = changed.proof.body.fields[family].len() - 1;
        changed.proof.body.fields[family][last] += F128::one();
        assert!(
            ported.verify(&changed, &mut transcript()).is_err(),
            "family {family}"
        );
    }
}

// keep: (e) a sent field that already holds its functional's constant, which the verifier adds again, rejects
#[test]
fn a_doubled_alias_constant_rejects() {
    let key = key();
    let ported = ported(&key, &MIXED, true, rects);
    let proof = honest(&ported);
    let bound: Vec<_> = ported.cases.iter().map(|case| case.bound).collect();
    let endpoints = ported.endpoints(&proof, &bound, &mut transcript()).unwrap();
    let (family, field, constant) = (endpoints.iter().enumerate())
        .flat_map(|(family, endpoint)| {
            (endpoint.fields.iter().enumerate()).filter_map(move |(index, field)| {
                let constant = field
                    .functionals
                    .iter()
                    .map(|&(_, c)| c)
                    .find(|c| !c.is_zero());
                constant.map(|constant| (family, index, constant))
            })
        })
        .next()
        .expect("a field with a nonzero constant");
    let mut changed = proof.clone();
    changed.proof.body.fields[family][field] += constant;
    assert!(ported.verify(&changed, &mut transcript()).is_err());
}
