//! Xbigint class links in batch `reduce.ports`: each class's
//! `LinkAddr_{B,c}` and `LinkWeights_{B,c}` after its port members, on
//! the staged prefix fixture. Every `PortWrite` residual is the prefix's
//! emitted `c_{Δ,c}`, and each class's `z_{link,c}` and `w_c` are the router
//! class prover's input claim and its weight output at `r_3`.
use super::prefix::{self, Parts};
use super::{Class, Key, INVMOD, MULMOD, MULMOD_2};
use crate::asm;
use crate::fixture::{prepare_elf_padded_with_scheme, Prepared};
use crate::key::MULMOD as MULMOD_CALL;
use crate::records::{random_fields, Bound};
use crate::stage::{Ported, RecordedPortBatch};
use binary_jolt_arith::{Addon, Configuration, LOG_SHEET_COLUMNS};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::prover::{prove, wire_log};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::link::cycle_ports::{
    PortCycleColumns, PortLinkProver, PortLinkRecord,
};
use binary_jolt_prover::stages::link::ports::PortFamilyWitness;
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::bitz::bridge::bigint::{record_phase, registration_phase};
use binary_jolt_verifier::bitz::bridge::bigint::{BigintCycleValues, RegisteredBigint};
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::claims::router_cycle::ports::PortCells;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{
    PhaseGroups, PhaseNonces, PhaseSite, PhaseTable, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::points::{eq_index, lift};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::proof::{inspect, StandalonePortProof};
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::reduce::ports::{
    draw_parameters, verify_linked_batch, FamilyDraws, FamilyInput, FamilyLink, PortClaims,
    PortLink,
};
use binary_jolt_verifier::stages::router::cycles::ports::{PortLinkDraws, PortLinks, PortRegister};
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::{replay_bytes, verify, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Zero, F128};
use jolt_sumcheck::ProveRounds;
use jolt_transcript::{Transcript, TranscriptEvent, WORD_BYTES};
use jolt_verifier::VerifierError;
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn transcript() -> RecordedTranscript {
    recorded_fixture(b"rf-xbigint-links")
}

/// An Xbigint-only key whose program is in `mode`.
fn key(mode: ProgramMode, words: &[u32]) -> Key {
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    // The fixture row's program-mode mask.
    let modes = match mode {
        ProgramMode::Public => 1,
        ProgramMode::Committed => 2,
    };
    let row = rows::fixture(configuration, modes).unwrap();
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let prepared = prepare_elf_padded_with_scheme::<WhirBits>(
        &elf,
        configuration,
        mode,
        &[],
        (),
        Some(8),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    );
    Key {
        prepared,
        configuration,
    }
}

/// The staged fixture: the prefix's honest landing of `classes`, each class's
/// calls moved onto its own trace cycles and its writes under `protected`,
/// with every `PortWrite` residual the prefix's emitted `c_{Δ,c}`.
struct Staged<'k> {
    ported: Ported<'k, WhirBits>,
    /// The prefix's literal `c_{Δ,c}` sums.
    literal: Parts,
}

fn staged<'k>(key: &'k Key, classes: &[Class], m: u64, protected: bool) -> Staged<'k> {
    let (mut ported, staged, emitted) = prefix::honest(key, classes, m, |ported| {
        if protected {
            ported.checked = (key.placed(classes, m))
                .with_xbigint_port_families(Vec::new(), true)
                .unwrap();
            ported.protected = true;
        }
        let geometries = ported.checked.port_families().families();
        let cases = ported.cases.iter_mut().zip(geometries).zip(classes);
        for (index, ((case, geometry), class)) in cases.enumerate() {
            let (mut records, after) = class.records();
            for record in &mut records {
                record.cycle += 8 * index;
            }
            case.bound = case
                .earlier
                .bind(&geometry.family, &records, after, protected);
            case.records = records.into();
        }
    });
    for (case, &delta) in ported.cases.iter_mut().zip(&emitted.deltas) {
        case.bound.residual = case.bound.residual.map(|_| delta);
    }
    let literal = staged.literal(&ported.points.r_bit);
    ported.points.r_3 = Some(
        random_fields(0x3c6e_f372)
            .take(ported.checked.log_T())
            .collect(),
    );
    Staged { ported, literal }
}

/// The trace cells over every cycle: each class's live calls hold its ports'
/// byte addresses in their registers and `Inc = 0`; other cycles hold filler.
fn cells(ported: &Ported<'_, WhirBits>, links: &PortLinks) -> Vec<PortCells> {
    let r_bit = &ported.points.r_bit;
    let mut filler = random_fields(0x1f83_d9ab);
    let mut cells: Vec<_> = (0..1 << ported.checked.log_T())
        .map(|_| PortCells {
            inc_link: filler.next().unwrap(),
            rs1_value: filler.next().unwrap(),
            rs2_value: filler.next().unwrap(),
            rd_pre_value: filler.next().unwrap(),
            advice: F128::zero(),
            imm: F128::zero(),
        })
        .collect();
    let geometries = ported.checked.port_families().families();
    for ((geometry, case), link) in geometries.iter().zip(&ported.cases).zip(&links.classes) {
        let lowest = geometry.family.ram.lowest_address();
        for record in case.records.iter() {
            let cell = &mut cells[record.cycle];
            cell.inc_link = F128::zero();
            for (&register, &base) in link.registers.iter().zip(&record.bases) {
                let address = lift(lowest + 8 * base as u64, r_bit).unwrap();
                match register {
                    PortRegister::Rs1 => cell.rs1_value = address,
                    PortRegister::Rs2 => cell.rs2_value = address,
                    PortRegister::RdPre => cell.rd_pre_value = address,
                }
            }
        }
    }
    cells
}

/// The key's class links, their draws on `base`, and each class's
/// `(z_{link,c}, w_c)` from the router class prover on `cells`, bound at `r_3`.
struct Router {
    links: PortLinks,
    draws: PortLinkDraws,
    sent: Vec<(F128, F128)>,
    base: RecordedTranscript,
    nonces: PhaseNonces,
}

impl Router {
    fn links(ported: &Ported<'_, WhirBits>) -> PortLinks {
        let geometries = ported.checked.port_families().families();
        let exponents: Vec<_> = (geometries.iter())
            .map(|geometry| (geometry.id, geometry.family.records as u8 + 1))
            .collect();
        PortLinks::new(ported.checked.port_plan(), &exponents).unwrap()
    }

    fn new(
        ported: &Ported<'_, WhirBits>,
        base: RecordedTranscript,
        edit: impl FnOnce(&mut [PortCells]),
    ) -> Self {
        let links = Self::links(ported);
        let mut transcript = base.fork();
        let plan = Self::plan(&links);
        let mut vectors = VectorProver::for_statement(plan.planned_phases());
        let draws = links.draw_protected(&mut transcript, &mut vectors).unwrap();
        let nonces = vectors.finish().unwrap();
        let mut cells = cells(ported, &links);
        edit(&mut cells);
        let trace = PortCycleColumns::new(&cells).unwrap();
        let r_3 = ported.points.r_3.as_ref().unwrap();
        let sent = (links.classes.iter().zip(&draws.classes).zip(&ported.cases))
            .map(|((link, draw), case)| {
                let records: Vec<_> = (case.records.iter())
                    .map(|record| PortLinkRecord {
                        flavour: Some(0),
                        cycle: record.cycle,
                    })
                    .collect();
                let mut prover = PortLinkProver::class(link, draw, &trace, &records).unwrap();
                let z = prover.input_claim();
                let mut claim = z;
                for (round, &challenge) in r_3.iter().enumerate() {
                    let bind = round.checked_sub(1).map(|k| r_3[k]);
                    claim = prover
                        .prove_round(bind, round, claim)
                        .unwrap()
                        .evaluate(challenge);
                }
                prover.finish_rounds(*r_3.last().unwrap()).unwrap();
                (z, prover.output_claims().unwrap()[0])
            })
            .collect();
        Self {
            links,
            draws,
            sent,
            base,
            nonces,
        }
    }

    fn honest(ported: &Ported<'_, WhirBits>) -> Self {
        Self::new(ported, transcript(), |_| {})
    }

    /// Each class's late link from its draw.
    fn ports(&self) -> Vec<PortLink> {
        (self.links.classes.iter().zip(&self.draws.classes))
            .map(|(link, draw)| PortLink::class(link, draw).unwrap())
            .collect()
    }

    fn phase(links: &PortLinks) -> PhaseGroups {
        let mut phase = PhaseGroups::new(PhaseSite::Link);
        links.push_groups(&mut phase);
        phase
    }

    fn plan(links: &PortLinks) -> PhaseTable {
        PhaseTable::for_phases([Self::phase(links)]).unwrap()
    }

    /// `base` after the class link draws.
    fn transcript(&self) -> RecordedTranscript {
        let mut transcript = self.base.fork();
        let mut vectors = VectorVerifier::planned(
            self.nonces.clone(),
            Self::plan(&self.links).planned_phases(),
        );
        assert_eq!(
            self.links
                .draw_protected(&mut transcript, &mut vectors)
                .unwrap(),
            self.draws
        );
        vectors.finish().unwrap();
        transcript
    }
}

/// Each class's literal `(z_{link,c}, w_c)` over its live records:
/// `Σ_g E(g) Σ_π α_{c,π} lift(X_π(g))` and `Σ_g E(g) Φ_{r_3}(σ(g))`.
fn literal_sent(ported: &Ported<'_, WhirBits>, draws: &PortLinkDraws) -> Vec<(F128, F128)> {
    let (r_bit, r_3) = (&ported.points.r_bit, ported.points.r_3.as_ref().unwrap());
    let geometries = ported.checked.port_families().families();
    (geometries.iter().zip(&ported.cases).zip(&draws.classes))
        .map(|((geometry, case), draw)| {
            let lowest = geometry.family.ram.lowest_address();
            let (mut z, mut w) = (F128::zero(), F128::zero());
            for (g, record) in case.records.iter().enumerate() {
                let e = eq_index(&draw.r_link, g).unwrap();
                for (&alpha, &base) in draw.registers.iter().zip(&record.bases) {
                    z += e * alpha * lift(lowest + 8 * base as u64, r_bit).unwrap();
                }
                w += e * eq_index(r_3, record.cycle).unwrap();
            }
            (z, w)
        })
        .collect()
}

fn family_links<'a>(ports: &'a [PortLink], sent: &[(F128, F128)]) -> Vec<Option<FamilyLink<'a>>> {
    (ports.iter().zip(sent))
        .map(|(link, &(target, weight))| {
            Some(FamilyLink {
                link,
                target,
                weight: Some(weight),
            })
        })
        .collect()
}

/// The linked batch over `ported`'s records, every class claiming `sent`
/// and each family its `bounds`, on `transcript`.
fn prove_on(
    ported: &Ported<'_, WhirBits>,
    router: &Router,
    (bounds, sent): (&[Bound], &[(F128, F128)]),
    transcript: &mut RecordedTranscript,
) -> (RecordedPortBatch, PortClaims) {
    let tables: Vec<_> = ported
        .cases
        .iter()
        .map(|case| case.earlier.pushed_tables())
        .collect();
    let rows: Vec<_> = (tables.iter())
        .map(|tables| move |port: usize, _: PortView, row: usize| tables[port][row])
        .collect();
    let weights: Vec<_> = ported.cases.iter().map(|case| case.pushed()).collect();
    let witnesses: Vec<_> = (ported.cases.iter().zip(bounds).zip(&rows).zip(&weights))
        .map(|(((case, bound), rows), weights)| PortFamilyWitness {
            records: Arc::clone(&case.records),
            bound: case.family_bound(bound, weights.as_ref()),
            pushed: rows,
        })
        .collect();
    let ports = router.ports();
    let mut vectors = VectorProver::for_statement(ported.port_phases().unwrap());
    let (proof, claims) = PortFamilyWitness::prove_linked(
        ported.checked.port_families(),
        &witnesses,
        &family_links(&ports, sent),
        &ported.points,
        ported.fields(),
        transcript,
        &mut vectors,
    )
    .unwrap()
    .unwrap();
    let nonces = vectors.finish().unwrap();
    (RecordedPortBatch { proof, nonces }, claims)
}

/// The verifier's draws and linked batch, with `bounds` and `sent` as the
/// values the RAM batches bound and the router sent.
fn verify_on(
    ported: &Ported<'_, WhirBits>,
    router: &Router,
    (bounds, sent): (&[Bound], &[(F128, F128)]),
    batch: &RecordedPortBatch,
    transcript: &mut RecordedTranscript,
) -> Result<PortClaims, BinaryJoltVerifierError> {
    let ports = ported.checked.port_families();
    let mut vectors = VectorVerifier::planned(batch.nonces.clone(), ported.port_phases()?);
    let families = ports.families().iter().map(|geometry| &geometry.family);
    let draws = draw_parameters(families, ported.fields(), transcript, &mut vectors)?;
    vectors.finish()?;
    let weights: Vec<_> = ported.cases.iter().map(|case| case.pushed()).collect();
    let inputs: Vec<_> = (draws.iter().zip(&ported.cases).zip(bounds).zip(&weights))
        .map(|(((draws, case), bound), weights)| FamilyInput {
            draws,
            bound: case.family_bound(bound, weights.as_ref()),
        })
        .collect();
    let class_links = router.ports();
    let links = family_links(&class_links, sent);
    let prepared = ports.prepare_standalone_links(&links, ported.points.r_3.is_some())?;
    let endpoints = verify_linked_batch(
        &prepared,
        &inputs,
        &links,
        &ported.points,
        ported.fields(),
        &batch.proof,
        transcript,
    )?;
    Ok(PortClaims::new(ports.families(), endpoints)?)
}

fn bounds(ported: &Ported<'_, WhirBits>) -> Vec<Bound> {
    ported.cases.iter().map(|case| case.bound).collect()
}

/// The prover's linked batch on the staged bounds and the honest router's
/// targets, and the verifier's check of it reading `bounds` and `router`'s
/// targets, each party on its own transcript after the class link draws.
fn run(
    ported: &Ported<'_, WhirBits>,
    bounds: &[Bound],
    router: &Router,
) -> Result<PortClaims, BinaryJoltVerifierError> {
    let honest = Router::honest(ported);
    let staged = self::bounds(ported);
    let (proof, claims) = prove_on(
        ported,
        &honest,
        (&staged, &honest.sent),
        &mut honest.transcript(),
    );
    let verified = verify_on(
        ported,
        router,
        (bounds, &router.sent),
        &proof,
        &mut router.transcript(),
    )?;
    assert_eq!(verified, claims);
    Ok(verified)
}

fn assert_rejected(result: Result<PortClaims, BinaryJoltVerifierError>) {
    let Err(error) = result else {
        panic!("reduce.ports accepted targets its records do not meet");
    };
    let error = error.to_string();
    assert!(error.contains("reduce.ports"), "{error}");
}

/// `MULMOD` and `INVMOD` with two record coordinates and one.
fn writers() -> [Class; 2] {
    [
        Class {
            ordinal: MULMOD,
            live: 3,
        },
        Class {
            ordinal: INVMOD,
            live: 2,
        },
    ]
}

/// The bytes the transcript absorbs for `value`.
fn absorbed(value: F128) -> TranscriptEvent<F128> {
    let mut probe = transcript();
    probe.append(&value);
    probe.events()[0].clone()
}

/// The verifier's `reduce.ports` parameters after the class link draws.
fn parameters(ported: &Ported<'_, WhirBits>, router: &Router) -> Vec<FamilyDraws> {
    let ports = ported.checked.port_families();
    let mut vectors = VectorProver::for_statement(ported.port_phases().unwrap());
    let families = ports.families().iter().map(|geometry| &geometry.family);
    draw_parameters(
        families,
        ported.fields(),
        &mut router.transcript(),
        &mut vectors,
    )
    .unwrap()
}

/// The prover's events from the class link draws through the batch's sent
/// fields, which the verifier's must equal.
fn events(
    ported: &Ported<'_, WhirBits>,
    router: &Router,
) -> (Vec<TranscriptEvent<F128>>, StandalonePortProof) {
    let bounds = bounds(ported);
    let mut prover = router.transcript();
    let (proof, _) = prove_on(ported, router, (&bounds, &router.sent), &mut prover);
    let mut verifier = router.transcript();
    let _claims = verify_on(
        ported,
        router,
        (&bounds, &router.sent),
        &proof,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    (verifier.events().to_vec(), proof.proof)
}

fn parameters_start(events: &[TranscriptEvent<F128>], start: usize) -> usize {
    let [TranscriptEvent::Absorb(nonce), TranscriptEvent::Squeeze(check)] =
        &events[start..start + 2]
    else {
        panic!("Ports grinding precedes the parameter draws");
    };
    assert_eq!((nonce.len(), *check), (WORD_BYTES, WORD_BYTES));
    start + 2
}

/// Checks the absorbed batch inputs from `at`: per family in key order, its
/// member targets with the `PortWrite` slot at `written + μ·protected +
/// μ′·c_{Δ,c}` from the prefix's literal delta, then the class's literal
/// `z_{link,c}` and `w_c`. Returns the input count.
fn assert_inputs(
    staged: &Staged<'_>,
    router: &Router,
    draws: &[FamilyDraws],
    events: &[TranscriptEvent<F128>],
    at: usize,
) -> usize {
    let ported = &staged.ported;
    let sent = literal_sent(ported, &router.draws);
    assert_eq!(router.sent, sent);
    let geometries = ported.checked.port_families().families();
    let mut at = at;
    for (class, ((geometry, draws), case)) in
        (geometries.iter().zip(draws).zip(&ported.cases)).enumerate()
    {
        let members = geometry.family.members();
        let slot = (members.iter())
            .position(|&relation| relation == RecordRelation::PortWrite)
            .unwrap();
        let bound = case.bound;
        let mut write =
            bound.written.unwrap() + draws.mu_prime.unwrap() * staged.literal.deltas[class];
        if let (Some(mu), Some(protected)) = (draws.mu, bound.protected) {
            write += mu * protected;
        }
        assert!(!write.is_zero());
        assert_eq!(events[at + slot], absorbed(write));
        let (z, w) = sent[class];
        assert_eq!(
            events[at + members.len()..at + members.len() + 2],
            [absorbed(z), absorbed(w)]
        );
        at += members.len() + 2;
    }
    at
}

// keep: (a) every one of the ten classes, multiply and inverse, links its live calls in one batch on the router's and the prefix's outputs
#[test]
fn all_ten_classes_link_for_mulmod_and_invmod() {
    let key = Key::xbigint();
    let classes: Vec<_> = (0..10)
        .map(|ordinal| Class {
            ordinal,
            live: 1 + ordinal % 3,
        })
        .collect();
    assert!(classes.iter().any(|class| class.flavour().is_inverse()));
    assert!(classes.iter().any(|class| !class.flavour().is_inverse()));
    let staged = staged(&key, &classes, 0, false);
    let ported = &staged.ported;
    let router = Router::honest(ported);
    assert_eq!(router.sent, literal_sent(ported, &router.draws));
    assert!(router
        .sent
        .iter()
        .all(|&(z, w)| !z.is_zero() && !w.is_zero()));
    let _claims = run(ported, &bounds(ported), &router).unwrap();
}

// keep: (c) an unprotected Xbigint-only batch draws μ′ and no μ, then absorbs written + μ′·c_Δ as each class's PortWrite target before its link targets
#[test]
fn xbigint_only_key_pins_the_unprotected_write_target_after_mu_prime() {
    let key = Key::xbigint();
    let staged = staged(&key, &writers(), 0, false);
    let ported = &staged.ported;
    let router = Router::honest(ported);
    let draws = parameters(ported, &router);
    assert!(draws
        .iter()
        .all(|draws| draws.mu.is_none() && draws.mu_prime.is_some()));
    assert!(ported
        .cases
        .iter()
        .all(|case| case.bound.protected.is_none()));
    let (events, _) = events(ported, &router);
    let start = parameters_start(&events, router.transcript().events().len());
    let parameters = (events[start..].iter())
        .take_while(|event| matches!(event, TranscriptEvent::Challenges(_)))
        .count();
    let mu_prime = |draws: &FamilyDraws| TranscriptEvent::Challenges(vec![draws.mu_prime.unwrap()]);
    assert!(draws
        .iter()
        .all(|draws| events[start..start + parameters].contains(&mu_prime(draws))));
    let _end = assert_inputs(&staged, &router, &draws, &events, start + parameters);
}

// keep: (c) on a protected M and Xbigint key both parties follow the batch schedule with the class links: the class draws and parameters, every target with each class's z_link and w_c last, one coefficient per member, then the sent fields
#[test]
fn protected_mixed_key_follows_the_core_transcript() {
    let key = Key::new(Configuration::RV64I.with(Addon::Xbigint).with(Addon::M));
    let staged = staged(&key, &writers(), 3, true);
    let ported = &staged.ported;
    let router = Router::honest(ported);
    let (events, proof) = events(ported, &router);
    let class_draws: Vec<_> = (router.links.classes.iter())
        .flat_map(|link| [link.record_bits, link.registers.len() + 1])
        .collect();
    let start = router.transcript().events().len();
    let [nonce] = router.nonces.0.as_slice() else {
        panic!("one nonce protects the class link draws");
    };
    assert_eq!(
        events[..2],
        [
            TranscriptEvent::Absorb(nonce.to_le_bytes().to_vec()),
            TranscriptEvent::Squeeze(WORD_BYTES),
        ]
    );
    let drawn: Vec<_> = (events[2..start].iter())
        .map(|event| match event {
            TranscriptEvent::Challenges(values) => values.len(),
            other => panic!("a class link draw, not {other:?}"),
        })
        .collect();
    assert_eq!(drawn, class_draws);
    let draws = parameters(ported, &router);
    assert!(draws
        .iter()
        .all(|draws| draws.mu.is_some() && draws.mu_prime.is_some()));
    let start = parameters_start(&events, start);
    let parameters = (events[start..].iter())
        .take_while(|event| matches!(event, TranscriptEvent::Challenges(_)))
        .count();
    let at = start + parameters;
    let end = assert_inputs(&staged, &router, &draws, &events, at);
    let mixing = &events[end..2 * end - at];
    assert!(mixing
        .iter()
        .all(|event| matches!(event, TranscriptEvent::Challenges(v) if v.len() == 1)));
    let outputs: Vec<_> = proof
        .body
        .fields
        .iter()
        .flatten()
        .map(|&field| absorbed(field))
        .collect();
    assert_eq!(events[events.len() - outputs.len()..], outputs);
}

// keep: (a) real MULMOD and INVMOD calls open the committed bytecode face
#[test]
fn committed_xbigint_only_program_proves_at_memory_bytecode() {
    let inverse = BigintFlavour::from_slot(0, true).unwrap();
    let words = [
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        asm::addi(5, 0, 1),
        asm::sd(10, 5, 0),
        MULMOD_CALL,
        inverse.word(),
        asm::jolt_success(),
    ];
    let Key { prepared, .. } = key(ProgramMode::Committed, &words);
    let Prepared {
        preprocessing,
        statement,
        witness,
    } = prepared;
    let (proof, mut logs) = wire_log::capture(|| {
        prove(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let counts = &header.counts().unwrap().counts;
    assert_eq!([counts[MULMOD], counts[INVMOD]], [1, 1]);
    let verifier = preprocessing.verifier();
    verify(VerifyRequest::bytes(
        verifier,
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let checked = inspect_checked(&proof, verifier, &statement).unwrap();
    assert!(checked.bytecode_view().unwrap().rows().is_none());
    let recorded = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        verifier,
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let events = recorded.events();
    let column = recorded
        .draws()
        .iter()
        .rev()
        .find(|draw| {
            draw.caller.file().ends_with("/src/transcript.rs") && draw.fields == LOG_SHEET_COLUMNS
        })
        .unwrap()
        .event;
    let sent = checked
        .port_families()
        .schedule()
        .fields
        .iter()
        .sum::<usize>();
    let log = logs.pop().unwrap();
    let outputs: Vec<_> = log
        .iter()
        .filter(|item| item.label == "memory.bytecode" && item.kind == "output")
        .rev()
        .take(sent)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|item| {
            absorbed(F128::from_raw(u128::from_le_bytes(
                proof[item.range.clone()].try_into().unwrap(),
            )))
        })
        .collect();
    let no_outputs: &[TranscriptEvent<F128>] = &[];
    assert_ne!(outputs.as_slice(), no_outputs);
    assert_eq!(events[column - outputs.len()..column], outputs);
    assert!(
        matches!(&events[column], TranscriptEvent::Challenges(v) if v.len() == LOG_SHEET_COLUMNS)
    );
    assert!(matches!(&events[column + 1], TranscriptEvent::Challenges(v) if v.len() == 1));
}

// keep: (c) a public Xbigint-only program draws no column point at either site
#[test]
fn public_xbigint_only_proof_omits_the_static_draw() {
    let words = [
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        MULMOD_CALL,
        asm::jolt_success(),
    ];
    let Key { prepared, .. } = key(ProgramMode::Public, &words);
    let Prepared {
        preprocessing,
        statement,
        witness,
    } = prepared;
    let (proof, mut logs) = wire_log::capture(|| {
        prove(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let key = preprocessing.verifier();
    let checked = inspect_checked(&proof, key, &statement).unwrap();
    assert!(checked.ports_present());

    let verified = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        key,
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let events = verified.events();
    let sent = checked
        .port_families()
        .schedule()
        .fields
        .iter()
        .sum::<usize>();
    let log = logs.pop().unwrap();
    let outputs: Vec<_> = log
        .iter()
        .filter(|item| item.label == "memory.bytecode" && item.kind == "output")
        .rev()
        .take(sent)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|item| {
            absorbed(F128::from_raw(u128::from_le_bytes(
                proof[item.range.clone()].try_into().unwrap(),
            )))
        })
        .collect();
    assert_ne!(outputs, [] as [TranscriptEvent<F128>; 0]);
    let parameters = verified
        .draws()
        .iter()
        .find(|draw| draw.caller.file().ends_with("reduce/ports/batch/draws.rs"))
        .unwrap()
        .event;
    assert!(events[parameters..]
        .windows(outputs.len())
        .any(|part| part == outputs));
    assert!(!verified.draws().iter().any(|draw| draw
        .caller
        .file()
        .ends_with("/src/transcript.rs")
        && draw.fields == LOG_SHEET_COLUMNS));
}

// keep: (e) moving one nonzero amount between the two writing classes' emitted c_Δ keeps their sum and fails reduce.ports
#[test]
fn moving_equal_amounts_between_two_class_delta_targets_rejects() {
    let key = Key::xbigint();
    let staged = staged(&key, &writers(), 0, false);
    let ported = &staged.ported;
    let router = Router::honest(ported);
    let mut bounds = bounds(ported);
    let _claims = run(ported, &bounds, &router).unwrap();
    let amount = F128::from_raw(0x5eed);
    for bound in &mut bounds {
        bound.residual = bound.residual.map(|residual| residual + amount);
    }
    assert_rejected(run(ported, &bounds, &router));
}

// keep: (e) a nonzero trace Inc at an inverse call enters the router's z_link through α_inc, which LinkAddr's base-only sum cannot meet
#[test]
fn a_nonzero_inc_on_an_inverse_rejects() {
    let key = Key::xbigint();
    let staged = staged(&key, &writers(), 0, false);
    let ported = &staged.ported;
    let call = ported.cases[1].records[1].cycle;
    let r_bit = ported.points.r_bit.clone();
    let router = Router::new(ported, transcript(), |cells| {
        cells[call].inc_link = lift(1, &r_bit).unwrap();
    });
    assert_rejected(run(ported, &bounds(ported), &router));
}

// keep: (e) a committed record whose base differs from the trace register at a live call fails LinkAddr, though its port members are bound to it
#[test]
fn a_wrong_base_at_a_live_record_rejects() {
    let key = Key::xbigint();
    let mut staged = staged(&key, &writers(), 0, false);
    let router = Router::honest(&staged.ported);
    let ported = &mut staged.ported;
    let geometry = &ported.checked.port_families().families()[0];
    let case = &mut ported.cases[0];
    let mut records = case.records.to_vec();
    records[2].bases[1] += 1;
    let after = writers()[0].records().1;
    let residual = case.bound.residual;
    case.bound = case.earlier.bind(&geometry.family, &records, after, false);
    case.bound.residual = residual;
    case.records = records.into();
    assert_rejected(run(ported, &bounds(ported), &router));
}

// keep: (e) a register that no longer holds its port's base at a live call moves the router's z_link off the committed records
#[test]
fn a_nonzero_register_update_rejects() {
    let key = Key::xbigint();
    let staged = staged(&key, &writers(), 0, false);
    let ported = &staged.ported;
    let call = ported.cases[0].records[1].cycle;
    let r_bit = ported.points.r_bit.clone();
    let router = Router::new(ported, transcript(), |cells| {
        cells[call].rd_pre_value += lift(8, &r_bit).unwrap();
    });
    assert_rejected(run(ported, &bounds(ported), &router));
}

// keep: (e) the bridge requires one coverage entry per placed class
#[test]
fn a_missing_class_coverage_rejects() {
    let key = Key::xbigint();
    let class = Class {
        ordinal: MULMOD_2,
        live: 1,
    };
    let staged = staged(&key, &[class], 0, false);
    let ported = &staged.ported;
    let placement = ported.checked.families().bigint_placement().unwrap();
    let (r_bit, r_3) = (&ported.points.r_bit, ported.points.r_3.as_ref().unwrap());
    let mut t = transcript();
    let phases = PhaseTable::for_phases([
        registration_phase(placement),
        record_phase(placement).unwrap(),
    ])
    .unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let registered = RegisteredBigint::register(placement, &[], (&mut t, &mut vectors)).unwrap();
    let cycle = BigintCycleValues {
        pushed: Vec::new(),
        inc: None,
        lane: F128::zero(),
        owned_tag: None,
        coverage: Vec::new(),
    };
    let Err(error) = registered.prepare(placement, &cycle, r_bit, r_3, (&mut t, &mut vectors))
    else {
        panic!("a class without its coverage entry was prepared");
    };
    assert!(
        matches!(
            &error,
            BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed {
                stage, reason
            }) if stage == "bitz.bridge" && reason == "bigint coverage count"
        ),
        "{error}"
    );
}
