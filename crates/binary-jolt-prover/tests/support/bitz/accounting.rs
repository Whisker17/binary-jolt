//! Reconciles a proof's transcript, grind sites and draws with the planned inventory.
use binary_jolt_keccak::WRAPPER_LABEL;
use binary_jolt_planner::bitz_inventory::{Event, Inventory, Site};
use binary_jolt_transcript::inspect_prover_lane_work;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::bitz::{
    placement::commit_preamble,
    plan::{BitzPlan, BitzVersion},
    prime,
    sparse::PROLOGUE_TAG,
};
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry};
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::grinding::{BitzSite, PhasePrice, PhaseSite, PhaseTable, RowSite};
use binary_jolt_verifier::proof::{
    inspect,
    stream::{ProofReads, ReadSection},
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, RecordedTranscript};
use binary_jolt_verifier::whir::{params::TERMINAL_CLOSING_BITS, WhirBits};
use jolt_transcript::{BytesMsg, Encoding, KeepChallenges, ScriptedTranscript, TranscriptEvent};

use super::{checked as checked_inputs, replay, Prepared};

fn absorbed<F>(events: &[TranscriptEvent<F>]) -> u64 {
    events
        .iter()
        .map(|event| match event {
            TranscriptEvent::Absorb(bytes) => bytes.len() as u64,
            TranscriptEvent::Squeeze(_) | TranscriptEvent::Challenges(_) => 0,
        })
        .sum()
}

fn expected_hashes(bits: u32) -> u128 {
    Event {
        site: Site::FqJoint,
        bits,
        count: 1,
    }
    .expected_hashes()
    .unwrap()
}

fn spartan_start(transcript: &RecordedTranscript) -> usize {
    let tau = transcript
        .draws()
        .iter()
        .find(|draw| {
            let file = draw.caller.file();
            file.ends_with("grinding/vector.rs") || file.ends_with("grinding/vector/stream.rs")
        })
        .unwrap();
    let grind = transcript
        .grinds()
        .iter()
        .find(|g| g.event + 2 == tau.event && g.bits != 0)
        .unwrap();
    grind.event
}

fn auxiliary_start(transcript: &RecordedTranscript, reads: &ProofReads) -> Option<usize> {
    let _ = reads.section_start(ReadSection::AuxiliaryOpening)?;
    let nonces = reads
        .nonce_sites()
        .filter(|(section, _, _)| *section == ReadSection::AuxiliaryOpening)
        .count();
    Some(
        transcript
            .grinds()
            .iter()
            .rev()
            .filter(|g| g.bits != 0)
            .nth(nonces - 1)
            .unwrap()
            .event,
    )
}

fn planned_bits(inventory: &Inventory, keep: impl Fn(Site) -> bool) -> Vec<u32> {
    inventory
        .events()
        .iter()
        .filter(|event| event.bits != 0 && keep(event.site))
        .flat_map(|event| std::iter::repeat_n(event.bits, event.count))
        .collect()
}

fn actual_bits(transcript: &RecordedTranscript, start: usize, end: usize) -> Vec<u32> {
    transcript
        .grinds()
        .iter()
        .filter(|site| site.bits != 0 && (start..end).contains(&site.event))
        .map(|site| site.bits)
        .collect()
}

/// Fq PIOP transcript accounting: absorbed bytes, grind hashes and protected sites.
#[derive(Default)]
struct FqAccounting {
    bytes: u64,
    hashes: u128,
    sites: usize,
}

/// Replays the Fq PIOP on the verifier's prefix and checks its rounds, grind
/// sites and absorbed bytes against the selected schedule.
fn fq_accounting(
    checked: &CheckedInputs<'_, WhirBits>,
    native: &[u8],
    log: &[Item],
    selected: Option<&BitzPlan>,
) -> FqAccounting {
    let mut accounting = FqAccounting::default();
    let Some(selected) = selected else {
        return accounting;
    };
    let layout = checked.prepared_integer().unwrap().layout().unwrap();
    let header = inspect(native, checked.preprocessing(), checked.statement()).unwrap();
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
    let mut prefix =
        commit_preamble::<WhirBits, BinaryJoltTranscript>(checked, header.parameter_set()).unwrap();
    let _ = WhirBits::verify_commit(
        checked.preprocessing().scheme(),
        checked.preprocessing().hash_suite(),
        geometry,
        checked.trace_opening(),
        &commitment,
        &mut prefix,
    )
    .unwrap();
    let modulus = prime::verify(
        &mut prefix,
        selected.schedule.prime,
        &BitzVersion::DEFAULT.sampler,
        stream
            .nonce(GrindBits::new(
                checked
                    .prepared_integer()
                    .unwrap()
                    .prime_nonce_bits()
                    .unwrap(),
            ))
            .unwrap(),
    )
    .unwrap();
    modulus
        .with_lease(|fq| {
            let before = inspect_prover_lane_work(&prefix);
            let mut recorded = ScriptedTranscript::scripted_by(prefix, KeepChallenges);
            stream
                .replay_integer_piop(&fq, layout, &mut recorded)
                .unwrap();
            let claims_at = log
                .iter()
                .find(|i| i.label == "integer.piop.claims")
                .unwrap()
                .range
                .start;
            let rounds_in = |outer| {
                log.iter()
                    .filter(|i| {
                        i.label == "integer.piop.round" && (i.range.start < claims_at) == outer
                    })
                    .count()
                    / 2
            };
            let rounds = rounds_in(true) + rounds_in(false);
            assert_eq!(rounds_in(true) as u64, selected.schedule.sites.outer_rounds);
            assert_eq!(
                rounds_in(false) as u64,
                selected.schedule.sites.inner_rounds
            );
            let priced = selected
                .schedule
                .prime
                .fq_grind(selected.schedule.sites, fq.modulus().value())
                .unwrap();
            let expected = [
                (priced.joint, 1),
                (priced.outer, selected.schedule.sites.outer_rounds),
                (priced.lambda, 1),
                (priced.inner, selected.schedule.sites.inner_rounds),
            ]
            .into_iter()
            .flat_map(|(bits, count)| std::iter::repeat_n(u32::from(bits), count as usize))
            .collect::<Vec<_>>();
            assert_eq!(
                recorded
                    .grinds()
                    .iter()
                    .map(|site| site.bits)
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(recorded.grinds().len(), rounds + 2);
            accounting.sites = recorded
                .grinds()
                .iter()
                .filter(|site| site.bits != 0)
                .count();
            accounting.hashes = recorded
                .grinds()
                .iter()
                .map(|site| expected_hashes(site.bits))
                .sum();
            accounting.bytes = absorbed(recorded.events());
            assert_eq!(
                accounting.bytes as usize,
                32 * rounds + 16 * (3 * layout.equation_slots() + 1) + 8 * accounting.sites
            );
            assert_eq!(
                recorded.events().len(),
                4 + 2 * rounds + 2 * accounting.sites
            );
            assert_eq!(
                inspect_prover_lane_work(recorded.inner()).absorbed_bytes - before.absorbed_bytes,
                accounting.bytes
            );
        })
        .unwrap();
    accounting
}

/// The actual-q Fq grinding stays within the lower-prime reservation.
fn check_fq_reservation(inventory: &Inventory, fq: &FqAccounting) {
    let reserved_fq = inventory
        .events()
        .iter()
        .filter(|event| {
            matches!(
                event.site,
                Site::FqJoint | Site::FqOuter | Site::FqLambda | Site::FqInner
            )
        })
        .map(|event| event.expected_hashes().unwrap())
        .sum::<u128>();
    let planned_fq_sites = inventory
        .events()
        .iter()
        .filter(|event| {
            matches!(
                event.site,
                Site::FqJoint | Site::FqOuter | Site::FqLambda | Site::FqInner
            ) && event.bits != 0
        })
        .map(|event| event.count)
        .sum::<usize>();
    assert_eq!(fq.sites, planned_fq_sites, "protected Fq site count");
    assert!(
        fq.hashes <= reserved_fq,
        "actual-q grinding exceeds the lower-prime upper bound"
    );
}

/// The prover's protected grind sites match the inventory in the integer
/// prelude and the auxiliary opening.
fn check_grind_sites(
    inventory: &Inventory,
    table: &PhaseTable,
    transcript: &RecordedTranscript,
    shared_ticks: bool,
    reads: &ProofReads,
) {
    let spartan = spartan_start(transcript);
    let keccak = transcript.events().iter().position(|event| {
        matches!(event, TranscriptEvent::Absorb(bytes) if
            bytes.windows(WRAPPER_LABEL.len()).any(|label| label == WRAPPER_LABEL))
    });
    if let Some(keccak) = keccak {
        assert!(keccak < spartan, "Keccak runs before spartan.outer");
    }
    let keccak_points = || {
        table.phases().filter_map(|(site, _, bits)| {
            matches!(site, Some(PhaseSite::KeccakLow | PhaseSite::KeccakTop))
                .then(|| bits.map(|bits| u32::from(bits.get())))
                .flatten()
        })
    };
    let (prelude, end) = if shared_ticks {
        let mut prelude = Vec::new();
        let mut points = Some(keccak_points());
        for row in table.priced_rows() {
            if matches!(row.site, RowSite::Keccak(_)) {
                prelude.extend(points.take().into_iter().flatten());
            }
            let bits = match (row.site, row.price) {
                (RowSite::Bitz(BitzSite::Membership | BitzSite::PointerCertificate), _) => break,
                (
                    _,
                    PhasePrice::IntegerPrime { applied_bits, .. }
                    | PhasePrice::Field { applied_bits, .. },
                ) => applied_bits,
                _ => 0,
            };
            if bits != 0 {
                prelude.extend(std::iter::repeat_n(bits, row.executions));
            }
        }
        (prelude, spartan)
    } else {
        let mut prelude = planned_bits(inventory, |site| {
            matches!(
                site,
                Site::PrimeProjection
                    | Site::ExponentColumn
                    | Site::ExponentSlot
                    | Site::ExponentRound { .. }
                    | Site::ExponentChild { .. }
            )
        });
        prelude.extend(keccak_points());
        let sparse = planned_bits(inventory, |site| site == Site::SparsePrologue);
        if let Some(keccak) = keccak {
            assert!(
                actual_bits(transcript, keccak, spartan).ends_with(&sparse),
                "the sparse prologue ends the phases before spartan.outer"
            );
        } else {
            prelude.extend(sparse);
        }
        (prelude, keccak.unwrap_or(spartan))
    };
    assert_eq!(
        actual_bits(transcript, 0, end),
        prelude,
        "protected sites before the Keccak wrapper or spartan.outer"
    );
    if let Some(start) = auxiliary_start(transcript, reads) {
        assert_eq!(
            actual_bits(transcript, start, transcript.events().len()),
            planned_bits(inventory, |site| matches!(
                site,
                Site::AuxiliaryBridge
                    | Site::AuxiliaryFold { .. }
                    | Site::AuxiliaryQueries { .. }
                    | Site::AuxiliaryBatch { .. }
                    | Site::AuxiliaryClosing
            )),
            "auxiliary opening protected sites"
        );
    }
}

fn planned_count(inventory: &Inventory, site: Site) -> usize {
    inventory
        .events()
        .iter()
        .filter(|event| event.site == site)
        .map(|event| event.count)
        .sum()
}

/// The verifier's out-of-domain draws per auxiliary opening level match the
/// inventory and the samples the opening sends.
fn check_aux_samples(
    verifier: &RecordedTranscript,
    inventory: &Inventory,
    proof: &[u8],
    reads: &ProofReads,
) {
    let start = auxiliary_start(verifier, reads).unwrap();
    for (level, (range, values)) in reads.auxiliary_samples().enumerate() {
        let root = &proof[range];
        let root_at = verifier
            .events()
            .iter()
            .enumerate()
            .skip(start)
            .find_map(|(index, event)| {
                matches!(event,
                        TranscriptEvent::Absorb(bytes) if bytes.as_slice() == root)
                .then_some(index)
            })
            .unwrap();
        // The root and overflow precede the sample points; answers end that run.
        let samples = verifier
            .events()
            .iter()
            .skip(root_at + 2)
            .map_while(|event| match event {
                TranscriptEvent::Challenges(fields) => Some(fields.len()),
                _ => None,
            })
            .sum::<usize>();
        assert_eq!(samples, values);
        assert_eq!(
            samples,
            planned_count(inventory, Site::AuxiliarySamples { level: level + 1 })
        );
    }
}

/// Reconciles coverage and opening draws with the inventory, and checks that
/// the auxiliary coefficients are drawn in the sparse prologue.
fn check_draws(
    verifier: &RecordedTranscript,
    inventory: &Inventory,
    checked: &CheckedInputs<'_, WhirBits>,
    proof: &[u8],
    reads: &ProofReads,
    log: &[Item],
) {
    let draws_at = |file: &str| {
        verifier
            .draws()
            .iter()
            .filter(|draw| draw.caller.file().ends_with(file))
            .map(|draw| draw.fields)
            .sum::<usize>()
    };
    let table = PhaseTable::for_checked(checked).unwrap();
    let coordinates = |site| {
        table
            .priced_rows()
            .iter()
            .map(|row| {
                let shared = row
                    .shared
                    .iter()
                    .filter(|&&(shared, _)| shared == site)
                    .map(|&(_, width)| width)
                    .sum::<usize>();
                if row.site == RowSite::Bitz(site) {
                    row.coordinates.realize(None).unwrap()
                        - row.shared.iter().map(|&(_, width)| width).sum::<usize>()
                } else {
                    shared
                }
            })
            .sum::<usize>()
    };
    assert_eq!(
        draws_at("/bitz/bridge/classes.rs"),
        coordinates(BitzSite::Membership)
    );
    let tag = BytesMsg(PROLOGUE_TAG).encode();
    let prologue = verifier.events().iter().position(
        |event| matches!(event, TranscriptEvent::Absorb(bytes) if bytes.as_slice() == tag.as_ref()),
    );
    assert_eq!(
        usize::from(prologue.is_some()),
        planned_count(inventory, Site::SparsePrologue)
    );
    let auxiliary_coefficients = verifier
        .draws()
        .iter()
        .filter(|draw| draw.caller.file().ends_with("/bitz/auxiliary/reduce.rs"))
        .collect::<Vec<_>>();
    let has_auxiliary = reads.section_start(ReadSection::AuxiliaryOpening).is_some();
    assert_eq!(
        has_auxiliary,
        checked.prepared_integer().unwrap().auxiliary().is_some()
    );
    assert_eq!(auxiliary_coefficients.len(), usize::from(has_auxiliary));
    if let [draw] = auxiliary_coefficients.as_slice() {
        assert!(draw.event > prologue.unwrap());
        assert!(draw.event < spartan_start(verifier));
    }
    let commit_samples = log
        .iter()
        .find(|item| item.label == "bitz.auxiliary")
        .map_or(0, |root| {
            let (query, _) = *verifier.script().integer_query.get().unwrap();
            let start = query + verifier.events()[query..].iter().position(|e|
            matches!(e,TranscriptEvent::Absorb(bytes) if *bytes == proof[root.range.clone()])
        ).unwrap();
            let partials = TranscriptEvent::Absorb(
                log.iter()
                    .filter(|i| i.label == "bitz.partial")
                    .flat_map(|i| proof[i.range.clone()].iter().copied())
                    .collect(),
            );
            let end = start
                + verifier.events()[start..]
                    .iter()
                    .position(|e| *e == partials)
                    .unwrap();
            verifier
                .draws()
                .iter()
                .filter(|draw| (start..end).contains(&draw.event))
                .map(|draw| draw.fields)
                .sum::<usize>()
        });
    assert_eq!(
        commit_samples,
        planned_count(inventory, Site::AuxiliaryCommitSamples)
    );
    if has_auxiliary {
        check_aux_samples(verifier, inventory, proof, reads);
    }
    let actual_gathers = draws_at("/bitz/bridge/verify.rs");
    let actual_coefficients =
        draws_at("/bitz/bridge/coverage.rs") - coordinates(BitzSite::PointerCertificate);
    assert_eq!(
        (actual_gathers, actual_coefficients),
        (
            planned_count(inventory, Site::Gather),
            planned_count(inventory, Site::RecordCoefficients)
        ),
        "composed Gather and RecordCoefficients scalar inventory"
    );
}

pub(super) fn check(
    prepared: &Prepared,
    native: &[u8],
    log: &[Item],
    transcript: &RecordedTranscript,
) {
    let checked = checked_inputs(prepared, native);
    let selected = checked.prepared_integer().unwrap().plan().cloned();
    let inventory = Inventory::for_descriptor(checked.families())
        .unwrap()
        .unwrap();
    let fq = fq_accounting(&checked, native, log, selected.as_ref());
    let lane = inspect_prover_lane_work(transcript.inner());
    assert_eq!(
        lane.absorbed_bytes,
        transcript.initialization_bytes().unwrap() as u64
            + absorbed(transcript.events())
            + fq.bytes
    );
    check_fq_reservation(&inventory, &fq);
    let table = PhaseTable::for_checked(&checked).unwrap();
    let mut recorded = None;
    let reads = ProofReads::capture(|| {
        recorded = Some(replay::<RecordedTranscript>(prepared, native)?);
        Ok(())
    })
    .unwrap();
    let verifier = recorded.unwrap();
    assert_eq!(
        verifier.grinds().last().map(|site| site.bits),
        Some(TERMINAL_CLOSING_BITS),
        "the last opening ends on the terminal site"
    );
    check_grind_sites(
        &inventory,
        &table,
        transcript,
        checked.chains().unwrap().has_shared_ticks(),
        &reads,
    );
    check_draws(&verifier, &inventory, &checked, native, &reads, log);
}
