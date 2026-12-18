use super::*;
#[cfg(not(target_os = "zkvm"))]
use crate::proof::stream::ProofReads;
use crate::{
    advice::AdvicePolicy,
    error::BinaryJoltVerifierError,
    proof::{admit, Header},
    test_utils::transcript_inventory::prime_query,
    verifier::verify_stream,
    whir::merkle::MerkleScratch,
};
use std::cell::RefCell;

#[derive(Default)]
struct Observed {
    endpoint_fields: Option<usize>,
    #[cfg(not(target_os = "zkvm"))]
    nonce_bits: Vec<u32>,
}

impl Observed {
    fn check_nonces(&self, phases: &[Phase]) -> Result<(), Box<dyn Error>> {
        #[cfg(not(target_os = "zkvm"))]
        if !self.nonce_bits.iter().copied().eq(phases
            .iter()
            .map(|phase| phase.bits)
            .filter(|&bits| bits != 0))
        {
            return Err(
                "nonce difficulties differ between the wire reads and recorded phases".into(),
            );
        }
        #[cfg(target_os = "zkvm")]
        let _ = phases;
        Ok(())
    }
}

thread_local! {
    static MEMORY: RefCell<Option<Observed>> = const { RefCell::new(None) };
}

/// The endpoint span runs from the first hosted output through the last port output.
pub(crate) fn record_memory(start: Option<usize>, end: usize) {
    MEMORY.with_borrow_mut(|slot| {
        if let (Some(observed), Some(start)) = (slot.as_mut(), start) {
            observed.endpoint_fields = end
                .checked_sub(start)
                .filter(|len| len.is_multiple_of(F128::NUM_BYTES))
                .map(|len| len / F128::NUM_BYTES);
        }
    });
}

fn observe<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    header: &Header<'_>,
) -> Result<(RecordedTranscript, Observed), Box<dyn Error>> {
    struct Restore(Option<Observed>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MEMORY.set(self.0.take());
        }
    }
    let _restore = Restore(MEMORY.replace(Some(Observed::default())));
    let mut tape = None;
    let mut run = || {
        let (recorded, _) = verify_stream::<S, RecordedTranscript>(
            checked,
            header,
            None,
            &mut MerkleScratch::default(),
        )?;
        tape = Some(recorded);
        Ok::<_, BinaryJoltVerifierError>(())
    };
    #[cfg(not(target_os = "zkvm"))]
    let reads = ProofReads::capture(&mut run)?;
    #[cfg(target_os = "zkvm")]
    run()?;
    let observed = MEMORY.take().ok_or("missing memory recording")?;
    #[cfg(not(target_os = "zkvm"))]
    let observed = Observed {
        nonce_bits: reads
            .nonce_offsets()
            .map(|(_, bits)| u32::from(bits.get()))
            .collect(),
        ..observed
    };
    Ok((tape.ok_or("missing transcript")?, observed))
}

/// Compares the table's front-end phases with the independent draw classifier.
pub fn check_phase_table<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
    phases: &[Phase],
) -> Result<usize, Box<dyn Error>> {
    let (header, checked) = admit(proof, preprocessing, statement, AdvicePolicy::Permit, None)?;
    let (_, memory) = observe(&checked, &header)?;
    let table = PhaseTable::for_checked(&checked)?;
    let fields = memory
        .endpoint_fields
        .ok_or("missing Bytecode endpoint span")?;
    projection::check_memory_projection(&checked, fields, &table, phases)?;
    let gathers = phases.iter().filter(|p| p.name == "BinaryGather").count();
    let tables = checked.families().binary().len();
    if gathers != tables {
        return Err("incorrect number of binary gathers".into());
    }
    if phases
        .iter()
        .filter(|p| p.name == "BinaryColumnRead")
        .count()
        != tables
    {
        return Err("incorrect number of binary increment coefficients".into());
    }
    let mut after_ports = false;
    let mut runs = phases.iter().filter(|phase| {
        let covered = after_ports
            || matches!(
                phase.name,
                "F2" | "BigintRegistration"
                    | "Membership"
                    | "BinaryGather"
                    | "StraddleValue"
                    | "StraddleGather"
                    | "KeccakLow"
                    | "KeccakTop"
                    | "Link"
                    | "BigintRecord"
                    | "PointerCertificate"
                    | "Output"
                    | "RegisterRead"
                    | "RamProtect"
                    | "KeccakRecords"
                    | "BinaryRecords"
                    | "Ports"
            ) && (phase.name != "RamProtect" || phase.groups.iter().any(|group| group.modeled));
        after_ports = phase.name == "Ports";
        covered
    });
    let mut compared = 0;
    let mut previous = None;
    for (site, groups, bits) in table.phases() {
        if groups.is_empty()
            || groups
                .iter()
                .all(|group| matches!(group.kind, GroupKind::ColumnPoint { .. }))
        {
            continue;
        }
        let run = runs
            .next()
            .ok_or_else(|| format!("no recorded run for {site:?}"))?;
        let matched = match (site, run.name) {
            (Some(PhaseSite::KeccakLow), "KeccakLow")
            | (Some(PhaseSite::KeccakTop), "KeccakTop")
            | (Some(PhaseSite::F2), "F2")
            | (Some(PhaseSite::BigintRegistration), "BigintRegistration")
            | (Some(PhaseSite::Membership), "Membership")
            | (Some(PhaseSite::BinaryGather), "BinaryGather")
            | (Some(PhaseSite::StraddleValue(_)), "StraddleValue")
            | (Some(PhaseSite::StraddleGather(_)), "StraddleGather")
            | (Some(PhaseSite::Link), "Link")
            | (Some(PhaseSite::BigintRecord), "BigintRecord")
            | (Some(PhaseSite::PointerCertificate), "PointerCertificate")
            | (Some(PhaseSite::Output), "Output")
            | (Some(PhaseSite::RegisterRead), "RegisterRead")
            | (Some(PhaseSite::RamProtect), "RamProtect")
            | (Some(PhaseSite::KeccakRecords), "KeccakRecords")
            | (Some(PhaseSite::Ports), "Ports")
            | (Some(PhaseSite::BinaryRecords), "BinaryRecords") => true,
            (None, _) => previous == Some(PhaseSite::Ports),
            _ => false,
        };
        if matches!(run.name, "KeccakRecords" | "BinaryRecords")
            && run.groups.iter().skip(1).any(|group| !group.modeled)
        {
            return Err("native Bytecode coefficients must precede record draws".into());
        }
        let join = |kinds: Vec<GroupKind>| {
            let mut joined: Vec<GroupKind> = Vec::new();
            for kind in kinds {
                match (joined.last_mut(), kind) {
                    (Some(GroupKind::Linear { len: sum }), GroupKind::Linear { len })
                        if site == Some(PhaseSite::Ports) =>
                    {
                        *sum += len;
                    }
                    _ => joined.push(kind),
                }
            }
            joined
        };
        let got: Vec<_> = run
            .groups
            .iter()
            .filter(|group| group.modeled)
            .map(|group| {
                let len = group.elements;
                match group.kind {
                    Kind::Point => Ok(GroupKind::Point { len }),
                    Kind::PointWithDegree(degree)
                        if matches!(site, Some(PhaseSite::KeccakLow | PhaseSite::KeccakTop))
                            && degree == 2 * len as u64 =>
                    {
                        Ok(GroupKind::DoublePoint { len })
                    }
                    Kind::Linear => Ok(GroupKind::Linear { len }),
                    Kind::ColumnPoint => Ok(GroupKind::ColumnPoint { len }),
                    kind @ (Kind::PointWithDegree(_)
                    | Kind::Round(_)
                    | Kind::WhirPositions
                    | Kind::WhirFold
                    | Kind::WhirOutOfDomain
                    | Kind::WhirLambda
                    | Kind::WhirGamma
                    | Kind::WhirBridge
                    | Kind::PrimeSampler) => Err(format!("unexpected {kind:?} in {}", run.name)),
                }
            })
            .collect::<Result<_, _>>()?;
        let want = groups.iter().map(|group| group.kind).collect();
        let extra_draws = run
            .groups
            .iter()
            .filter(|group| !group.modeled)
            .map(|group| group.elements)
            .sum();
        let event = PricedEvent::phase(site, &groups, bits, extra_draws);
        if !matched || join(got) != join(want) || !event.matches_recorded(run) {
            return Err(format!(
                "table phase {site:?} {groups:?} at {bits:?} disagrees with {run:?}"
            )
            .into());
        }
        previous = site;
        compared += 1;
    }
    match runs.next() {
        Some(run) => Err(format!("recorded run {} has no table phase", run.name).into()),
        None => Ok(compared),
    }
}

pub struct Audit {
    pub phases: Vec<Phase>,
    pub native: DuplexEventInventory,
    pub fq: DuplexEventInventory,
    pub modulus: Option<u128>,
    pub whir: Option<(BitsGeometry, ParameterSet)>,
    pub initialization_bytes: Option<usize>,
}

/// Replays an honest proof in the production verifier, then prices its recorded phases.
pub fn record<S: BitsCommitmentScheme + 'static>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
) -> Result<Vec<Phase>, Box<dyn Error>> {
    record_with_prover(preprocessing, statement, proof, None)
}

/// Replays a proof and compares the prover and verifier transcript effects.
pub fn record_with_prover<S: BitsCommitmentScheme + 'static>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
    prover: Option<&RecordedTranscript>,
) -> Result<Vec<Phase>, Box<dyn Error>> {
    Ok(record_with_prover_inventory(preprocessing, statement, proof, prover)?.phases)
}

pub fn record_with_inventory<S: BitsCommitmentScheme + 'static>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
) -> Result<Audit, Box<dyn Error>> {
    record_with_prover_inventory(preprocessing, statement, proof, None)
}

pub fn record_with_prover_inventory<S: BitsCommitmentScheme + 'static>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
    prover: Option<&RecordedTranscript>,
) -> Result<Audit, Box<dyn Error>> {
    let (header, checked) = admit(proof, preprocessing, statement, AdvicePolicy::Permit, None)?;
    let (recorded, memory) = observe(&checked, &header)?;
    if let Some(prover) = prover {
        coverage::compare_recordings(prover, &recorded)?;
    }
    let initialization_bytes = recorded.initialization_bytes();
    let native = DuplexEventInventory::from_events(recorded.events())?;
    let mut whir = WhirSchedule::for_proof(&checked, &header)?;
    let main_whir = whir.geometry;
    let field = <BinaryJoltTranscript as FieldTranscript<F128>>::challenge_set();
    let mut keccak = keccak_rows(&checked)?.into_iter();
    let mut bigint_registration_pending = true;
    let mut classify = |events: &[_], offset, draws: &[_], grinds: &[_]| {
        split_phases(events, offset, draws, grinds)?
            .into_iter()
            .flat_map(native::logical_sites)
            .map(|phase| {
                let squeeze = phase.inventory(F128::NUM_BYTES);
                let mut classified = classify_native(
                    phase,
                    &checked,
                    field,
                    &mut keccak,
                    &mut bigint_registration_pending,
                    &mut whir,
                )?;
                classified.squeeze = squeeze;
                Ok(classified)
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()
    };
    let Some((shape, stream, joint)) = prime_query(&checked, &header)? else {
        let phases = classify(recorded.events(), 0, recorded.draws(), recorded.grinds())?;
        if keccak.next().is_some() {
            return Err("missing Keccak phases".into());
        }
        whir.finish()?;
        memory.check_nonces(&phases)?;
        return Ok(Audit {
            phases,
            native,
            fq: DuplexEventInventory::default(),
            modulus: None,
            whir: main_whir,
            initialization_bytes,
        });
    };

    let layout = &shape.layout;
    // The existing session recorder uses the unwrapped native state for the Fq PIOP.
    // Replay only that subprotocol from its recorded entry and splice its effects back in.
    let events = recorded.events();
    let modulus @ (end, q) = recorded
        .script()
        .integer_query
        .get()
        .copied()
        .ok_or("missing Fq entry")?;
    let (before, after) = events
        .split_at_checked(end)
        .ok_or("prime setup past end of tape")?;
    let draw_split = recorded.draws().partition_point(|draw| draw.event < end);
    let grind_split = recorded.grinds().partition_point(|grind| grind.event < end);
    let (draws, later_draws) = recorded
        .draws()
        .split_at_checked(draw_split)
        .ok_or("draw split")?;
    let (grinds, later_grinds) = recorded
        .grinds()
        .split_at_checked(grind_split)
        .ok_or("grind split")?;
    let mut phases = classify(before, 0, draws, grinds)?;
    let (fq_phases, fq) =
        replay_prime_query(&recorded, modulus, layout, stream, joint, |transcript| {
            #[cfg(feature = "prover")]
            if let Some(prover) = prover {
                let grinds = prover
                    .script()
                    .integer_grinds
                    .get()
                    .ok_or("missing prover Fq recording")?;
                if !grinds.iter().copied().eq(transcript
                    .grinds()
                    .iter()
                    .map(|grind| grind.bits)
                    .filter(|&bits| bits != 0))
                {
                    return Err(
                        "prover and verifier recorded different prime-field grind prices".into(),
                    );
                }
            }
            let field = <BinaryJoltTranscript as FieldTranscript<Residue<'_>>>::challenge_set();
            let events = transcript.events();
            let inventory = DuplexEventInventory::from_prime_events(events)?;
            let inner_at = outer_terminal(events, layout)?;
            let phases = split_phases(events, 0, transcript.draws(), transcript.grinds())?
                .into_iter()
                .map(|phase| {
                    let squeeze = phase.inventory(
                        Residue::challenge_bytes(1).ok_or("prime challenge size overflow")?,
                    );
                    let mut classified = classify_prime(phase, layout, inner_at, field)?;
                    classified.squeeze = squeeze;
                    Ok(classified)
                })
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            Ok((phases, inventory))
        })?;
    phases.extend(fq_phases);
    phases.extend(classify(after, end, later_draws, later_grinds)?);
    if keccak.next().is_some() {
        return Err("missing Keccak phases".into());
    }
    whir.finish()?;
    memory.check_nonces(&phases)?;
    Ok(Audit {
        phases,
        native,
        fq,
        modulus: Some(q),
        whir: main_whir,
        initialization_bytes,
    })
}
