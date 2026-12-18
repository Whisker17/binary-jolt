use std::error::Error;

use super::{split_phases, Phase, PhaseLoss};
use crate::{
    grinding::{BitzSite, PricedRow, RowSite},
    transcript::RecordedTranscript,
};
use binary_jolt_keccak::Phase as KeccakPhase;

fn names(site: RowSite) -> &'static [&'static str] {
    match site {
        RowSite::Keccak(phase) => match phase {
            KeccakPhase::InitialVector => &["KeccakInitial"],
            KeccakPhase::SliceVector => &["KeccakSlices"],
            KeccakPhase::Product { .. } => &["KeccakProduct"],
            KeccakPhase::PackSegment { .. }
            | KeccakPhase::Position { .. }
            | KeccakPhase::Beta { .. }
            | KeccakPhase::MiddleRound { .. }
            | KeccakPhase::InputPack { .. }
            | KeccakPhase::InputSlot { .. } => &["KeccakRound"],
            KeccakPhase::NativeLabel
            | KeccakPhase::NativeShape
            | KeccakPhase::OutputLanes
            | KeccakPhase::FirstScalar
            | KeccakPhase::Terminal { .. }
            | KeccakPhase::MiddleWord
            | KeccakPhase::Slices => &[],
        },
        RowSite::Bitz(site) => match site {
            BitzSite::PrimeProjection => &["IntegerPrime"],
            BitzSite::FqJoint => &["IntegerOuter"],
            BitzSite::FqOuter => &["IntegerOuterRound"],
            BitzSite::FqLambda => &["IntegerInner"],
            BitzSite::FqInner => &["IntegerInnerRound"],
            BitzSite::ExponentColumn | BitzSite::ExponentSlot => &["BitzExponentPoint"],
            BitzSite::ExponentRound { .. } => &["BitzExponentRound"],
            BitzSite::TickRound { .. } => &["BitzTickRound"],
            BitzSite::ExponentChild { .. } => &["BitzChildPoint"],
            BitzSite::EquationCombination => &["BitzCombination"],
            BitzSite::SparsePrologue => &["BitzSparse"],
            BitzSite::BinaryGather => &["BinaryGather"],
            BitzSite::Membership => &["Membership"],
            BitzSite::StraddleValue(_) => &["StraddleValue"],
            BitzSite::StraddleGather(_) => &["StraddleGather"],
            BitzSite::StraddleWeights => &["StraddleWeights"],
            BitzSite::BigintGather => &["BigintGather"],
            BitzSite::Gather => &["BitzGather"],
            BitzSite::RecordCoefficients
            | BitzSite::PointerCertificate
            | BitzSite::ColumnReadCoefficients => &["PointerCertificate"],
            BitzSite::AuxiliaryCommitSamples => &["WhirAuxiliaryCommit"],
            BitzSite::AuxiliarySamples { .. }
            | BitzSite::AuxiliaryBridge
            | BitzSite::AuxiliaryFold { .. }
            | BitzSite::AuxiliaryQueries { .. }
            | BitzSite::AuxiliaryBatch { .. }
            | BitzSite::AuxiliaryClosing => &["WhirAuxiliaryOpening"],
        },
    }
}

/// Compares executions, draws, bits and expected work with the independently
/// classified verifier tape. Returns the observed shortfalls in table order.
pub fn check_realized_rows(
    rows: &[PricedRow],
    recorded: &[Phase],
    prover: &RecordedTranscript,
) -> Result<Vec<(RowSite, u32)>, Box<dyn Error>> {
    let q = prover.script().integer_query.get().map(|&(_, q)| q);
    let mut phases = recorded.iter().filter(|phase| {
        let name = phase.name;
        name.starts_with("Keccak") && !matches!(name, "KeccakRecords" | "KeccakLow" | "KeccakTop")
            || name.starts_with("Integer")
            || name.starts_with("Bitz")
            || name.starts_with("WhirAuxiliary")
            || matches!(
                name,
                "Membership"
                    | "BinaryGather"
                    | "StraddleValue"
                    | "StraddleGather"
                    | "StraddleWeights"
                    | "BigintGather"
                    | "PointerCertificate"
            )
    });
    let mut shortfalls = Vec::new();
    for row in rows {
        let [name] = names(row.site) else {
            return Err(format!("no audit category for {:?}", row.site).into());
        };
        let realized = row.realize(q)?;
        let mut work = 0;
        let mut grinds = 0;
        let mut coordinates = 0;
        for _ in 0..row.executions {
            let run = phases
                .next()
                .ok_or_else(|| format!("missing {:?} ({name})", row.site))?;
            if run.name != *name {
                return Err(format!("expected {:?} ({name}), found {run:?}", row.site).into());
            }
            let required = match &run.loss {
                PhaseLoss::Algebraic { price } => price.required_bits,
                PhaseLoss::IntegerPrime { .. } | PhaseLoss::Whir { .. } => run.bits,
            };
            if (run.bits, required) != (realized.applied_bits, realized.required_bits) {
                return Err(format!("{:?} disagrees with {run:?}: {realized:?}", row.site).into());
            }
            coordinates += run.groups.iter().map(|group| group.elements).sum::<usize>();
            if run.bits > 0 {
                grinds += 1;
                work += 1u128 << run.bits;
            }
        }
        let _scheduled_coordinates =
            row.coordinates
                .realize(Some(coordinates))
                .map_err(|error| {
                    format!(
                        "{:?}: recorded {coordinates} coordinates, scheduled {:?}: {error}",
                        row.site, row.coordinates
                    )
                })?;
        if grinds != realized.positive_grinds() || work != realized.expected_hashes() {
            return Err(format!("{:?} counted {grinds} grinds and {work} hashes", row.site).into());
        }
        if realized.shortfall() != 0 {
            shortfalls.push((row.site, realized.shortfall()));
        }
    }
    if let Some(run) = phases.next() {
        return Err(format!("unpriced phase: {run:?}").into());
    }
    Ok(shortfalls)
}

pub(super) fn compare_recordings(
    prover: &RecordedTranscript,
    verifier: &RecordedTranscript,
) -> Result<(), Box<dyn Error>> {
    let phases = |recording: &RecordedTranscript| {
        Ok::<_, Box<dyn Error>>(
            split_phases(recording.events(), 0, recording.draws(), recording.grinds())?
                .into_iter()
                .map(|phase| {
                    (
                        phase.bits,
                        phase.draws.iter().map(|draw| draw.fields).sum::<usize>(),
                        phase.raw_bytes.iter().sum::<usize>(),
                    )
                })
                .collect::<Vec<_>>(),
        )
    };
    let prover_phases = phases(prover)?;
    let verifier_phases = phases(verifier)?;
    if prover_phases != verifier_phases {
        let index = prover_phases
            .iter()
            .zip(&verifier_phases)
            .position(|(p, v)| p != v)
            .unwrap_or_else(|| prover_phases.len().min(verifier_phases.len()));
        return Err(format!(
            "squeeze phase {index} (bits, fields, raw bytes): prover {:?}, verifier {:?}",
            prover_phases.get(index),
            verifier_phases.get(index),
        )
        .into());
    }
    if prover.script().integer_query.get() != verifier.script().integer_query.get() {
        return Err("prover and verifier disagree on the Fq entry or modulus".into());
    }
    Ok(())
}
