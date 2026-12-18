//! Keccak routing, GKR event rows and observed challenge costs.

use super::*;

pub(super) fn keccak_rows<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
) -> Result<Vec<(ChallengeRow, usize)>, Box<dyn Error>> {
    let plan = checked.chains()?;
    let Some(shape) = plan.keccak_shape() else {
        return Ok(Vec::new());
    };
    keccak_challenges(&event_schedule_with_ticks(shape, plan.ticked_keccak())?)
}

fn keccak_challenges(events: &[KeccakEvent]) -> Result<Vec<(ChallengeRow, usize)>, Box<dyn Error>> {
    let mut rows = Vec::<(ChallengeRow, usize)>::new();
    for event in events {
        if let Some(row) = event.challenge_row() {
            rows.push((row, 1));
        } else if matches!(
            event.action,
            Action::Sample {
                coordinate: 1..,
                ..
            }
        ) {
            let (row, count) = rows
                .last_mut()
                .ok_or("Keccak vector has no initial coordinate")?;
            if row.phase != event.phase {
                return Err("Keccak coordinate belongs to an earlier phase".into());
            }
            *count += 1;
        }
    }
    Ok(rows)
}

/// Routing points before the native Keccak proof.
pub(super) fn visit_keccak_routing(
    native: KeccakNative,
    mut visit: impl FnMut(BinaryPhase),
) -> Result<(), Box<dyn Error>> {
    for phase in Routing::native_phases(native) {
        let absorbed = match phase.site {
            PhaseSite::KeccakLow if native.m() == 0 => 27,
            PhaseSite::KeccakLow => 0,
            PhaseSite::KeccakTop => 54,
            PhaseSite::F2
            | PhaseSite::Output
            | PhaseSite::BigintRegistration
            | PhaseSite::Membership
            | PhaseSite::BinaryGather
            | PhaseSite::StraddleValue(_)
            | PhaseSite::StraddleGather(_)
            | PhaseSite::Link
            | PhaseSite::BigintRecord
            | PhaseSite::PointerCertificate
            | PhaseSite::RegisterRead
            | PhaseSite::RamProtect
            | PhaseSite::BinaryRecords
            | PhaseSite::KeccakRecords
            | PhaseSite::Ports => return Err("unexpected Keccak routing site".into()),
        };
        visit(BinaryPhase::new(
            phase::loss(&phase.groups),
            phase.elements(),
            absorbed,
        )?);
    }
    Ok(())
}

pub(super) fn classify_keccak(
    phase: SqueezePhase<'_>,
    schedule: &mut impl Iterator<Item = (ChallengeRow, usize)>,
) -> Result<Phase, Box<dyn Error>> {
    let (row, count) = schedule.next().ok_or("extra Keccak phase")?;
    let is_product = matches!(row.phase, KeccakPhase::Product { .. });
    let loss = u64::try_from(row.degree)? + u64::from(is_product && count == 3);
    let (name, kind, field) = match row.phase {
        KeccakPhase::InitialVector => (
            "KeccakInitial",
            Kind::PointWithDegree(u64::try_from(row.degree)?),
            ChallengeSetSize::power_of_two(128),
        ),
        KeccakPhase::SliceVector => (
            "KeccakSlices",
            Kind::Point,
            ChallengeSetSize::power_of_two(128),
        ),
        KeccakPhase::Product { .. } => (
            "KeccakProduct",
            Kind::Round(loss),
            ChallengeSetSize::from_limbs([0, u64::MAX, 0, 0]),
        ),
        KeccakPhase::PackSegment { .. }
        | KeccakPhase::Position { .. }
        | KeccakPhase::Beta { .. }
        | KeccakPhase::MiddleRound { .. }
        | KeccakPhase::InputPack { .. }
        | KeccakPhase::InputSlot { .. } => (
            "KeccakRound",
            Kind::Round(u64::try_from(row.degree)?),
            ChallengeSetSize::power_of_two(128),
        ),
        KeccakPhase::NativeLabel
        | KeccakPhase::NativeShape
        | KeccakPhase::OutputLanes
        | KeccakPhase::FirstScalar
        | KeccakPhase::Terminal { .. }
        | KeccakPhase::MiddleWord
        | KeccakPhase::Slices => return Err("Keccak message listed as a draw".into()),
    };
    let draws = phase.draws.len();
    if !phase.raw_bytes.is_empty()
        || !phase.draws.iter().all(|draw| {
            draw.fields == 1
                && draw
                    .caller
                    .file()
                    .ends_with("binary-jolt-keccak/src/wrapper.rs")
        })
        || if is_product {
            !(count..count + MAX_PRODUCT_DRAWS).contains(&draws)
        } else {
            draws != count
        }
    {
        return Err(format!("unexpected Keccak transcript at {:?}", row.phase).into());
    }
    let audit = layout_phase(name, vec![group(kind, draws, 0)], phase.bits, field)?;
    if audit.bits != row.bits {
        return Err(format!(
            "Keccak {:?} checked {} bits, scheduled {}",
            row.phase, audit.bits, row.bits
        )
        .into());
    }
    if !matches!(&audit.loss, PhaseLoss::Algebraic { price } if price.loss == loss) {
        return Err(format!("Keccak loss and degree disagree at {:?}", row.phase).into());
    }
    Ok(audit)
}
