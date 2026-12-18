use std::collections::BTreeMap;

use binary_jolt_arith::{Layout, MAX_LOG_SHEETS};
use binary_jolt_verifier::{
    continuation::Role, grinding::PhaseSite, test_utils::grind_audit::native_read_phases,
};

use super::{
    field_bound, image_phases, layouts, price_native_entry, CellError, CellInventory, PhaseTable,
    PlanEntry, PricedPhase, RoundBatch, SegmentEnvelope, IMAGE_EXPONENTS, MAX_LOG_K_RAM,
    MIN_LOG_K_RAM,
};

/// Native spans separated at the insertion points of the hosted schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Span {
    Outer,
    SlotMix,
    Slots,
    CycleMix,
    Cycles,
    Ingress { outgoing: bool },
    Read { outgoing: bool, pairs: bool },
    Image,
    Column,
    SheetFold(usize),
    ValueCoefficients,
    Value,
    Bytecode,
    ReductionMix,
    Reduction,
}

pub(crate) struct Native(BTreeMap<Span, SegmentEnvelope>);

type Parts = BTreeMap<Span, Vec<PricedPhase>>;

const COLUMN: PricedPhase = (0, 1);

fn sheet_fold(log_sheets: usize) -> Vec<PricedPhase> {
    vec![COLUMN; log_sheets + 1]
}

fn batch_phases(trace: usize, b: usize, a: usize) -> Result<Parts, CellError> {
    let table = PhaseTable::new(trace, b, a, None).map_err(|_| CellError::MissingCoverage)?;
    let mut parts = Parts::new();
    for entry in table.entries() {
        let span = match entry {
            PlanEntry::Phase {
                site: Some(PhaseSite::F2),
                ..
            } => Span::Outer,
            PlanEntry::Phase {
                site: Some(PhaseSite::Output),
                ..
            } => continue,
            PlanEntry::Rounds { batch, .. } => match batch {
                RoundBatch::Outer => Span::Outer,
                RoundBatch::Slots => Span::Slots,
                RoundBatch::Cycles => Span::Cycles,
                RoundBatch::Read => continue,
                RoundBatch::Value => Span::Value,
                RoundBatch::Bytecode => Span::Bytecode,
                RoundBatch::Reduction => Span::Reduction,
                _ => return Err(CellError::MissingCoverage),
            },
            PlanEntry::Phase { .. } => return Err(CellError::MissingCoverage),
        };
        let mixing = match span {
            Span::Slots => Some(Span::SlotMix),
            Span::Cycles => Some(Span::CycleMix),
            Span::Reduction => Some(Span::ReductionMix),
            Span::Value => Some(Span::ValueCoefficients),
            _ => None,
        };
        let mut prelude = Vec::new();
        price_native_entry(
            entry,
            parts.entry(span).or_default(),
            mixing.map(|_| &mut prelude),
        );
        if let Some(mix) = mixing {
            parts.entry(mix).or_default().extend(prelude);
        }
    }
    Ok(parts)
}

// The outgoing register and complete RAM update residuals are affine in each
// hosted coordinate. The hosted degree bounds joint success, including the
// change in degree for a live Xgf128 pair.
fn read_phases(trace: usize, a: usize) -> Result<Parts, CellError> {
    let layout = Layout::new(1, a, 0).map_err(|_| CellError::MissingCoverage)?;
    let mut parts = Parts::new();
    for role in [Role::Single, Role::First] {
        let outgoing = role.has_output();
        for pairs in [false, true] {
            let (ingress, rounds) = native_read_phases(trace, &layout, role, pairs)
                .map_err(|_| CellError::MissingCoverage)?;
            if !pairs {
                for event in ingress {
                    let price = event.price.ok_or(CellError::MissingCoverage)?;
                    parts
                        .entry(Span::Ingress { outgoing })
                        .or_default()
                        .push((price.checked_bits, price.loss));
                }
            }
            let batch = parts.entry(Span::Read { outgoing, pairs }).or_default();
            batch.push((0, 1));
            batch.extend(rounds.into_iter().map(|round| (round.bits, round.loss)));
        }
    }
    Ok(parts)
}

impl Native {
    pub(crate) fn get(&self, span: Span) -> Result<&SegmentEnvelope, CellError> {
        self.0.get(&span).ok_or(CellError::MissingCoverage)
    }

    pub(crate) fn new(trace: usize) -> Result<Self, CellError> {
        let mut alternatives = BTreeMap::<Span, Vec<SegmentEnvelope>>::new();
        let mut add = |span, phases| -> Result<(), CellError> {
            let bound = SegmentEnvelope::from_bound(field_bound(phases), CellInventory::default())?;
            if let Span::Read {
                outgoing,
                pairs: false,
            } = span
            {
                // A configuration enabling Xgf128 can also have no live pair.
                alternatives
                    .entry(Span::Read {
                        outgoing,
                        pairs: true,
                    })
                    .or_default()
                    .push(bound.clone());
            }
            alternatives.entry(span).or_default().push(bound);
            Ok(())
        };
        for (b, a) in layouts() {
            for (span, phases) in batch_phases(trace, b, a)? {
                add(span, phases)?;
            }
        }
        for a in MIN_LOG_K_RAM..=MAX_LOG_K_RAM {
            for (span, phases) in read_phases(trace, a)? {
                add(span, phases)?;
            }
        }
        for m in IMAGE_EXPONENTS {
            add(Span::Image, image_phases(m))?;
        }
        add(Span::Column, vec![COLUMN])?;
        for sheets in 0..=MAX_LOG_SHEETS {
            add(Span::SheetFold(sheets), sheet_fold(sheets))?;
        }
        alternatives
            .into_iter()
            .map(|(span, choices)| Ok((span, SegmentEnvelope::envelope(choices)?)))
            .collect::<Result<_, _>>()
            .map(Self)
    }

    #[cfg(test)]
    pub(crate) fn realization(
        trace: usize,
        b: usize,
        a: usize,
        m: Option<u32>,
        committed_sheets: usize,
    ) -> Result<Parts, CellError> {
        use binary_jolt_arith::family::segments::has_growth;
        use binary_jolt_verifier::test_utils::grind_audit::column_phases;

        let layout = Layout::new(b, a, 0).map_err(|_| CellError::MissingCoverage)?;
        let mut parts = batch_phases(trace, b, a)?;
        parts.extend(read_phases(trace, a)?);
        if let Some(m) = m {
            let _ = parts.insert(Span::Image, image_phases(m));
        }
        let _ = parts.insert(Span::Column, vec![COLUMN]);
        let closing = if has_growth(committed_sheets, layout.log_sheets()) {
            column_phases(committed_sheets, layout.columns())
                .map_err(|_| CellError::MissingCoverage)?
                .into_iter()
                .map(|phase| (phase.bits, phase.loss))
                .collect()
        } else {
            sheet_fold(layout.log_sheets())
        };
        for sheets in layout.log_sheets()..=MAX_LOG_SHEETS {
            let _ = parts.insert(Span::SheetFold(sheets), closing.clone());
        }
        Ok(parts)
    }
}
