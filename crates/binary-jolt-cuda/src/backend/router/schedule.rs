use std::mem::take;

use binary_jolt_transcript::schedule::{
    BatchClaim, Channel, Error, FieldSource, Op, Schedule, ValueRange,
};

use super::shape_error;
use crate::device::schedule::ScheduleError;

#[derive(Clone, Copy)]
pub(super) enum HostedWindow {
    Prefix { rounds: usize, fields: u32 },
    Full { members: u32, fields: u32 },
}

pub(super) fn error(error: Error) -> ScheduleError {
    ScheduleError::Op {
        op_index: error.op_index,
        kind: error.kind,
    }
}

pub(super) fn hosted_schedule(
    native: &Schedule,
    window: HostedWindow,
) -> Result<Schedule, ScheduleError> {
    let (slots, digests, nonces) = native.slot_counts();
    let BatchClaim {
        inputs,
        coefficients,
    } = native.batch_claim().ok_or_else(shape_error)?;
    // A nonempty prefix draws one shared alpha; full-window batches draw one per member.
    let (hosted, fields) = match window {
        HostedWindow::Prefix { fields, .. } => (1, fields),
        HostedWindow::Full { members, fields } => (members, fields),
    };
    let count = inputs.len.checked_add(hosted).ok_or_else(shape_error)?;
    let input_start = slots;
    let coefficient_start = input_start.checked_add(count).ok_or_else(shape_error)?;
    let field_start = coefficient_start
        .checked_add(count)
        .ok_or_else(shape_error)?;
    let end = field_start.checked_add(fields).ok_or_else(shape_error)?;
    let range = |start, len| ValueRange { start, len };
    let claim_slot = |slot| Op::Absorb {
        values: range(slot, 1),
        channel: Channel::Private,
        source: FieldSource::Slots,
    };
    let terminal_slot = |slot| Op::Absorb {
        values: range(slot, 1),
        channel: Channel::Public,
        source: FieldSource::Computed,
    };
    let squeeze = |start, len| Op::Squeeze {
        into: range(start, len),
    };
    let mut builder = Schedule::builder(end, digests, nonces);
    let mut bound_rounds = 0;
    let mut pending_round = false;
    for op in native.ops().iter().copied() {
        match op {
            Op::Absorb {
                values,
                channel: Channel::Private,
                source: FieldSource::Slots,
            } if (inputs.start..inputs.start + inputs.len).contains(&values.start) => {
                if values.len != 1 {
                    return Err(shape_error());
                }
                builder
                    .push(claim_slot(input_start + values.start - inputs.start))
                    .map_err(error)?;
                if matches!(window, HostedWindow::Full { .. })
                    && values.start + 1 == inputs.start + inputs.len
                {
                    for member in inputs.len..count {
                        builder
                            .push(claim_slot(input_start + member))
                            .map_err(error)?;
                    }
                }
            }
            Op::Squeeze { into }
                if (coefficients.start..coefficients.start + coefficients.len)
                    .contains(&into.start) =>
            {
                builder
                    .push(squeeze(
                        coefficient_start + into.start - coefficients.start,
                        into.len,
                    ))
                    .map_err(error)?;
                if into.start + into.len == coefficients.start + coefficients.len {
                    for member in coefficients.len..count {
                        builder
                            .push(squeeze(coefficient_start + member, 1))
                            .map_err(error)?;
                    }
                }
            }
            Op::AbsorbRound { .. } => {
                pending_round = true;
                builder.push(op).map_err(error)?;
            }
            Op::Squeeze { into } if into.len != 0 && take(&mut pending_round) => {
                builder.push(op).map_err(error)?;
                bound_rounds += 1;
                if let HostedWindow::Prefix { rounds, .. } = window {
                    if bound_rounds == rounds {
                        for slot in field_start..end {
                            builder.push(terminal_slot(slot)).map_err(error)?;
                        }
                        builder
                            .push(Op::RestartClaim { from: field_start })
                            .map_err(error)?;
                    }
                }
            }
            _ => builder.push(op).map_err(error)?,
        }
    }
    if matches!(window, HostedWindow::Full { .. }) {
        for slot in field_start..end {
            builder.push(terminal_slot(slot)).map_err(error)?;
        }
    }
    builder
        .build(Some(BatchClaim {
            inputs: range(input_start, count),
            coefficients: range(coefficient_start, count),
        }))
        .map_err(error)
}

#[cfg(test)]
mod tests {
    use binary_jolt_transcript::schedule::{RoundEncoding, RoundForm};

    use super::*;

    // keep: (d) unrelated draws do not advance the hosted prefix window.
    #[test]
    fn hosted_prefix_ends_after_its_round_binding() -> Result<(), ScheduleError> {
        let single = |start| ValueRange { start, len: 1 };
        let squeeze = |slot| Op::Squeeze { into: single(slot) };
        let binding = squeeze(3);
        let mut builder = Schedule::builder(4, 0, 0);
        for op in [
            squeeze(2),
            squeeze(1),
            Op::AbsorbRound {
                round: 0,
                form: RoundForm::Plain { degree: 2 },
                encoding: RoundEncoding::Private,
            },
            binding,
        ] {
            builder.push(op).map_err(error)?;
        }
        let native = builder
            .build(Some(BatchClaim {
                inputs: single(0),
                coefficients: single(1),
            }))
            .map_err(error)?;
        let added = hosted_schedule(
            &native,
            HostedWindow::Prefix {
                rounds: 1,
                fields: 1,
            },
        )?;
        assert!(added.ops().windows(3).any(|ops| matches!(
            ops,
            [bind, Op::Absorb { source: FieldSource::Computed, .. }, Op::RestartClaim { .. }]
                if *bind == binding
        )));
        Ok(())
    }

    // keep: (d) prefix schedules draw one shared alpha while full-window batches keep per-member draws.
    #[test]
    fn prefix_draws_one_alpha_and_full_draws_per_member() -> Result<(), ScheduleError> {
        let single = |start| ValueRange { start, len: 1 };
        let mut builder = Schedule::builder(4, 0, 0);
        let ops = [
            Op::Absorb {
                values: single(0),
                channel: Channel::Private,
                source: FieldSource::Slots,
            },
            Op::Squeeze { into: single(1) },
            Op::AbsorbRound {
                round: 0,
                form: RoundForm::Plain { degree: 2 },
                encoding: RoundEncoding::Private,
            },
            Op::Squeeze { into: single(2) },
            Op::Absorb {
                values: single(3),
                channel: Channel::Public,
                source: FieldSource::Computed,
            },
        ];
        for op in ops {
            builder.push(op).map_err(error)?;
        }
        let native = builder
            .build(Some(BatchClaim {
                inputs: single(0),
                coefficients: single(1),
            }))
            .map_err(error)?;

        let pre_round_squeezes = |s: &Schedule| {
            s.ops()
                .iter()
                .take_while(|op| !matches!(op, Op::AbsorbRound { .. }))
                .filter(|op| matches!(op, Op::Squeeze { .. }))
                .count()
        };
        let slot_absorbs = |s: &Schedule| {
            s.ops()
                .iter()
                .filter(|op| {
                    matches!(
                        op,
                        Op::Absorb {
                            channel: Channel::Private,
                            source: FieldSource::Slots,
                            ..
                        }
                    )
                })
                .count()
        };

        let prefix = hosted_schedule(
            &native,
            HostedWindow::Prefix {
                rounds: 1,
                fields: 3,
            },
        )?;
        let p_claim = prefix.batch_claim().ok_or_else(shape_error)?;
        assert_eq!((p_claim.inputs.len, p_claim.coefficients.len), (2, 2));
        assert_eq!((pre_round_squeezes(&prefix), slot_absorbs(&prefix)), (2, 1));

        let full = hosted_schedule(
            &native,
            HostedWindow::Full {
                members: 3,
                fields: 2,
            },
        )?;
        let f_claim = full.batch_claim().ok_or_else(shape_error)?;
        assert_eq!((f_claim.inputs.len, f_claim.coefficients.len), (4, 4));
        assert_eq!((pre_round_squeezes(&full), slot_absorbs(&full)), (4, 4));
        assert!(!full
            .ops()
            .iter()
            .any(|op| matches!(op, Op::RestartClaim { .. })));
        Ok(())
    }
}
