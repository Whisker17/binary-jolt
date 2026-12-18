//! Column evaluations of the witness RAM at a continuation cut.
use crate::{
    commitment::BitsCommitmentProver,
    continuation::{ContinuationSnapshots, SnapshotSlotSide},
    error::BinaryJoltProverError,
    plane::InitialRam,
};
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_kernels::column_pass::ColumnPassPlan;
use binary_jolt_verifier::{
    proof::SnapshotValues, snapshot::SnapshotIdentity, statement::CheckedInputs,
};
use jolt_field::{Zero, F128};

fn row_point(
    snapshot: SnapshotIdentity,
    address: &[F128],
) -> Result<&[F128], BinaryJoltProverError> {
    address
        .get(2..usize::from(snapshot.n()))
        .ok_or(BinaryJoltProverError::SnapshotWitnessMismatch)
}

fn plan(snapshot: SnapshotIdentity, row: &[F128]) -> Result<ColumnPassPlan, BinaryJoltProverError> {
    let geometry = snapshot
        .geometry()
        .map_err(|_| BinaryJoltProverError::SnapshotWitnessMismatch)?;
    ColumnPassPlan::new(1 << geometry.log_rows, row)
        .map_err(|_| BinaryJoltProverError::SnapshotWitnessMismatch)
}

fn columns(
    words: impl Iterator<Item = (u64, u64)>,
    plan: &ColumnPassPlan,
) -> Result<Box<[F128; 256]>, BinaryJoltProverError> {
    let mut result = Box::new([F128::zero(); 256]);
    let mut previous = None;
    for (index, mut word) in words {
        if word == 0 {
            continue;
        }
        let row_index = usize::try_from(index >> 2)
            .ok()
            .filter(|&row| row < plan.rows())
            .ok_or(BinaryJoltProverError::SnapshotWitnessMismatch)?;
        let weight = match previous {
            Some((index, weight)) if index == row_index => weight,
            _ => {
                let weight = plan.low()[row_index % plan.low().len()]
                    * plan.high()[row_index / plan.low().len()];
                previous = Some((row_index, weight));
                weight
            }
        };
        let start = ((index & 3) * 64) as usize;
        while word != 0 {
            result[start + word.trailing_zeros() as usize] += weight;
            word &= word - 1;
        }
    }
    Ok(result)
}

fn dense_columns(
    words: &[u64],
    plan: &ColumnPassPlan,
) -> Result<Box<[F128; 256]>, BinaryJoltProverError> {
    let Some((words, high)) = words.split_at_checked(4 * plan.rows()) else {
        return columns(words.iter().enumerate().map(|(i, &w)| (i as u64, w)), plan);
    };
    if high.iter().any(|&word| word != 0) {
        return Err(BinaryJoltProverError::SnapshotWitnessMismatch);
    }
    let (rows, remainder) = words.as_chunks::<4>();
    debug_assert_eq!(remainder, [] as [u64; 0]);
    plan.evaluate(rows)
        .map(Box::new)
        .map_err(|_| BinaryJoltProverError::SnapshotWitnessMismatch)
}

fn initial_columns(
    words: InitialRam<'_>,
    plan: &ColumnPassPlan,
) -> Result<Box<[F128; 256]>, BinaryJoltProverError> {
    if words.len() <= 512 {
        return columns(words.iter().copied(), plan);
    }
    plan.evaluate_sparse(&words.parts())
        .map(Box::new)
        .map_err(|_| BinaryJoltProverError::SnapshotWitnessMismatch)
}

pub(crate) fn values<S: BitsCommitmentProver>(
    checked: &CheckedInputs<'_, S>,
    (initial, final_ram): (InitialRam<'_>, &[u64]),
    address: &[F128],
    resident: Option<&dyn ContinuationSnapshots>,
) -> Result<SnapshotValues, BinaryJoltProverError> {
    tracing::info_span!("continuation.requests.columns")
        .in_scope(|| snapshot_values(checked, initial, final_ram, address, resident))
}

fn snapshot_values<S: BitsCommitmentProver>(
    checked: &CheckedInputs<'_, S>,
    initial: InitialRam<'_>,
    final_ram: &[u64],
    address: &[F128],
    resident: Option<&dyn ContinuationSnapshots>,
) -> Result<SnapshotValues, BinaryJoltProverError> {
    let Some(block) = checked.continuation() else {
        return Ok(SnapshotValues::default());
    };
    evaluate_snapshots(
        block.index(),
        (block.snapshot_in().copied(), block.snapshot_out().copied()),
        (initial, final_ram),
        address,
        resident,
    )
}

fn evaluate_snapshots(
    cut: u32,
    (incoming, outgoing): (Option<SnapshotIdentity>, Option<SnapshotIdentity>),
    (initial, final_ram): (InitialRam<'_>, &[u64]),
    address: &[F128],
    resident: Option<&dyn ContinuationSnapshots>,
) -> Result<SnapshotValues, BinaryJoltProverError> {
    let initial_span = tracing::info_span!("continuation.snapshot_columns.initial");
    let final_span = tracing::info_span!("continuation.snapshot_columns.final");
    let eval_in = || {
        incoming
            .map(|snapshot| {
                initial_span.in_scope(|| {
                    columns_at(
                        cut,
                        SnapshotSlotSide::Incoming,
                        snapshot,
                        address,
                        resident,
                        |plan| initial_columns(initial, plan),
                    )
                })
            })
            .transpose()
    };
    let eval_out = || {
        outgoing
            .map(|snapshot| {
                final_span.in_scope(|| {
                    columns_at(
                        cut,
                        SnapshotSlotSide::Outgoing,
                        snapshot,
                        address,
                        resident,
                        |plan| dense_columns(final_ram, plan),
                    )
                })
            })
            .transpose()
    };
    let (c_in, c_out) = if resident.is_some() {
        // Keep CUDA submissions and their tracing on the caller's thread.
        (eval_in()?, eval_out()?)
    } else {
        let (c_in, c_out) = rayon::join(eval_in, eval_out);
        (c_in?, c_out?)
    };
    Ok(SnapshotValues { c_in, c_out })
}

fn columns_at(
    cut: u32,
    side: SnapshotSlotSide,
    snapshot: SnapshotIdentity,
    address: &[F128],
    resident: Option<&dyn ContinuationSnapshots>,
    host: impl FnOnce(&ColumnPassPlan) -> Result<Box<[F128; SHEET_COLUMNS]>, BinaryJoltProverError>,
) -> Result<Box<[F128; SHEET_COLUMNS]>, BinaryJoltProverError> {
    let row = row_point(snapshot, address)?;
    if let Some(device) = resident {
        if let Some(columns) = device.columns_for_cut(cut, side, snapshot, row)? {
            return Ok(columns);
        }
    }
    host(&plan(snapshot, row)?)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "fixtures require admitted snapshot geometry"
)]
mod tests {
    use super::{columns, dense_columns, evaluate_snapshots, initial_columns, plan};
    use crate::{
        continuation::{ChunkingError, ContinuationSnapshots, ResidentSnapshot, SnapshotSlotSide},
        error::BinaryJoltProverError,
        plane::InitialRam,
    };
    use binary_jolt_arith::SHEET_COLUMNS;
    use binary_jolt_verifier::snapshot::SnapshotIdentity;
    use jolt_field::{One, Zero, F128};
    use std::sync::Mutex;
    use std::thread::{self, ThreadId};

    #[test]
    fn snapshot_columns_obey_two_row_multilinearity_and_zero_extension() {
        let snapshot = SnapshotIdentity::new(5, [0; 32], None).unwrap();
        let x = F128::from_raw(123);
        let point = [x, F128::zero(), F128::zero()];
        let weights = plan(snapshot, &point).unwrap();
        let values = columns(
            [(0, u64::MAX), (5, u64::MAX), (99, 0)].into_iter(),
            &weights,
        )
        .unwrap();
        assert!(values[..64].iter().all(|&value| value == F128::one() + x));
        assert!(values[64..128].iter().all(|&value| value == x));
        assert!(values[128..].iter().all(|&value| value == F128::zero()));
        assert!(columns([(32, 1)].into_iter(), &weights).is_err());
        assert!(plan(snapshot, &point[..2]).is_err());
    }

    #[test]
    fn columns_zero_extend_and_reject_nonzero_high_words() {
        let point = [F128::zero(); 3];
        let weights = plan(SnapshotIdentity::new(5, [0; 32], None).unwrap(), &point).unwrap();
        let mut words = [0_u64; 64];
        words[0] = 1 << 12;
        words[3] = 1 << 7;
        let mut expected = Box::new([F128::zero(); 256]);
        expected[12] = F128::one();
        expected[199] = F128::one();
        assert_eq!(dense_columns(&words, &weights).unwrap(), expected);
        assert_eq!(dense_columns(&words[..4], &weights).unwrap(), expected);
        assert_eq!(
            columns(
                [(3, words[3]), (4, u64::MAX), (0, words[0])].into_iter(),
                &weights,
            )
            .unwrap(),
            expected
        );
        assert_eq!(
            initial_columns(
                InitialRam::Split {
                    input: &[(3, words[3]), (4, u64::MAX)],
                    image: &[(0, words[0])],
                },
                &weights,
            )
            .unwrap(),
            expected
        );
        words[63] = 1;
        assert!(matches!(
            dense_columns(&words, &weights),
            Err(BinaryJoltProverError::SnapshotWitnessMismatch)
        ));
        assert!(matches!(
            initial_columns(InitialRam::Host(&[(63, 1)]), &weights),
            Err(BinaryJoltProverError::SnapshotWitnessMismatch)
        ));
        assert!(matches!(
            columns([(63, 1)].into_iter(), &weights),
            Err(BinaryJoltProverError::SnapshotWitnessMismatch)
        ));
    }

    #[test]
    fn initial_columns_pin_multilinearity_at_sparse_bucket_threshold() {
        let x = F128::from_raw(123);
        let mut point = [F128::zero(); 8];
        point[0] = x;
        let weights = plan(SnapshotIdentity::new(10, [0; 32], None).unwrap(), &point).unwrap();
        let mut words = vec![(4096, 0); 513];
        words[0] = (0, 1);
        words[1] = (4, 2);
        let mut expected = Box::new([F128::zero(); 256]);
        expected[0] = F128::one() + x;
        expected[1] = x;
        for len in [512, 513] {
            assert_eq!(
                initial_columns(InitialRam::Host(&words[..len]), &weights).unwrap(),
                expected
            );
        }
        words[2] = (1024, 1);
        for len in [512, 513] {
            assert!(matches!(
                initial_columns(InitialRam::Host(&words[..len]), &weights),
                Err(BinaryJoltProverError::SnapshotWitnessMismatch)
            ));
        }
    }

    // keep: (b) resident snapshot column evaluation must stay on the caller thread for telemetry
    #[test]
    fn resident_snapshot_columns_run_on_caller_thread() {
        type Resident = Result<Box<dyn ResidentSnapshot>, ChunkingError>;
        type Columns = Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError>;
        struct Mock(Mutex<Vec<(u32, SnapshotSlotSide, ThreadId)>>);
        impl ContinuationSnapshots for Mock {
            fn commit(&self, _: &[u64], _: usize) -> Resident {
                Err(ChunkingError::Dimension)
            }
            fn columns(&self, _: SnapshotIdentity, _: &[F128]) -> Columns {
                Ok(None)
            }
            fn columns_for_cut(
                &self,
                cut: u32,
                side: SnapshotSlotSide,
                _: SnapshotIdentity,
                _: &[F128],
            ) -> Columns {
                let mut seen = self.0.lock().unwrap();
                seen.push((cut, side, thread::current().id()));
                Ok(Some(Box::new([F128::zero(); SHEET_COLUMNS])))
            }
        }
        let s = Some(SnapshotIdentity::new(5, [0; 32], None).unwrap());
        let (addr, host) = ([F128::zero(); 5], (InitialRam::Host(&[]), &[][..]));
        let mock = Mock(Mutex::new(Vec::new()));
        for (cut, pair) in [(0, (None, s)), (1, (s, s)), (2, (s, None))] {
            let v = evaluate_snapshots(cut, pair, host, &addr, Some(&mock)).unwrap();
            assert_eq!(v.c_in.is_some(), pair.0.is_some());
            assert_eq!(v.c_out.is_some(), pair.1.is_some());
        }
        let id = thread::current().id();
        let (inc, out) = (SnapshotSlotSide::Incoming, SnapshotSlotSide::Outgoing);
        assert_eq!(
            *mock.0.lock().unwrap(),
            [(0, out, id), (1, inc, id), (1, out, id), (2, inc, id)]
        );
    }
}
