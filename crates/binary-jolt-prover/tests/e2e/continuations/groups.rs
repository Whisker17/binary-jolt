//! Every partition of an execution into verified groups has the same root.
use std::ops::Range;

use binary_jolt_verifier::{
    advice::AdvicePolicy,
    commitment::BitsCommitmentScheme,
    join::group::{
        check_root, join_receipts, ContextKeys, Group, GroupContext, GroupRequest, Incoming,
        InteriorPort, NativeAdmission, Port, VerifiedInterval,
    },
};

use super::*;

pub(super) fn check<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    execution: &ExecutionStatement,
    chunks: &[ChunkProof],
    certificates: &[SnapshotCertificate],
) {
    let first = inspect(&chunks[0].proof, preprocessing, &chunks[0].statement).unwrap();
    let context = GroupContext {
        preprocessing,
        execution,
        chunk_count: chunks.len() as u32,
        genesis_log_T: first.log_T(),
        genesis_log_ram: first.log_K_ram(),
        keys: ContextKeys::Legacy(&[]),
        policy: AdvicePolicy::Forbid,
        expected_halt_pc: None,
    };
    let count = chunks.len();
    let mut groups = Vec::<Vec<VerifiedInterval<NativeAdmission<S>>>>::new();
    for start in 0..count {
        let port = start.checked_sub(1).map(|left| outgoing(&groups[left][0]));
        let intervals = (start + 1..=count)
            .map(|end| {
                compose(
                    GroupRequest {
                        context: &context,
                        group: group_at(chunks, certificates, start..end, port),
                    },
                    NoObserver,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        groups.push(intervals);
    }

    let reference = groups[0][count - 1].receipt();
    for mask in 0..1_usize << (count - 1) {
        let mut intervals = Vec::new();
        let mut start = 0;
        let cuts = (1..count)
            .filter(|cut| mask & (1 << (cut - 1)) != 0)
            .chain(std::iter::once(count));
        for end in cuts {
            intervals.push(groups[start][end - start - 1].clone());
            start = end;
        }
        let joined = join_receipts(&intervals).unwrap();
        check_root(&context, &joined).unwrap();
        assert_eq!(joined.receipt().left, reference.left);
        assert_eq!(joined.receipt().right, reference.right);
        for split in 1..intervals.len() {
            let (left, right) = intervals.split_at(split);
            let branches = [join_receipts(left).unwrap(), join_receipts(right).unwrap()];
            let tree = join_receipts(&branches).unwrap();
            check_root(&context, &tree).unwrap();
            assert_eq!(tree.receipt(), joined.receipt());
        }
    }
    if count == 5 {
        let populations = chunks
            .iter()
            .map(|chunk| {
                let checked =
                    inspect_checked(&chunk.proof, preprocessing, &chunk.statement).unwrap();
                let placement = checked.families().integer_placement().unwrap();
                (placement.log_records(), *placement.counts())
            })
            .collect::<Vec<_>>();
        assert!(
            populations.iter().enumerate().any(|(i, left)| {
                populations
                    .iter()
                    .skip(i + 1)
                    .any(|right| left.0 == right.0 && left.1 != right.1)
            }),
            "the group fixture must cover equal shared capacities with different live counts"
        );
        reject_nonmatching_groups(&context, chunks, certificates, &groups);
    }
}

pub(super) fn group_at<'a>(
    chunks: &'a [ChunkProof],
    certificates: &'a [SnapshotCertificate],
    range: Range<usize>,
    port: Option<&'a InteriorPort>,
) -> Group<'a> {
    let Range { start, end } = range;
    Group {
        start: start as u32,
        chunks: &chunks[start..end],
        certificates: &certificates[start..end - 1],
        incoming: port.map(|port| Incoming {
            port,
            certificate: &certificates[start - 1],
        }),
    }
}

fn outgoing<E>(interval: &VerifiedInterval<E>) -> &InteriorPort {
    let Port::Interior(port) = &interval.receipt().right else {
        panic!("partition spans a native cut")
    };
    port
}

fn reject_nonmatching_groups<S: BitsCommitmentScheme>(
    context: &GroupContext<'_, S>,
    chunks: &[ChunkProof],
    certificates: &[SnapshotCertificate],
    groups: &[Vec<VerifiedInterval<NativeAdmission<S>>>],
) {
    let left = &groups[0][0];
    let port = outgoing(left);
    let verify_middle = |port: &InteriorPort| {
        compose(
            GroupRequest {
                context,
                group: group_at(chunks, certificates, 1..2, Some(port)),
            },
            NoObserver,
        )
    };

    let mut changed = port.clone();
    changed.predecessor.request.columns[0] += F128::one();
    assert!(matches!(
        verify_middle(&changed),
        Err(JoinError::Certificate { cut: 1, .. })
    ));
    changed = port.clone();
    changed.predecessor.seal[0] ^= 1;
    assert!(matches!(
        verify_middle(&changed),
        Err(JoinError::Certificate { cut: 1, .. })
    ));

    changed = port.clone();
    let snapshot = port.predecessor.request.snapshot;
    let wrong_n = if snapshot.n() == 13 { 12 } else { 13 };
    changed.predecessor.request.snapshot =
        SnapshotIdentity::new(wrong_n, snapshot.root(), None).unwrap();
    assert!(verify_middle(&changed).is_err());
    changed = port.clone();
    changed.predecessor.log_ram = snapshot.n() - 1;
    assert!(verify_middle(&changed).is_err());
    changed = port.clone();
    changed.predecessor.role = Role::Middle;
    assert!(verify_middle(&changed).is_err());

    changed = port.clone();
    changed.predecessor.log_ram += 1;
    let unmatched = verify_middle(&changed).unwrap();
    assert!(matches!(
        join_receipts(&[left.clone(), unmatched.clone()]),
        Err(JoinError::Seam { cut: 1 })
    ));

    let mut wrong_role = group_at(chunks, certificates, 1..2, Some(port));
    wrong_role.chunks = &chunks[..1];
    assert!(matches!(
        compose(
            GroupRequest {
                context,
                group: wrong_role
            },
            NoObserver
        ),
        Err(JoinError::Index { chunk: 1 })
    ));

    let tail = &groups[2][chunks.len() - 3];
    let upper = join_receipts(&[unmatched, tail.clone()]).unwrap();
    assert!(matches!(
        join_receipts(&[left.clone(), upper]),
        Err(JoinError::Seam { cut: 1 })
    ));
    assert!(join_receipts(&[left.clone(), tail.clone()]).is_err());
    assert!(join_receipts(&[groups[0][1].clone(), groups[1][0].clone()]).is_err());
    assert!(check_root(context, left).is_err());
    assert!(check_root(context, tail).is_err());

    let other_context = GroupContext {
        keys: ContextKeys::Legacy(&[[1; 32]]),
        ..*context
    };
    assert!(check_root(&other_context, &groups[0][chunks.len() - 1]).is_err());
    let other_middle = compose(
        GroupRequest {
            context: &other_context,
            group: group_at(chunks, certificates, 1..2, Some(port)),
        },
        NoObserver,
    )
    .unwrap();
    assert!(join_receipts(&[left.clone(), other_middle]).is_err());
}
