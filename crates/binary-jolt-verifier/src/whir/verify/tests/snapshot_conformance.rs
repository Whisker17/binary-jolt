use super::*;
use crate::{
    admission::descriptor::rows,
    continuation::{self, Role},
    grinding::policy::GrindingClass,
    snapshot::{SnapshotCertificateBytes, SnapshotContext, SnapshotIdentity, SnapshotRequest},
    test_utils::{
        snapshot_inventory::snapshot_inventory, transcript_inventory::DuplexEventInventory,
    },
    transcript::{Identity, ProgramMode, RecordedTranscript},
    whir::{
        challenge::draw_element,
        fold::RoundRecord,
        params::{assert_row, int, manifest, Queries},
        sample::sample_coordinates,
        WhirVerifierState,
    },
};
use binary_jolt_arith::Configuration;
use binary_jolt_transcript::{
    inspect_prover_lane, inspect_prover_lane_work, StockKeccakInspection,
};
use serde_json::Value;
use std::vec::IntoIter;

#[derive(Default)]
struct SnapshotDraws {
    fail_check: Option<usize>,
    checks: usize,
}

impl Script<F128> for SnapshotDraws {
    const UNPRICED: bool = false;

    fn draw(&mut self, values: &mut [F128]) {
        values.fill(F128::one());
    }

    fn check_bytes(&mut self, bytes: &mut [u8]) {
        bytes.fill(0);
        if self.fail_check == Some(self.checks) {
            bytes[0] = 8;
        }
        self.checks += 1;
    }
}

type SnapshotTape = ScriptedTranscript<BinaryJoltTranscript, F128, SnapshotDraws>;

fn entry_degree(level: &Value) -> usize {
    (1 << int(level, "c")) + int(level, "k") - 1
}

fn list_size(level: &Value) -> usize {
    let n = 1 << int(level, "d");
    let degree = entry_degree(level);
    let agreement = int(level, "A0");
    n * (agreement - degree) / (agreement * agreement - n * degree)
}

fn bits(loss: usize) -> usize {
    (loss - 1).bit_width() as usize
}

// Each pair gives the check bits and the number of 16-byte windows in one phase.
fn certified_phases(row: &Value) -> Vec<(usize, usize)> {
    let levels = row["levels"].as_array().unwrap();
    let johnson = int(row, "s") >= 12;
    let mut phases = if johnson {
        vec![(bits(126 + 2 * list_size(&levels[0])), 4)]
    } else {
        vec![(7, 3)]
    };
    for (i, level) in levels.iter().enumerate() {
        let affine = level["kind"] == "johnson";
        let windows = 1 + usize::from(affine);
        if i > 0 {
            let q = int(&levels[i - 1], "Q");
            let loss = if affine {
                let samples = 2 * list_size(level);
                samples.max(q + samples - 2)
            } else {
                q
            };
            phases.push((bits(loss), windows));
        }
        for grind in level["gf"].as_array().unwrap() {
            phases.push((grind.as_u64().unwrap() as usize, windows));
        }
        if levels
            .get(i + 1)
            .is_some_and(|next| next["kind"] == "johnson")
        {
            phases.push((0, 2));
        }
        if !level["all"].as_bool().unwrap() {
            phases.push((int(level, "gq"), int(level, "Q").div_ceil(4)));
        }
    }
    for grind in row["closing_g"].as_array().unwrap() {
        phases.push((grind.as_u64().unwrap() as usize, 1));
    }
    phases
}

fn verify_commit(s: usize, root: Digest, samples: &[F128]) -> WhirVerifierState {
    let n = u8::try_from(s + 2).unwrap();
    let commitment = WhirCommitment {
        parameters: Default::default(),
        root,
        samples: samples.to_vec(),
    };
    let mut actual: RecordedTranscript = SnapshotIdentity::commit_session(n).unwrap();
    let state =
        WhirBits::snapshot_state(BitsGeometry { log_rows: s }, &commitment, &mut actual).unwrap();
    let mut expected = StockKeccakInspection::new(&Identity::snapshot_commit_session_id());
    expected.absorb(&u64::from(n).to_le_bytes());
    expected.absorb(&root);
    let points: Vec<_> = samples
        .iter()
        .map(|_| {
            let mut bytes = [0; 16];
            expected.squeeze(&mut bytes);
            F128::from_raw(u128::from_le_bytes(bytes))
        })
        .collect();
    for sample in samples {
        expected.absorb(&sample.to_raw().to_le_bytes());
    }
    assert_eq!(state.sample_point(), points, "s={s}");
    assert_eq!(
        inspect_prover_lane(actual.inner()),
        expected.inspect(),
        "s={s}"
    );
    let counts = snapshot_inventory(Role::Last, s).unwrap().commit;
    let recorded = DuplexEventInventory::from_events(actual.events()).unwrap();
    assert_eq!(recorded.absorb_bytes + 40, counts.absorb_bytes, "s={s}");
    assert_eq!(recorded.squeeze_bytes, counts.squeeze_bytes, "s={s}");
    assert_eq!(recorded.phases.len(), counts.squeeze_phases, "s={s}");
    state
}

fn certificate_identities() -> (Vec<Identity>, Vec<Identity>) {
    let default = Identity::new(Configuration::RV64I, ProgramMode::Committed, 1);
    let mut all = vec![default];
    // Run the full WHIR opening loop once per distinct family (default RV64I plus
    // one joint continuation identity per hash suite), while verifying transcript
    // prefix binding for every admitted identity separately.
    let mut representative = vec![default];
    for suite in HashSuite::ALL {
        let before = all.len();
        for (_, row) in rows::catalogue_for_suite(suite.id()).unwrap() {
            if row.uses_joint_continuation_budget() {
                let fields = row.fields();
                let mode = [ProgramMode::Public, ProgramMode::Committed]
                    .into_iter()
                    .find(|&mode| fields.program_modes == 1 << mode as u8)
                    .unwrap();
                let set = u8::try_from(fields.parameter_set).unwrap();
                let identity =
                    Identity::new(fields.configuration, mode, set).with_hash_suite(suite);
                if all.len() == before {
                    representative.push(identity);
                }
                all.push(identity);
            }
        }
        assert!(all.len() > before, "{suite:?}");
    }
    (all, representative)
}

fn certificate_prefix(
    identity: Identity,
    snapshot: SnapshotIdentity,
) -> (SnapshotContext, [SnapshotRequest; 2], [[u8; 32]; 2]) {
    let s = usize::from(snapshot.n()) - 2;
    let context = SnapshotContext {
        identity,
        key_digest: [5; 32],
        cut: 1,
    };
    let requests: [_; 2] = std::array::from_fn(|chunk| SnapshotRequest {
        chunk: chunk as u32,
        snapshot,
        row_point: vec![F128::from_raw(2 + chunk as u128); s],
        column_point: [F128::from_raw(4 + chunk as u128); 8],
        columns: Box::new([F128::zero(); 256]),
    });
    let mut seals = [[0; 32]; 2];
    for (chunk, seal) in seals.iter_mut().enumerate() {
        let seed = [chunk as u8; 32];
        let mut transcript = native_fixture(&seed);
        *seal = continuation::seal(&mut transcript).unwrap();
    }
    let [out, input] = &requests;
    let transcript: BinaryJoltTranscript = context.transcript(out, input, &seals).unwrap();
    let mut expected = StockKeccakInspection::new(&identity.snapshot_certificate_session_id());
    expected.absorb(&context.key_digest);
    expected.absorb(&1_u64.to_le_bytes());
    expected.absorb(&u64::from(snapshot.n()).to_le_bytes());
    expected.absorb(&snapshot.root());
    for sample in snapshot.samples().into_iter().flatten() {
        expected.absorb(&sample.to_raw().to_le_bytes());
    }
    for request in &requests {
        for value in request
            .row_point
            .iter()
            .chain([&request.column_point[7]])
            .chain(request.columns.iter())
        {
            expected.absorb(&value.to_raw().to_le_bytes());
        }
    }
    for seal in seals {
        expected.absorb(&seal);
    }
    assert_eq!(
        inspect_prover_lane(&transcript),
        expected.inspect(),
        "s={s}"
    );
    (context, requests, seals)
}

fn opening_fixture(schedule: &Schedule, prefix: BinaryJoltTranscript) -> WhirOpeningProof {
    let mut transcript = SnapshotTape::scripted_by(prefix, SnapshotDraws::default());
    let bridge_nonce = site(&mut transcript, schedule.parameters().bridge_grind_bits);
    for _ in 0..2 {
        let _ = draw_element(&mut transcript).unwrap();
    }
    let _ = draw_element(&mut transcript).unwrap();
    if schedule.commit_samples() != 0 {
        let _ = draw_element(&mut transcript).unwrap();
    }
    let values = vec![F128::zero(); 1 << schedule.res()];
    word_fixture_body(schedule, &values, bridge_nonce, &mut transcript).0
}

fn opening_views<'a>(
    proof: &WhirOpeningProof,
    s: usize,
    bytes: &'a mut Vec<u8>,
) -> [SnapshotCertificateBytes<'a>; 2] {
    proof.write_snapshot(bytes, s).unwrap();
    let len = bytes.len();
    bytes.push(0);
    bytes.extend_from_within(..len);
    [
        SnapshotCertificateBytes::new(&bytes[..len]),
        SnapshotCertificateBytes::new(&bytes[len + 1..]),
    ]
}

// keep: (e) A nested certificate reports the first unread payload or surplus byte in the outer request.
#[cfg(not(target_os = "zkvm"))]
#[test]
fn nested_snapshot_reports_absolute_offsets() {
    use crate::error::ProofDecodeError;
    use crate::proof::stream::list::{encode, List};
    use crate::snapshot::{verify_snapshot_opening, SnapshotCertificate, SnapshotError};

    let s = 12;
    let schedule = Schedule::snapshot(s).unwrap();
    let first = &schedule.levels()[0];
    let root = zero_tree(first.leaf_bytes, first.d)[first.d];
    let samples = [F128::zero(); 2];
    let snapshot = SnapshotIdentity::new(14, root, Some(samples)).unwrap();
    let identity = Identity::new(Configuration::RV64I, ProgramMode::Committed, 1);
    let (context, [out, input], seals) = certificate_prefix(identity, snapshot);
    let prefix = || context.transcript(&out, &input, &seals).unwrap();
    let mut bytes = Vec::new();
    opening_fixture(&schedule, prefix())
        .write_snapshot(&mut bytes, s)
        .unwrap();
    let len = bytes.len();
    let cap = SnapshotCertificate::check_bytes(14, &bytes).unwrap() as usize;
    assert!(len + 8 <= cap);
    let base = 64;
    let start = base + 16;
    let verify = |payload: &[u8]| {
        let frame = encode(&[payload], 1, cap + 16).unwrap();
        let mut list = List::read(&frame, base, 1, cap).unwrap();
        let (at, item) = list.item().unwrap();
        list.finish().unwrap();
        WhirBits::verify_snapshot_pair(
            verify_commit(s, root, &samples),
            [&out.opening().unwrap(), &input.opening().unwrap()],
            SnapshotCertificateBytes::at(item, at),
            &mut SnapshotTape::scripted_by(prefix(), SnapshotDraws::default()),
            &mut MerkleScratch::default(),
        )
    };
    verify(&bytes).unwrap();
    bytes.extend_from_slice(&[0; 8]);
    let wire = |offset, error| {
        Err(WhirError::Wire {
            at: start + offset,
            error: Box::new(error),
        })
    };
    for n in 1..=8 {
        assert_eq!(
            verify(&bytes[..len - n]),
            wire(len - 8, ProofDecodeError::Truncated)
        );
        assert_eq!(
            verify(&bytes[..len - 8 - n]),
            wire(len - 40, ProofDecodeError::Truncated)
        );
        assert_eq!(
            verify(&bytes[..len + n]),
            wire(len, ProofDecodeError::TrailingBytes)
        );
    }
    bytes.resize(cap + 1, 0);
    let result = verify_snapshot_opening(
        &context,
        &out,
        &input,
        &seals,
        SnapshotCertificateBytes::at(&bytes, start),
        &mut MerkleScratch::default(),
    );
    assert!(matches!(
        result, Err(SnapshotError::Whir(WhirError::Wire { at, error }))
            if at == start && *error == ProofDecodeError::Length
    ));
}

// keep: (c) Every snapshot schedule realizes the certified phases and public frame
#[test]
fn u4_snapshot_phase_windows_match_every_certified_row() {
    let manifest = manifest();
    let rows = manifest["snapshots"].as_array().unwrap();
    assert_eq!(rows.len(), 27);
    let (all_identities, representative) = certificate_identities();
    // Verify transcript prefix binding for every admitted identity both with and
    // without snapshot sample answers (s < 12 and s >= 12).
    for &s in &[3_usize, 12_usize] {
        let schedule = Schedule::snapshot(s).unwrap();
        let first = &schedule.levels()[0];
        let root = zero_tree(first.leaf_bytes, first.d)[first.d];
        let samples = (s >= 12).then_some([F128::zero(); 2]);
        let snapshot = SnapshotIdentity::new((s + 2) as u8, root, samples).unwrap();
        for &identity in &all_identities {
            let _ = certificate_prefix(identity, snapshot);
        }
    }
    for (identity, s, row) in representative
        .into_iter()
        .flat_map(|identity| (3..=29).zip(rows).map(move |(s, row)| (identity, s, row)))
    {
        assert_eq!(int(row, "s"), s);
        let schedule = Schedule::snapshot(s).unwrap();
        assert_row(&schedule, row, &format!("s={s}"));
        let certified = certified_phases(row);
        assert_eq!(certified.last(), Some(&(4, 1)), "s={s}");
        assert!(certified
            .iter()
            .all(|&(g, _)| g <= GrindingClass::Default.maximum() as usize));
        let first = &schedule.levels()[0];
        let root = zero_tree(first.leaf_bytes, first.d)[first.d];
        let samples = (s >= 12).then_some([F128::zero(); 2]);
        let snapshot = SnapshotIdentity::new((s + 2) as u8, root, samples).unwrap();
        let answers = samples.as_ref().map_or(&[][..], |pair| &pair[..]);
        let (context, [out, input], seals) = certificate_prefix(identity, snapshot);
        let prefix = || context.transcript(&out, &input, &seals).unwrap();
        let proof = opening_fixture(&schedule, prefix());
        for opening in opening_views(&proof, s, &mut Vec::new()) {
            let mut tape = SnapshotTape::scripted_by(prefix(), SnapshotDraws::default());
            WhirBits::verify_snapshot_pair(
                verify_commit(s, root, answers),
                [&out.opening().unwrap(), &input.opening().unwrap()],
                opening,
                &mut tape,
                &mut MerkleScratch::default(),
            )
            .unwrap();
            let inventory = DuplexEventInventory::from_events(tape.events()).unwrap();
            let actual: Vec<_> = inventory
                .phases
                .iter()
                .map(|phase| (phase.raw_squeeze_bytes, phase.field_draws))
                .collect();
            let expected: Vec<_> = certified
                .iter()
                .map(|&(g, words)| (8 * usize::from(g > 0), words))
                .collect();
            assert_eq!(actual, expected, "s={s}");
            let actual_bits: Vec<_> = tape
                .grinds()
                .iter()
                .map(|check| check.bits as usize)
                .collect();
            let expected_bits: Vec<_> = certified
                .iter()
                .filter_map(|&(g, _)| (g > 0).then_some(g))
                .collect();
            assert_eq!(actual_bits, expected_bits, "s={s}");
            let counts = snapshot_inventory(Role::Last, s).unwrap().certificate;
            assert_eq!(
                inspect_prover_lane_work(tape.inner()).absorbed_bytes as usize,
                counts.absorb_bytes,
                "s={s}"
            );
            assert_eq!(inventory.squeeze_bytes, counts.squeeze_bytes, "s={s}");
            assert_eq!(inventory.phases.len(), counts.squeeze_phases, "s={s}");
            assert_eq!(inventory.max_phase_blocks, counts.max_phase_blocks, "s={s}");
        }

        let checks = certified.iter().filter(|(g, _)| *g > 0).count();
        let mut tape = SnapshotTape::scripted_by(
            prefix(),
            SnapshotDraws {
                fail_check: Some(checks - 1),
                checks: 0,
            },
        );
        assert_eq!(
            WhirBits::verify_snapshot_pair(
                verify_commit(s, root, answers),
                [&out.opening().unwrap(), &input.opening().unwrap()],
                opening_views(&proof, s, &mut Vec::new())[0],
                &mut tape,
                &mut MerkleScratch::default(),
            ),
            Err(WhirError::PhaseProofOfWork {
                phase: WhirPhase::Closing,
                level: schedule.levels().len(),
                round: schedule.res() - 1,
            }),
            "s={s}"
        );
    }
}

struct CandidateDraws(IntoIter<F128>);

impl Script<F128> for CandidateDraws {
    const UNPRICED: bool = false;

    fn draw(&mut self, values: &mut [F128]) {
        for value in values {
            *value = self.0.next().unwrap();
        }
    }

    fn check_bytes(&mut self, bytes: &mut [u8]) {
        bytes.fill(0);
    }
}

// keep: (c) The authenticated X_256 word opens to its sample-selected low message
#[test]
fn u4_snapshot_authenticates_the_sample_selected_projection() {
    let s = 12;
    let schedule = Schedule::snapshot(s).unwrap();
    assert_eq!(schedule.levels().len(), 1);
    let level = &schedule.levels()[0];
    assert_eq!(
        (level.c, level.d, level.k, level.queries),
        (8, 9, 5, Queries::Count(252))
    );

    let zero = F128::zero();
    let low = F128::one();
    let high = F128::from_raw(1 << 65);
    let suite = HashSuite::Sha3_256;
    // Lane zero is low + high * X_256. On this domain X_256 is the
    // indicator of the upper half. The proof opens position 256.
    let mut bytes = vec![0; level.leaf_bytes];
    bytes[..16].copy_from_slice(&low.to_raw().to_le_bytes());
    let mut left = hash_leaf(suite, &bytes);
    bytes[..16].copy_from_slice(&(low + high).to_raw().to_le_bytes());
    let mut right = hash_leaf(suite, &bytes);
    let mut digests = Vec::new();
    for _ in 0..8 {
        digests.push(digest_lanes(&right));
        left = hash_node(suite, &left, &left);
        right = hash_node(suite, &right, &right);
    }
    digests.push(digest_lanes(&left));
    let root = hash_node(suite, &left, &right);

    // The projected message has a single constant coefficient, so its
    // evaluation at each of the canonical sample points is low.
    let answers = [low; 2];
    let [z1, z2]: [_; 2] = verify_commit(s, root, &answers)
        .sample_point()
        .try_into()
        .unwrap();
    let mut z1_basis = [zero; 13];
    let mut z2_basis = [zero; 13];
    sample_coordinates(z1, &mut z1_basis);
    sample_coordinates(z2, &mut z2_basis);
    let snapshot = SnapshotIdentity::new(14, root, Some(answers)).unwrap();
    let identity = Identity::new(Configuration::RV64I, ProgramMode::Committed, 1);
    let (context, mut requests, seals) = certificate_prefix(identity, snapshot);
    for request in &mut requests {
        request.row_point.fill(zero);
        request.column_point.fill(zero);
        request.columns[0] = low;
    }
    let [out, input] = &requests;

    let a = F128::from_raw(2);
    let lambda = a;
    let gamma = F128::from_raw(7);
    let even = F128::one() + a;
    let lane_scale: F128 = std::iter::repeat_n(even, 5).product();
    let mut values = vec![zero; 256];
    values[0] = lane_scale * low;
    let overflow = vec![lane_scale * high, zero, zero, zero, zero];

    // On the Boolean suffix the message is supported only at zero. At
    // round variable T it contributes m*(1+T), multiplied by the interpolated
    // weight at suffix zero. The odd slice vanishes in each affine round.
    let mut message = low;
    let mut bridge = F128::one() + lambda;
    let mut sample_1 = gamma;
    let mut sample_2 = gamma * gamma;
    let records: Vec<_> = z1_basis
        .into_iter()
        .zip(z2_basis)
        .map(|(w1, w2)| {
            let weight_even = bridge + sample_1 + sample_2;
            let weight_odd = sample_1 * w1 + sample_2 * w2;
            let record = [message * weight_even, message * (weight_even + weight_odd)];
            message *= even;
            bridge *= even;
            sample_1 *= even + a * w1;
            sample_2 *= even + a * w2;
            record
        })
        .collect();
    let leaves = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect();
    let nonce = |bits: &Option<GrindBits>| bits.map(|_| 0);
    let mut proof = WhirOpeningProof {
        parameters: Default::default(),
        bridge_nonce: nonce(&schedule.parameters().bridge_grind_bits),
        levels: vec![WhirLevelProof {
            rounds: records[..5]
                .iter()
                .map(|&[u0, u2]| RoundRecord::Affine([u0, u2, zero, zero]))
                .collect(),
            round_nonces: level.fold_grind_bits.iter().map(nonce).collect(),
            batch_nonce: None,
            message: WhirLevelMessage::Final { values, overflow },
            nonce: nonce(&level.grind_bits),
            leaves: Leaves::new(leaves, level.leaf_bytes / 8).unwrap(),
            digests,
        }],
        closing_rounds: records[5..].to_vec(),
        closing_nonces: schedule
            .parameters()
            .closing_grind_bits
            .iter()
            .map(nonce)
            .collect(),
    };
    let verify = |opening: SnapshotCertificateBytes<'_>| {
        let positions = F128::from_raw(0x0000_0100_0000_0100_0000_0100_0000_0100);
        let draws: Vec<_> = [zero, zero, lambda, gamma]
            .into_iter()
            .chain((0..5).flat_map(|_| [a, F128::one()]))
            .chain(std::iter::repeat_n(positions, 63))
            .chain(std::iter::repeat_n(a, 8))
            .collect();
        let prefix: BinaryJoltTranscript = context.transcript(out, input, &seals).unwrap();
        let mut tape = ScriptedTranscript::scripted_by(prefix, CandidateDraws(draws.into_iter()));
        WhirBits::verify_snapshot_pair(
            verify_commit(s, root, &answers),
            [&out.opening().unwrap(), &input.opening().unwrap()],
            opening,
            &mut tape,
            &mut MerkleScratch::default(),
        )
    };
    for opening in opening_views(&proof, s, &mut Vec::new()) {
        verify(opening).unwrap();
    }
    let WhirLevelMessage::Final { overflow, .. } = &mut proof.levels[0].message else {
        unreachable!();
    };
    overflow[0] = zero;
    for opening in opening_views(&proof, s, &mut Vec::new()) {
        assert_eq!(
            verify(opening),
            Err(WhirError::FinalCodeMismatch { position: 256 })
        );
    }
}

// keep: (e) A fresh certificate cannot use answers outside the root's candidate set
#[test]
fn u4_snapshot_rejects_root_without_a_sample_selected_candidate() {
    let manifest = manifest();
    let rows = manifest["snapshots"].as_array().unwrap();
    assert_eq!(rows.len(), 27);
    let (_, representative) = certificate_identities();
    for (identity, s, row) in representative.into_iter().flat_map(|identity| {
        (12..=29)
            .zip(&rows[9..])
            .map(move |(s, row)| (identity, s, row))
    }) {
        let schedule = Schedule::snapshot(s).unwrap();
        let first = &schedule.levels()[0];
        let root = zero_tree(first.leaf_bytes, first.d)[first.d];
        // No nonzero tuple can meet A0 on the zero tree. The sole projected
        // message is zero and cannot agree with the first answer.
        let level = &row["levels"][0];
        assert!(int(level, "A0") > entry_degree(level));
        let answers = [F128::one(), F128::zero()];
        let snapshot = SnapshotIdentity::new((s + 2) as u8, root, Some(answers)).unwrap();
        let (context, [out, input], seals) = certificate_prefix(identity, snapshot);
        let prefix = || context.transcript(&out, &input, &seals).unwrap();
        let proof = opening_fixture(&schedule, prefix());
        for opening in opening_views(&proof, s, &mut Vec::new()) {
            let mut tape = SnapshotTape::scripted_by(prefix(), SnapshotDraws::default());
            assert_eq!(
                WhirBits::verify_snapshot_pair(
                    verify_commit(s, root, &answers),
                    [&out.opening().unwrap(), &input.opening().unwrap()],
                    opening,
                    &mut tape,
                    &mut MerkleScratch::default(),
                ),
                Err(WhirError::ClosingIdentityMismatch),
                "s={s}"
            );
        }
    }
}
