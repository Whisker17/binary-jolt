use super::{emit, peak_rss, BenchError};
use binary_jolt_arith::Configuration;
use binary_jolt_kernels::column_pass::column_pass;
use binary_jolt_pcs::{
    bridge::BridgeTables,
    commit::{commit, commit_with_schedule},
    open::{open, open_with_schedule},
    snapshot::Snapshot,
};
use binary_jolt_verifier::{
    commitment::BitsGeometry,
    snapshot::{verify_certificate, SnapshotContext, SnapshotIdentity, SnapshotRequest},
    transcript::{BinaryJoltTranscript, Fields128, Identity, PayloadBuffer, ProgramMode},
    whir::{params::Schedule, verify::WhirBits},
};
use jolt_field::F128;
use jolt_transcript::Transcript;
use serde_json::json;
use std::{sync::Arc, time::Instant};
use tracing::Dispatch;
use tracing_subscriber::{prelude::*, Registry};
#[path = "../snapshot_phases.rs"]
mod snapshot_phases;
use snapshot_phases::Phases;

fn request(snapshot: &Snapshot, chunk: u32, salt: u128) -> Result<SnapshotRequest, BenchError> {
    let row_point: Vec<_> = (0..usize::from(snapshot.identity().n()) - 2)
        .map(|index| F128::from_raw(salt + index as u128 + 2))
        .collect();
    let columns = Box::new(column_pass(snapshot.rows(), &row_point)?);
    Ok(SnapshotRequest {
        chunk,
        snapshot: snapshot.identity(),
        row_point,
        column_point: std::array::from_fn(|index| F128::from_raw(salt + index as u128 + 17)),
        columns,
    })
}

pub(super) fn run(log_rows: u8, configuration: Configuration) -> Result<(), BenchError> {
    let phases = Phases::default();
    let dispatch = Dispatch::new(Registry::default().with(phases.clone()));
    tracing::dispatcher::with_default(&dispatch, || run_profile(log_rows, configuration, &phases))
}

fn run_profile(
    log_rows: u8,
    configuration: Configuration,
    phases: &Phases,
) -> Result<(), BenchError> {
    let words: Vec<_> = (0..1_u64 << (log_rows + 2))
        .map(|word| word.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect();
    let identity = Identity::new(configuration, ProgramMode::Public, 1);
    let start = Instant::now();
    let snapshot = Snapshot::commit(&words)?;
    let commit_s = start.elapsed().as_secs_f64();
    let commit_phases = phases.take();
    let commit_peak_rss_bytes = peak_rss()?;
    let retained_encoding_bytes = snapshot.retained_encoding_bytes();
    let packed_rows_bytes = std::mem::size_of_val(snapshot.rows().as_ref());
    let rows = Arc::clone(snapshot.rows());
    let out = request(&snapshot, 0, 101)?;
    let input = request(&snapshot, 1, 303)?;
    let context = SnapshotContext {
        identity,
        key_digest: [7; 32],
        cut: 1,
    };
    let seals = [[11; 32], [13; 32]];
    let plain = || -> Result<(), BenchError> {
        for matched in [false, true] {
            for (side, request) in [&out, &input].into_iter().enumerate() {
                let _ = phases.take();
                let start = Instant::now();
                let packed: Arc<[[u64; 4]]> = tracing::info_span!("continuation.snapshot.image")
                    .in_scope(|| words.as_chunks::<4>().0.to_vec().into());
                let geometry = BitsGeometry {
                    log_rows: usize::from(log_rows),
                };
                let mut transcript: BinaryJoltTranscript =
                    SnapshotIdentity::commit_session(log_rows + 2)?;
                let (commitment, state) = if matched {
                    commit_with_schedule(
                        geometry,
                        Schedule::snapshot(geometry.log_rows)?,
                        &packed,
                        &mut transcript,
                    )?
                } else {
                    commit(geometry, &packed, &mut transcript)?
                };
                let plain_commit_s = start.elapsed().as_secs_f64();
                let commit_phases = phases.take();
                assert_eq!(packed.as_ref(), rows.as_ref());
                if matched {
                    assert_eq!(commitment.root, out.snapshot.root());
                }
                let mut verifier: BinaryJoltTranscript =
                    SnapshotIdentity::commit_session(log_rows + 2)?;
                let schedule = if matched {
                    Schedule::snapshot(geometry.log_rows)?
                } else {
                    Schedule::new(geometry)?
                };
                let verified = WhirBits::verify_commit_with_schedule(
                    geometry,
                    schedule.clone(),
                    &commitment,
                    &mut verifier,
                )?;
                let _ = phases.take();
                let opening = request.opening()?;
                let start = Instant::now();
                let instance = tracing::info_span!("whir.transcript").in_scope(
                    || -> Result<_, BenchError> {
                        let mut instance = PayloadBuffer::new();
                        instance.push(&Fields128::new(&request.row_point, geometry.log_rows)?);
                        instance.push(&Fields128::new(&request.column_point, 8)?);
                        instance.push(&Fields128::new(request.columns.as_ref(), 256)?);
                        transcript.append(&instance);
                        Ok(instance)
                    },
                )?;
                let proof = if matched {
                    open_with_schedule(schedule.clone(), state, &opening, &mut transcript)?
                } else {
                    open(state, &opening, &mut transcript)?
                };
                let opening_s = start.elapsed().as_secs_f64();
                let opening_phases = phases.take();
                verifier.append(&instance);
                WhirBits::verify_opening_with_schedule(
                    schedule,
                    verified,
                    &opening,
                    &proof,
                    &mut verifier,
                )?;
                emit(
                    json!({"kind": "snapshot_plain", "log_rows": log_rows, "matched_schedule": matched,
                "side": side, "commit_s": plain_commit_s, "opening_s": opening_s,
                "commit_phases": commit_phases, "opening_phases": opening_phases, "verified": true}),
                )?;
            }
        }
        for (side, request) in [&out, &input].into_iter().enumerate() {
            let mut point = vec![request.column_point[7]];
            point.extend_from_slice(&request.row_point);
            let tables = BridgeTables::new(&point, F128::from_raw(0x0123_4567_89ab_cdef))?;
            let _ = phases.take();
            tracing::info_span!("whir.weight_evaluation").in_scope(|| tables.measure_weights());
            emit(
                json!({"kind": "snapshot_weight_diagnostic", "log_rows": log_rows,
            "side": side, "phases": phases.take()}),
            )?;
        }
        Ok(())
    };
    let plain_first = std::env::var_os("SNAPSHOT_PLAIN_FIRST").is_some();
    if plain_first {
        plain()?;
    }
    let _ = phases.take();
    let start = Instant::now();
    let certificate = snapshot.prove_certificate(&context, &out, &input, &seals)?;
    let certificate_s = start.elapsed().as_secs_f64();
    let certificate_phases = phases.take();
    verify_certificate(&context, &out, &input, &seals, &certificate)?;
    let wire = certificate.to_bytes(out.snapshot.n())?;
    let bytes = wire.len();
    let digest = super::digest(&wire);
    emit(json!({
        "kind": "snapshot", "log_rows": log_rows,
        "snapshot_words_exponent": log_rows + 2, "commit_s": commit_s,
        "commit_peak_rss_bytes": commit_peak_rss_bytes,
        "retained_encoding_bytes": retained_encoding_bytes,
        "packed_rows_bytes": packed_rows_bytes,
        "certificate_s": certificate_s, "bytes": bytes, "digest": digest,
        "commit_phases": commit_phases, "opening_phases": certificate_phases, "verified": true
    }))?;
    if !plain_first {
        plain()?;
    }
    Ok(())
}
