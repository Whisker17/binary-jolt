//! Verification of the snapshot certificate's pair of full-table openings.

use super::*;
use crate::commitment::FaceClaim;
use crate::hash_suite::SUB_PROTOCOL_SUITE;
#[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
use crate::node_row_profile::{RowPhase, Span};
use crate::snapshot::SnapshotCertificateBytes;
use crate::whir::bridge::slice_claims;

impl WhirBits {
    /// Verifies arbitrary full-table points, without a static face selector.
    pub(crate) fn verify_snapshot_pair<T: FieldTranscript<F128>>(
        state: WhirVerifierState,
        requests: [&BitsOpening<'_>; 2],
        proof: SnapshotCertificateBytes<'_>,
        transcript: &mut T,
        scratch: &mut MerkleScratch,
    ) -> Result<(), WhirError> {
        #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
        let _phase = Span::enter(RowPhase::Whir);
        let schedule = state.context.schedule().clone();
        let mut points: [Vec<F128>; 2] = std::array::from_fn(|_| Vec::new());
        let mut slices = [[F128::zero(); 128]; 2];
        for ((request, point), partials) in requests.iter().zip(&mut points).zip(&mut slices) {
            if request.geometry != state.geometry {
                return Err(WhirError::GeometryMismatch {
                    expected: state.geometry,
                    actual: request.geometry,
                });
            }
            *partials = slice_claims(
                &FaceClaim {
                    row_point: request.row_point,
                    column_point: request.column_point,
                    columns: request.columns,
                },
                request.geometry,
            )?;
            point.extend(request.column_point.last().copied());
            point.extend_from_slice(request.row_point);
        }
        let bridge_bits = schedule.parameters().bridge_grind_bits;
        let mut input = proof.stream();
        let mut body = OpeningBody::streamed(&schedule, &state, &mut input)?;
        check_site(
            transcript,
            bridge_bits,
            body.bridge_nonce()?,
            WhirPhase::Bridge,
            0,
            0,
        )?;
        let alpha_out = draw_element(transcript)?;
        let alpha_in = draw_element(transcript)?;
        let lambda = draw_element(transcript)?;
        let [out_slices, in_slices] = slices;
        let sigma = tau(&out_slices, alpha_out) + lambda * tau(&in_slices, alpha_in);
        let entry = body.entry(transcript)?;
        body.run(transcript, entry, sigma, scratch, |q| {
            let mut weights = [BridgeWeight::new(), BridgeWeight::new()];
            for (point, weight) in points.iter().zip(&mut weights) {
                for (r, a) in point.iter().zip(q) {
                    weight.absorb(*r, *a);
                }
            }
            let [left, right] = weights;
            Ok(left.finish(alpha_out) + lambda * right.finish(alpha_in))
        })?;
        input.finish().map_err(WhirError::wire)
    }

    /// The commitment step of the snapshot's canonical commit session, which
    /// the caller has started: absorbs the root, then draws the sample points
    /// and absorbs the commitment's samples when level 0 is Johnson.
    pub(crate) fn snapshot_state<T: FieldTranscript<F128>>(
        geometry: BitsGeometry,
        commitment: &WhirCommitment,
        transcript: &mut T,
    ) -> Result<WhirVerifierState, WhirError> {
        let schedule = Schedule::snapshot(geometry.log_rows)?;
        Self::commit_with_context(
            SUB_PROTOCOL_SUITE,
            geometry,
            OracleContext::Geometry(schedule),
            commitment,
            transcript,
        )
    }
}
