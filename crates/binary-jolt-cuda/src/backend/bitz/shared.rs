//! One device reduction inside the shared BitZ envelope.

use super::BitzError;
use crate::backend::{device, CudaSession};
use crate::keccak_gkr::KeccakGkrBackend;
use binary_jolt_keccak::{LayerChallenge, ProveError, ProverBackend, RoundEvaluations, Shape};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::bigint::SharedKeccakDriver;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;
#[cfg(test)]
use std::error::Error;

pub(in crate::backend) struct Shared<'a, 'k> {
    pub(super) session: &'a CudaSession<'a>,
    pub(super) driver: &'a mut (dyn SharedKeccakDriver + 'k),
    pub(super) receipt: &'a mut Option<Completed>,
}

pub(in crate::backend) struct Completed(usize);

impl Completed {
    pub(in crate::backend) fn layers(self) -> usize {
        self.0
    }
}

impl Shared<'_, '_> {
    pub(super) fn prove(
        self,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
        wire: &mut Output,
        mut body: impl FnMut(
            &mut BinaryJoltTranscript,
            &mut dyn SharedKeccakDriver,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        self.driver.with_deferred_chain(&mut |chain| {
            chain.prove_ticked_device(
                (transcript, vectors),
                wire,
                |shape, inputs, point| {
                    Kernels::seed(self.session, shape, inputs, point, self.receipt)
                },
                &mut body,
            )
        })?;
        if self.driver.layer() != self.driver.depth() {
            return Err(device(BitzError::ScheduleReceipt));
        }
        Ok(())
    }
}

// The ticked wrapper uses ProveError. Count only completed endpoint downloads
// and issue the receipt after the final input fold has synchronized.
pub(in crate::backend) struct Kernels<'a> {
    device: KeccakGkrBackend,
    layers: usize,
    completion: &'a mut Option<Completed>,
}

impl<'a> Kernels<'a> {
    pub(in crate::backend) fn seed(
        session: &CudaSession<'_>,
        shape: Shape,
        inputs: &[&[[u64; 25]]],
        point: &[F128],
        completion: &'a mut Option<Completed>,
    ) -> Result<(Self, Vec<[F128; 25]>), BinaryJoltProverError> {
        let ctx = &session.context;
        let arena = session
            .shape
            .keccak
            .map(|(id, bytes)| ctx.reserve(id, bytes))
            .transpose()
            .map_err(device)?;
        if arena.is_some() {
            // Earlier users of the same range may have queued copies.
            ctx.sync().map_err(device)?;
        }
        let (device, lanes) =
            KeccakGkrBackend::shared(ctx.device().ordinal, shape, inputs, point, arena)
                .map_err(device)?;
        Ok((
            Self {
                device,
                layers: 0,
                completion,
            },
            lanes,
        ))
    }
}

impl ProverBackend for Kernels<'_> {
    type Error = ProveError;

    fn shape(&self) -> Shape {
        self.device.shape()
    }

    fn middle_words(&mut self, instance: &[F128]) -> Result<Vec<F128>, ProveError> {
        self.device
            .middle_words(instance)
            .map_err(|_| ProveError::Device)
    }

    fn products(
        &mut self,
        step: usize,
        point: &[F128],
        weights: &[F128],
    ) -> Result<[F128; 47], ProveError> {
        if step != self.layers {
            return Err(ProveError::Device);
        }
        self.device
            .products(step, point, weights)
            .map_err(|_| ProveError::Device)
    }

    fn prepare_layer(&mut self, step: usize, challenge: LayerChallenge) -> Result<(), ProveError> {
        self.device
            .prepare_layer(step, challenge)
            .map_err(|_| ProveError::Device)
    }

    fn round(&mut self, later: &[F128]) -> Result<RoundEvaluations, ProveError> {
        self.device.round(later).map_err(|_| ProveError::Device)
    }

    fn bind(&mut self, rho: F128) -> Result<(), ProveError> {
        self.device.bind(rho).map_err(|_| ProveError::Device)
    }

    fn finish_layer(&mut self) -> Result<Vec<F128>, ProveError> {
        let endpoint = self.device.finish_layer().map_err(|_| ProveError::Device)?;
        self.layers += 1;
        Ok(endpoint)
    }

    fn fold_inputs(&mut self, pack: &[F128]) -> Result<Vec<F128>, ProveError> {
        if self.layers != self.shape().depth() || self.completion.is_some() {
            return Err(ProveError::Device);
        }
        let inputs = self
            .device
            .fold_inputs(pack)
            .map_err(|_| ProveError::Device)?;
        *self.completion = Some(Completed(self.layers));
        Ok(inputs)
    }
}

// keep: (e) An input fold without the device layer endpoints cannot certify shared ticks.
#[cfg(test)]
#[cfg_attr(feature = "cuda", ignore = "requires CUDA")]
#[test]
fn strict_keccak_rejects_premature_fold() -> Result<(), Box<dyn Error>> {
    use crate::{CudaBackend, Shape as ArenaShape};

    let shape = Shape::new(9, 12)?;
    let mut receipt = None;
    let plan = ArenaShape::new(9, 1, vec![]);
    #[cfg(not(feature = "cuda"))]
    let backend = CudaBackend::emulated(&plan)?;
    #[cfg(feature = "cuda")]
    let backend = CudaBackend::new(0, &plan)?;
    let session = backend.session(&plan)?;
    let (mut kernels, _) =
        Kernels::seed(&session, shape, &[&[]], &[F128::default(); 9], &mut receipt)?;
    assert_eq!(
        kernels.fold_inputs(&[F128::default(); 5]),
        Err(ProveError::Device)
    );
    assert!(receipt.is_none());
    Ok(())
}
