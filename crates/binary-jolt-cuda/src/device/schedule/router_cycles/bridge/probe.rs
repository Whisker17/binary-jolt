#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::sync::Mutex;

use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::DigitWord;
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend};
use binary_jolt_prover::stages::router::cycles::LinkWitness;
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_verifier::bitz::bridge::coverage::{membership_phase, RegisteredCoverage};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::router::{cycles::Output, slots::Output as Slots};
use binary_jolt_verifier::stages::spartan::lane::Output as Outer;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::F128;

use super::{MappedGatherDirectory, Shape};
use crate::continuation_plan::bridge::arithmetic_endpoints;

struct Projection {
    families: FamilyDescriptor,
    directory: MappedGatherDirectory,
    live: usize,
}

impl Projection {
    fn capture<S: BitsCommitmentScheme, D: DigitWord>(
        checked: &CheckedInputs<'_, S>,
        kernels: &CpuKernels<'_, D>,
    ) -> Self {
        let families = checked.families();
        let (directory, live) = if let Some(p) = kernels.session().device_cycle_projection() {
            (
                MappedGatherDirectory::compile(p.gathers, p.alphas).unwrap(),
                p.record_cycles.len(),
            )
        } else {
            // The CPU joins M and X weights and discards the M projection. The resident
            // join keeps it, so rebuild the native registration at a fresh transcript.
            assert!(families.has_bigint_records());
            let placement = families.integer_placement().unwrap();
            let arithmetic = families.record_arithmetic(None).unwrap();
            let mut transcript =
                BinaryJoltTranscript::new_with_seed(&[1; 32].into(), &0_u64, [1; 32]);
            let (leaves, _) = arithmetic_endpoints(arithmetic, &mut transcript).unwrap();
            let phases = PhaseTable::for_phases(membership_phase(placement)).unwrap();
            let mut vectors = VectorProver::for_statement(phases.planned_phases());
            let bridge = RegisteredCoverage::register(
                placement,
                &leaves.native,
                (&mut transcript, &mut vectors),
            )
            .unwrap();
            let gathers = bridge.gathers();
            (
                MappedGatherDirectory::compile(gathers, &vec![F128::default(); gathers.len()])
                    .unwrap(),
                placement.live() as usize,
            )
        };
        Self {
            families: families.clone(),
            directory,
            live,
        }
    }

    fn check(&self, shape: &Shape) {
        let layout = shape
            .router_layouts_for(&self.families)
            .bridge_projection
            .as_ref()
            .unwrap();
        layout
            .check_directory(&self.directory, self.live, 1 << self.families.log_T())
            .unwrap();
    }
}

pub(crate) fn check_projection<S: BitsCommitmentScheme, D: DigitWord>(
    shape: &Shape,
    checked: &CheckedInputs<'_, S>,
    kernels: &CpuKernels<'_, D>,
) {
    Projection::capture(checked, kernels).check(shape);
}

#[derive(Default)]
pub(crate) struct ProjectionProbe(Mutex<Vec<Projection>>);

impl ProjectionProbe {
    pub(crate) fn check(self, shape: &Shape) {
        let projections = self.0.into_inner().unwrap();
        assert!(!projections.is_empty());
        for projection in projections {
            projection.check(shape);
        }
    }
}

impl ProvingBackend for ProjectionProbe {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        channels: (&mut T, &mut VectorProver, &mut WireOutput),
        outer: &Outer,
        slots: &Slots,
    ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
        if checked.families().has_integer_records() {
            self.0
                .lock()
                .unwrap()
                .push(Projection::capture(checked, kernels));
        }
        CpuBackend.router_cycles_stream(checked, kernels, witness, channels, outer, slots)
    }
}
