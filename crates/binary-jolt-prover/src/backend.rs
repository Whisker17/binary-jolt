//! Kernel registries for the eight ordered reduction batches.
use crate::plane::DigitWord;
use crate::stages::{
    memory::bytecode::MemoryBytecodeBatchKernels, memory::image::MemoryImageBatchKernels,
    memory::read::MemoryReadBatchKernels, memory::value::MemoryValueBatchKernels,
    reduce::cycles::ReduceCyclesBatchKernels, router::cycles::RouterCyclesBatchKernels,
    router::slots::RouterSlotsBatchKernels, spartan::lane::SpartanLaneBatchKernels,
};
use jolt_field::{JoltField, F128};

/// One kernel registry per batch, with geometry and relations owned by the verifier batches.
pub struct BinaryJoltBackend<F: JoltField = F128, D: DigitWord = u64> {
    pub spartan_outer: SpartanLaneBatchKernels<F, D>,
    pub router_slots: RouterSlotsBatchKernels<F, D>,
    pub router_cycles: RouterCyclesBatchKernels<F, D>,
    pub memory_read: MemoryReadBatchKernels<F, D>,
    pub memory_image: MemoryImageBatchKernels<F, D>,
    pub memory_value: MemoryValueBatchKernels<F, D>,
    pub memory_bytecode: MemoryBytecodeBatchKernels<F, D>,
    pub reduce_cycles: ReduceCyclesBatchKernels<F, D>,
}
impl<D: DigitWord> BinaryJoltBackend<F128, D> {
    /// Installs the optimized CPU kernels.
    pub fn optimized() -> Self {
        Self {
            spartan_outer: Default::default(),
            router_slots: Default::default(),
            router_cycles: Default::default(),
            memory_read: Default::default(),
            memory_image: Default::default(),
            memory_value: Default::default(),
            memory_bytecode: Default::default(),
            reduce_cycles: Default::default(),
        }
    }
}

macro_rules! delegate_kernels {
    (
        stage = $stage:ident,
        batch = $batch:ident,
        label = $label:literal,
        aggregates = { $($aggregates:tt)* },
        shape = $shape:ident,
        members = [ $({name: $member:ident, relation: $relation:ident, presence: $presence:ident},)+ ]
    ) => {
        $(
            impl<F: ::jolt_field::JoltField, D: crate::plane::DigitWord> ::jolt_kernels::PrepareKernelWithPlane<F, $relation<F>, crate::plane::BinaryJoltPlane, crate::state::BinaryProofState<D>>
                for crate::backend::BinaryJoltBackend<F, D>
            {
                fn prepare_with_plane(
                    &self,
                    session: &mut crate::state::BinaryProofState<D>,
                    witness: crate::plane::BinaryWitnessView<'_>,
                    inputs: ::jolt_kernels::ProverInputs<'_, F, $relation<F>>,
                ) -> Result<Box<dyn ::jolt_kernels::SumcheckKernel<F, crate::state::BinaryProofState<D>, Relation=$relation<F>>>, ::jolt_kernels::KernelError<F>> {
                    self.$stage.$member.prepare_with_plane(session, witness, inputs)
                }
            }
        )+
    };
}
pub(crate) use delegate_kernels;
