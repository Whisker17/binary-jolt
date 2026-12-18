//! Memory read and value handoffs, including their trace and device inputs.

use super::router::CpuFieldBuffer;
use super::{BinaryProofState, ProofScope};
use crate::error::BinaryJoltProverError;
use crate::optimized::val::ValueCore;
use crate::plane::{DigitWord, InitialRam};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_kernels::memory::{address_column, MemoryError, MemoryTrace, MAX_ADDRESS_BITS};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::ram::RamPortWriteColumn;
use binary_jolt_kernels::residency::{CpuResidency, Residency};
use binary_jolt_kernels::source::trace::{TraceGeometry, TraceView};
use binary_jolt_kernels::source::PresentGroup;
use binary_jolt_kernels::BinaryJoltKernelError;
use jolt_field::F128;
use jolt_kernels::{ApplyState, KernelError, LifecycleViolation};
use std::sync::Arc;

/// The compact memory trace, built by the first memory consumer of batch `memory.read` or
/// `memory.value` from the source's RAM, register and store groups, until batch `reduce.cycles`'s RAM
/// product takes its RAM chunks back.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum MemoryTraceState {
    Unwritten,
    Held(#[cfg_attr(feature = "allocative", allocative(skip))] Arc<MemoryTrace>),
    Taken,
}

/// The unbound RAM address column, extracted at batch `memory.read`'s successful RAM
/// finish until batch `memory.value`'s RAM value member takes it.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum AddressColumnState {
    Unwritten,
    Held(AddressColumn),
    PortProjection {
        address: AddressColumn,
        bit: Box<[F128]>,
        writes: Vec<RamPortWriteColumn>,
    },
    Taken,
}

impl AddressColumnState {
    fn accepts_projection(&self) -> bool {
        match self {
            Self::Unwritten | Self::Held(_) => true,
            Self::PortProjection { .. } | Self::Taken => false,
        }
    }
}

/// Batch `memory.value`'s shared value core, built by the first value preparation; the
/// first take hook moves it into the batch.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum ValueGroupState {
    Unprepared,
    Prepared(ValGroup),
    Taken,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct AddressColumn {
    pub a_ram: Vec<F128>,
    pub table: CpuFieldBuffer,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct ValGroup {
    pub(crate) r_4: Vec<F128>,
    pub(crate) r_bit: Vec<F128>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) core: ValueCore,
}

impl<D: DigitWord> BinaryProofState<D> {
    pub fn take_read_weights(
        &mut self,
        point: &[F128],
        plan: &ScatterPlan<TraceView<D>>,
    ) -> Result<CpuFieldBuffer, KernelError<F128>> {
        Self::take_row_weights(&mut self.slots.read_weights, point, plan)
    }

    fn memory_error(error: MemoryError) -> KernelError<F128> {
        match error {
            MemoryError::UnsupportedAddressBits { .. } => KernelError::Unsupported {
                reason: "memory trace supports at most 32 RAM address bits",
            },
            MemoryError::InUse { .. } => KernelError::Lifecycle {
                resource: "memory trace",
                violation: LifecycleViolation::InUse,
            },
            _ => BinaryJoltKernelError::from(error).into(),
        }
    }

    /// Canonical lazy memory construction, shared by every memory consumer of
    /// batches `memory.read` and `memory.value`: the first call moves the source's RAM, register and
    /// store groups into the trace. Later calls share it; a taken trace is
    /// rejected and never rebuilt.
    pub fn memory_trace(&mut self) -> Result<Arc<MemoryTrace>, KernelError<F128>> {
        match &self.memory {
            MemoryTraceState::Held(memory) => return Ok(Arc::clone(memory)),
            MemoryTraceState::Taken => {
                return Err(KernelError::Lifecycle {
                    resource: "memory trace",
                    violation: LifecycleViolation::AlreadyTaken,
                })
            }
            MemoryTraceState::Unwritten => {}
        }
        let address_bits = self.trace.layout().fields().ram_index().bits();
        if address_bits > MAX_ADDRESS_BITS {
            return Err(Self::memory_error(MemoryError::UnsupportedAddressBits {
                bits: address_bits,
                supported: MAX_ADDRESS_BITS,
            }));
        }
        self.ensure_source()?;
        let ram = self.source.take_ram_group()?;
        let registers = self.source.take_register_group()?;
        let store = self.source.take_store_group()?;
        let memory = Arc::new(
            MemoryTrace::new(
                self.trace.layout().layout().configuration(),
                ram,
                registers,
                store,
            )
            .map_err(Self::memory_error)?,
        );
        self.memory = MemoryTraceState::Held(Arc::clone(&memory));
        Ok(memory)
    }

    /// Batch `reduce.cycles`'s RAM chunks: moved back out of a held trace once every memory
    /// core has released its handle, and refused, still held, while one has
    /// not. Without a trace the state becomes taken and the source's RAM group
    /// is taken directly, the fallback for a registry with no memory consumer.
    pub fn take_ram_group(&mut self) -> Result<PresentGroup, KernelError<F128>> {
        if matches!(&self.memory, MemoryTraceState::Held(memory) if Arc::strong_count(memory) != 1)
        {
            return Err(KernelError::Lifecycle {
                resource: "memory trace",
                violation: LifecycleViolation::InUse,
            });
        }
        match std::mem::replace(&mut self.memory, MemoryTraceState::Taken) {
            MemoryTraceState::Held(memory) => {
                MemoryTrace::into_ram_chunks(memory).map_err(Self::memory_error)
            }
            MemoryTraceState::Unwritten => self.source.take_ram_group(),
            MemoryTraceState::Taken => Err(KernelError::Lifecycle {
                resource: "memory trace",
                violation: LifecycleViolation::AlreadyTaken,
            }),
        }
    }

    /// Canonical publication, by batch `memory.read`'s RAM retirement after a successful
    /// finish. First value wins; `take_address` checks the point.
    pub fn publish_address(&mut self, address: AddressColumn) {
        if matches!(self.address, AddressColumnState::Unwritten) {
            self.address = AddressColumnState::Held(address);
        }
    }

    /// The scoped result contains both columns and supersedes a native-only publication.
    pub(crate) fn publish_port_projection(
        &mut self,
        scope: ProofScope,
        address: AddressColumn,
        bit: Box<[F128]>,
        writes: Vec<RamPortWriteColumn>,
    ) {
        if scope == self.scope && self.address.accepts_projection() {
            self.address = AddressColumnState::PortProjection {
                address,
                bit,
                writes,
            };
        }
    }

    /// Transfers the scoped read result at its address and bit points after
    /// retirement, including a published projection with no writers.
    /// A refused take preserves the slot.
    pub fn take_address_with_port_writes(
        &mut self,
        a_ram: &[F128],
        r_bit: &[F128],
    ) -> Result<(CpuFieldBuffer, Vec<RamPortWriteColumn>), KernelError<F128>> {
        let previous = std::mem::replace(&mut self.address, AddressColumnState::Taken);
        let violation = match previous {
            AddressColumnState::PortProjection {
                address,
                bit,
                writes,
            } if address.a_ram == a_ram && bit.as_ref() == r_bit => {
                return Ok((address.table, writes));
            }
            AddressColumnState::PortProjection { .. } => LifecycleViolation::PointMismatch,
            AddressColumnState::Taken => LifecycleViolation::AlreadyTaken,
            _ => LifecycleViolation::Unwritten,
        };
        self.address = previous;
        Err(KernelError::Lifecycle {
            resource: "RAM write projection",
            violation,
        })
    }

    /// Takes the RAM address column for an empty-event session at `a_ram`.
    /// Two refusals preserve the slot: a point mismatch against a held or
    /// device-published column, and a take on the device RAM route before the
    /// device publishes. An unwritten CPU column is built from the memory trace
    /// after the slot becomes `Taken`, so a wrong-width point there consumes the slot.
    pub fn take_address(&mut self, a_ram: &[F128]) -> Result<CpuFieldBuffer, KernelError<F128>> {
        if self.has_scoped_ram() {
            return Err(KernelError::InvariantViolation {
                reason: "occupied RAM ports require taking the write projection",
            });
        }
        if matches!(&self.address, AddressColumnState::Held(address) if address.a_ram != a_ram) {
            return Err(KernelError::Lifecycle {
                resource: "RAM address column",
                violation: LifecycleViolation::PointMismatch,
            });
        }
        match std::mem::replace(&mut self.address, AddressColumnState::Taken) {
            AddressColumnState::Held(address) => Ok(address.table),
            AddressColumnState::Unwritten => {
                let memory = self.memory_trace()?;
                let table = address_column(&memory, a_ram).map_err(BinaryJoltKernelError::from)?;
                CpuResidency::from_host(&(), table).map_err(KernelError::backend)
            }
            AddressColumnState::Taken => Err(KernelError::Lifecycle {
                resource: "RAM address column",
                violation: LifecycleViolation::AlreadyTaken,
            }),
            projection @ AddressColumnState::PortProjection { .. } => {
                self.address = projection;
                Err(KernelError::Lifecycle {
                    resource: "RAM write projection",
                    violation: LifecycleViolation::PointMismatch,
                })
            }
        }
    }
}

/// Resolves both device read inputs before any batch `memory.read` fault or preparation.
pub struct TakeReadChecks<'a> {
    pub initial: InitialRam<'a>,
}
impl<D: DigitWord> ApplyState<TakeReadChecks<'_>> for BinaryProofState<D> {
    type Output = Result<(), BinaryJoltProverError>;
    fn apply_state(&mut self, _request: TakeReadChecks<'_>) -> Self::Output {
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "invalid fixtures fail their enclosing test"
)]
mod tests {
    use super::{AddressColumn, AddressColumnState, BinaryProofState};
    use crate::key::StaticBytecode;
    use crate::optimized::ram::{RamKernel, RamReadCheckingPrepare};
    use crate::plane::{BinaryJoltWitness, TraceRef, WitnessTrace};
    use binary_jolt_arith::{Bytecode, CycleFacts, Layout};
    use binary_jolt_kernels::memory::ports::{
        RamPortAccess, RamPortEvents, RamPortId, RamPortWord,
    };
    use binary_jolt_kernels::residency::{CpuResidency, Residency};
    use binary_jolt_verifier::stages::memory::read::ram_read_checking::RamReadChecking;
    use jolt_field::F128;
    use jolt_kernels::{KernelError, LifecycleViolation, SumcheckKernel};
    use jolt_program::image::decode::decode_instruction;
    use jolt_riscv::RV64I;
    use jolt_sumcheck::ProveRounds;

    fn projection_witness(access: Option<RamPortAccess>) -> BinaryJoltWitness {
        let layout = Layout::new(1, 5, 0).unwrap();
        let instructions = [
            decode_instruction(0x6f, 0, false, RV64I).unwrap(),
            decode_instruction(0x0030_b023, 4, false, RV64I).unwrap(),
        ];
        let bytecode =
            StaticBytecode::new(Bytecode::preprocess(&instructions, &layout).unwrap()).unwrap();
        let ports = RamPortEvents::new(
            2,
            32,
            access.map(|access| {
                (
                    0,
                    RamPortWord {
                        id: RamPortId {
                            family: 3,
                            record: 0,
                            port: 0,
                            lane: 0,
                        },
                        address: 1,
                        access,
                    },
                )
            }),
        )
        .unwrap();
        let mut registers = vec![0; layout.configuration().register_count()];
        registers[1] = 8;
        registers[3] = 4;
        let facts = [
            CycleFacts::default(),
            CycleFacts {
                bytecode_index: 1,
                rs2_value: 8,
                rd_pre_value: 4,
                rd_post_value: 4,
                ram_word_index: 1,
                ram_pre_value: 2 ^ access.and_then(RamPortAccess::delta).unwrap_or(0),
                ram_post_value: 4,
                ..CycleFacts::default()
            },
        ];
        BinaryJoltWitness::from_facts_with_ram_ports(
            layout,
            bytecode,
            &facts,
            vec![(0, 1), (1, 2)],
            registers,
            ports,
        )
        .unwrap()
    }

    fn finish_ram_read(
        session: &mut BinaryProofState,
        trace: TraceRef<'_, u64>,
        relation: &RamReadChecking<F128>,
        a_ram: [F128; 5],
    ) -> Box<RamKernel> {
        let mut cpu =
            RamReadCheckingPrepare::cpu_kernel(session, trace.plane_view(), relation, None)
                .unwrap();
        let cycle_point = F128::from_raw(7);
        let mut claim = F128::from_raw(1);
        let mut bind = None;
        for (round, r) in a_ram.into_iter().chain([cycle_point]).enumerate() {
            claim = cpu.prove_round(bind, round, claim).unwrap().evaluate(r);
            bind = Some(r);
        }
        cpu.finish_rounds(cycle_point).unwrap();
        Box::new(cpu)
    }

    // keep: (b) a refused scoped take preserves the eventual native and port columns
    #[test]
    fn port_projection_take_requires_retirement_and_both_points() {
        let f = F128::from_raw;
        let r_bit = [f(0); 6];
        let a_ram = [3, 0, 0, 0, 0].map(f);
        let native_column = [f(2), f(3)];
        let native_address = || {
            let Ok(table) = CpuResidency::from_host(&(), native_column.to_vec());
            AddressColumn {
                a_ram: a_ram.to_vec(),
                table,
            }
        };
        let check_error = |result: Result<_, KernelError<F128>>, expected| {
            assert!(matches!(
                result,
                Err(KernelError::Lifecycle { resource: "RAM write projection", violation })
                    if violation == expected
            ));
        };
        for delta in [None, Some(1), Some(0)] {
            let access = match delta {
                None => RamPortAccess::Read { old: Some(2) },
                Some(delta) => RamPortAccess::Write {
                    old: Some(2),
                    delta,
                },
            };
            let witness = projection_witness(Some(access));
            let WitnessTrace::Narrow(trace) = &witness.trace else {
                panic!("the fixture uses narrow digits");
            };
            let trace = TraceRef::new(witness.view(), trace);
            let relation =
                RamReadChecking::new(trace.plane_view().layout, r_bit.to_vec(), vec![f(0)])
                    .unwrap();
            let starting_addresses = [
                AddressColumnState::Unwritten,
                AddressColumnState::Held(native_address()),
            ];
            for address in starting_addresses {
                let mut session = BinaryProofState::for_witness(trace).unwrap();
                let initial_state = std::mem::discriminant(&address);
                session.address = address;
                let check_native_refusal = |session: &mut BinaryProofState| {
                    assert!(matches!(
                        session.take_address(&a_ram),
                        Err(KernelError::InvariantViolation {
                            reason: "occupied RAM ports require taking the write projection"
                        })
                    ));
                };
                check_native_refusal(&mut session);
                check_error(
                    session.take_address_with_port_writes(&a_ram, &r_bit),
                    LifecycleViolation::Unwritten,
                );
                assert_eq!(std::mem::discriminant(&session.address), initial_state);
                if let AddressColumnState::Held(address) = session.address_state() {
                    assert_eq!(address.a_ram, a_ram);
                    assert_eq!(address.table, native_column);
                }
                finish_ram_read(&mut session, trace, &relation, a_ram).park_residue(&mut session);
                check_native_refusal(&mut session);
                session.publish_address(native_address());
                check_error(
                    session.take_address_with_port_writes(&[f(0); 5], &r_bit),
                    LifecycleViolation::PointMismatch,
                );
                check_error(
                    session.take_address_with_port_writes(&a_ram, &[f(1); 6]),
                    LifecycleViolation::PointMismatch,
                );
                let (native, writes) = session
                    .take_address_with_port_writes(&a_ram, &r_bit)
                    .unwrap();
                assert_eq!(native, native_column);
                let expected: Vec<_> = delta
                    .into_iter()
                    .map(|d| (3, vec![(0, f(3 * u128::from(d)))]))
                    .collect();
                let writes: Vec<_> = writes
                    .into_iter()
                    .map(|column| (column.family, column.values))
                    .collect();
                assert_eq!(writes, expected);
                check_error(
                    session.take_address_with_port_writes(&a_ram, &r_bit),
                    LifecycleViolation::AlreadyTaken,
                );
            }
        }

        let witness = projection_witness(None);
        let WitnessTrace::Narrow(trace) = &witness.trace else {
            panic!("the fixture uses narrow digits");
        };
        let trace = TraceRef::new(witness.view(), trace);
        let mut unwritten = BinaryProofState::for_witness(trace).unwrap();
        assert_eq!(unwritten.take_address(&a_ram).unwrap(), native_column);
        let mut held = BinaryProofState::for_witness(trace).unwrap();
        held.publish_address(native_address());
        assert_eq!(held.take_address(&a_ram).unwrap(), native_column);
    }

    // keep: (b) only the preparing session may publish a scoped RAM read result
    #[test]
    fn foreign_scoped_ram_retirement_leaves_destination_projection_intact() {
        let f = F128::from_raw;
        let witness = projection_witness(Some(RamPortAccess::Write {
            old: Some(2),
            delta: 1,
        }));
        let WitnessTrace::Narrow(trace) = &witness.trace else {
            panic!("the fixture uses narrow digits");
        };
        let trace = TraceRef::new(witness.view(), trace);
        let bit = [f(0); 6];
        let relation =
            RamReadChecking::new(trace.plane_view().layout, bit.to_vec(), vec![f(0)]).unwrap();
        let a_ram = [3, 0, 0, 0, 0].map(f);

        for foreign_first in [true, false] {
            // Both sessions borrow the same witness. Their results belong to distinct proof scopes.
            let mut origin = BinaryProofState::for_witness(trace).unwrap();
            let mut destination = BinaryProofState::for_witness(trace).unwrap();
            let foreign = finish_ram_read(&mut origin, trace, &relation, [f(0); 5]);
            let own = finish_ram_read(&mut destination, trace, &relation, a_ram);
            if foreign_first {
                foreign.park_residue(&mut destination);
                assert!(matches!(
                    destination.address_state(),
                    AddressColumnState::Unwritten
                ));
                own.park_residue(&mut destination);
            } else {
                own.park_residue(&mut destination);
                foreign.park_residue(&mut destination);
            }
            let (native, writes) = destination
                .take_address_with_port_writes(&a_ram, &bit)
                .unwrap();
            assert_eq!(native, [f(2), f(3)]);
            let [column] = writes.as_slice() else {
                panic!("expected one writer family");
            };
            assert_eq!(column.family, 3);
            assert_eq!(column.values, [(0, f(3))]);
        }
    }
}
