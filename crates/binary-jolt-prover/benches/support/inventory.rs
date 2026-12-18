//! Exact capacity laws for the prover pipeline's allocations. Equal sizes can have
//! several owners; the inventory lists every candidate, never a guessed owner.

use binary_jolt_arith::BitLinearMap;
use binary_jolt_arith::{BitsRow, CycleFacts};
use binary_jolt_kernels::memory::MemoryTrace;
use binary_jolt_kernels::packed::buckets::BucketPlacement;
use binary_jolt_kernels::par::CycleChunks;
use binary_jolt_kernels::ram::{RamCore, RamOptions};
use binary_jolt_kernels::router::cycle::RoutersCycleCore;
use binary_jolt_kernels::router::fold::FoldLayout;
use binary_jolt_kernels::router::shape::RouteEntry as CoreRouteEntry;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::optimized::routers::router_shapes;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::plane::{DigitWord, TraceRef, WitnessTraceRef};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::public::routes::{RouteTensors, ROUTERS};
use binary_jolt_verifier::whir::error::{checked_product, WhirError, WhirPart};
use binary_jolt_verifier::whir::merkle::Digest;
use binary_jolt_verifier::whir::params::Schedule;
use jolt_field::F128;
use jolt_sumcheck::ProveRounds;
use std::collections::BTreeSet;
use std::error::Error;
use std::mem::{align_of, size_of, size_of_val};
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use thiserror::Error;

struct MemoryRow {
    sizes: Vec<usize>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub(super) enum InventoryError {
    #[error("unexplained allocation entry {entry}: {bytes} requested bytes in phase {phase}")]
    Unexplained {
        entry: usize,
        bytes: usize,
        phase: usize,
    },
    #[error("allocation inventory overflowed by {events} events")]
    Overflow { events: usize },
}

pub struct Inventory {
    rows: Vec<MemoryRow>,
}
impl Inventory {
    pub(super) fn pipeline(
        witness: &BinaryJoltWitness,
        include_witness: bool,
    ) -> Result<Self, Box<dyn Error>> {
        match witness.trace() {
            WitnessTraceRef::Narrow(trace) => Self::pipeline_typed(witness, trace, include_witness),
            WitnessTraceRef::Wide(trace) => Self::pipeline_typed(witness, trace, include_witness),
        }
    }

    fn pipeline_typed<D: DigitWord>(
        witness: &BinaryJoltWitness,
        trace: TraceRef<'_, D>,
        include_witness: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let cycles = witness.cycle_count();
        let rows = witness.bytecode().rows().len();
        let tensors = RouteTensors::lane(witness.layout(), false)?;
        let shapes = router_shapes(
            &TraceLayout::new(witness.layout()),
            witness.layout(),
            &tensors,
        )?;
        let mut state = BinaryProofState::for_witness(trace)?;
        let trace = state.prepare_source()?;
        let mut values = vec![Vec::new(); shapes.len()];
        values[0] = FoldLayout::byte_bucket_values(
            &witness.variant_cycles().map(|count| count as usize),
            FoldLayout::DEFAULT_BYTE_BUCKET_LIMIT,
        );
        let fold = FoldLayout::new(&trace, &shapes, &values)?;
        let mut inventory = Self {
            rows: vec![
                MemoryRow {
                    sizes: vec![
                        0,
                        cycles,
                        2 * cycles,
                        3 * cycles,
                        4 * cycles,
                        8 * cycles,
                        16 * cycles,
                        48 * cycles,
                    ],
                },
                MemoryRow {
                    sizes: vec![2 * rows, 8 * rows, 16 * rows],
                },
                MemoryRow {
                    sizes: vec![
                        witness.layout().bytecode_ra().len() * cycles,
                        witness.layout().ram_ra().len() * cycles,
                        RoutersCycleCore::columns(&shapes).len() * cycles,
                    ],
                },
                MemoryRow {
                    sizes: vec![16 * fold.entries(), 16 * fold.row_entries()],
                },
                MemoryRow {
                    sizes: shapes
                        .iter()
                        .flat_map(|shape| [16 * shape.fold_len(), 8 * shape.fold_len()])
                        .collect(),
                },
            ],
        };
        let mut routing_support = Vec::with_capacity(2 * ROUTERS.len());
        for router in ROUTERS {
            let entries = tensors.entries(router)?;
            routing_support.extend([
                size_of_val(entries.as_slice()),
                entries.len() * size_of::<CoreRouteEntry>(),
            ]);
        }
        inventory.rows.extend([
            MemoryRow {
                sizes: vec![32 * BucketPlacement::Byte.position_offset(1) * size_of::<F128>()],
            },
            MemoryRow {
                sizes: vec![16 * witness.initial_ram().len()],
            },
            MemoryRow {
                sizes: witness
                    .layout()
                    .bytecode_ra()
                    .iter()
                    .scan(rows, |remaining, chunk| {
                        *remaining >>= chunk.bits();
                        Some(16 * *remaining)
                    })
                    .collect(),
            },
            MemoryRow {
                sizes: routing_support,
            },
            MemoryRow {
                // Prefix sums along the 127 diagonals of a 64-aligned block.
                sizes: vec![size_of::<F128>() * (64 * 64 + 127)],
            },
        ]);
        let memory = Arc::new(MemoryTrace::new(
            witness.layout().configuration(),
            state.source_mut().take_ram_group()?,
            state.source_mut().take_register_group()?,
            state.source_mut().take_store_group()?,
        )?);
        let address_bits = memory.address_bits();
        let chunks = CycleChunks::new(cycles.ilog2() as usize, 0)?;
        let options = RamOptions::default();
        inventory.rows.push(MemoryRow {
            sizes: vec![
                4 * (cycles / chunks.chunk_len()).min(64)
                    * (1 << (address_bits - options.phase_bits.min(address_bits))),
            ],
        });
        // Field values do not affect the entry partitions, initial-index support or checkpoint capacities.
        let zero = F128::from_raw(0);
        let mut core = RamCore::new(
            memory,
            Arc::new(vec![zero; cycles]),
            witness.initial_ram(),
            Arc::new(BitLinearMap::new(&[zero; 64])),
            &vec![zero; cycles.ilog2() as usize],
            options,
        )?;
        for round in 0..=address_bits {
            let _ = core.prove_round((round != 0).then_some(zero), round, zero)?;
        }
        let statistics = core.phase_statistics();
        inventory.rows.extend([
            MemoryRow {
                sizes: statistics
                    .iter()
                    .flat_map(|[_, entries, stores, _]| {
                        [
                            16 * entries,
                            4 * entries,
                            8 * entries.div_ceil(64),
                            16 * stores,
                        ]
                    })
                    .collect(),
            },
            MemoryRow {
                sizes: statistics
                    .iter()
                    .map(|[_, _, _, checkpoint_cells]| 16 * checkpoint_cells)
                    .collect(),
            },
        ]);
        let mut initial_sizes = Vec::new();
        let mut removed = 0;
        for width in std::iter::once(0).chain(statistics.iter().map(|[width, ..]| *width)) {
            removed += width;
            let count = witness
                .initial_ram()
                .iter()
                .map(|&(index, _)| index >> removed)
                .collect::<BTreeSet<_>>()
                .len();
            initial_sizes.extend([4 * count, 16 * count]);
        }
        inventory.rows.push(MemoryRow {
            sizes: initial_sizes,
        });
        if include_witness {
            inventory.rows.extend([
                MemoryRow {
                    sizes: vec![size_of::<CycleFacts>() * cycles],
                },
                MemoryRow {
                    // The witness rows with and without the `Arc` slice header, the trace words and the digits.
                    sizes: {
                        let bits = size_of::<BitsRow>() * witness.bits().len();
                        let header =
                            (2 * size_of::<AtomicUsize>()).next_multiple_of(align_of::<BitsRow>());
                        vec![bits, bits + header, 8 * cycles, size_of::<D>() * cycles]
                    },
                },
                MemoryRow {
                    sizes: vec![8 * (1 << witness.layout().log_K_ram())],
                },
            ]);
        }
        inventory.rows.extend(Self::commitment_rows(BitsGeometry {
            log_rows: cycles.ilog2() as usize + witness.layout().log_sheets(),
        })?);
        Ok(inventory)
    }

    fn commitment_rows(geometry: BitsGeometry) -> Result<Vec<MemoryRow>, WhirError> {
        let schedule = Schedule::new(geometry)?;
        let power = |exponent: usize| {
            1usize
                .checked_shl(exponent as u32)
                .ok_or(WhirError::LengthOverflow {
                    part: WhirPart::Leaves,
                })
        };
        let capacity =
            |element_size, count| checked_product(WhirPart::Leaves, &[element_size, count]);
        let mut codewords = Vec::new();
        let mut trees = Vec::new();
        let mut messages = vec![capacity(size_of::<F128>(), power(geometry.log_rows)?)?];
        let mut domains = Vec::new();
        for (index, level) in schedule.levels().iter().enumerate() {
            let positions = power(level.d)?;
            codewords.push(capacity(level.leaf_bytes, positions)?);
            trees.push(capacity(
                size_of::<Digest>(),
                capacity(2, positions)?
                    .checked_sub(1)
                    .ok_or(WhirError::LengthOverflow {
                        part: WhirPart::Digests,
                    })?,
            )?);
            messages.push(capacity(size_of::<F128>(), power(level.c)?)?);
            if index + 1 < schedule.levels().len() {
                domains.push(capacity(size_of::<F128>(), positions)?);
            }
        }
        Ok(vec![
            MemoryRow { sizes: codewords },
            MemoryRow { sizes: trees },
            MemoryRow { sizes: messages },
            MemoryRow { sizes: domains },
            MemoryRow {
                sizes: vec![
                    capacity(16 * 256 * 2, size_of::<F128>())?,
                    capacity(size_of::<F128>(), power(geometry.log_rows / 2)?)?,
                    capacity(size_of::<F128>(), power(geometry.log_rows.div_ceil(2))?)?,
                ],
            },
        ])
    }

    /// Checks the captured session after workers join and before any inventory
    /// construction can replace the allocator's event buffer.
    pub(super) fn validate(
        &self,
        events: &[(usize, usize)],
        overflow: usize,
    ) -> Result<(), InventoryError> {
        if overflow != 0 {
            return Err(InventoryError::Overflow { events: overflow });
        }
        for (entry, &(bytes, phase)) in events.iter().enumerate() {
            if !self.rows.iter().any(|row| row.sizes.contains(&bytes)) {
                return Err(InventoryError::Unexplained {
                    entry,
                    bytes,
                    phase,
                });
            }
        }
        Ok(())
    }
}
