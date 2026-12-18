//! Collection convenience for callers that need random access to chunk witnesses.
use binary_jolt_arith::TraceExponent;
use std::vec::IntoIter;

use crate::{
    commitment::BitsCommitmentProver,
    continuation::{ChunkAssembler, ChunkBuilder, ChunkWitness, ChunkingError},
    prover::ProverPreprocessing,
};
use binary_jolt_arith::{
    family::binary::{CarrylessRecord, GfRecord},
    records::{BigintCallRecord, ExecutionRecords, KeccakRecord},
};
use binary_jolt_arith::{straddle::StraddleCycle, CycleFacts};
use binary_jolt_isa::{GfPairWords, PortCycle};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_verifier::statement::Statement;

/// Collected chunks and snapshots in cut order.
pub struct ChunkWitnesses {
    pub chunks: Vec<ChunkWitness>,
    pub snapshots: Vec<Snapshot>,
}

/// Collects the streaming builder, retaining all witnesses until the caller drops them.
pub fn chunk_execution<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    log_T: TraceExponent,
    facts: &[CycleFacts],
    ram_exponents: Option<&[u8]>,
    parameters: &S::TraceParameters,
) -> Result<ChunkWitnesses, ChunkingError> {
    ChunkBuilder::new(preprocessing, statement, log_T, ram_exponents, parameters)?
        .with_validated_trace(facts)?
        .collect_chunks(facts)
}

/// Collects continuation chunks over the adapter's facts and ordered port calls.
pub fn chunk_execution_with_ports<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    log_T: TraceExponent,
    facts: &[CycleFacts],
    port_calls: &[PortCycle],
    ram_exponents: Option<&[u8]>,
    parameters: &S::TraceParameters,
) -> Result<ChunkWitnesses, ChunkingError> {
    let mut builder =
        ChunkBuilder::new(preprocessing, statement, log_T, ram_exponents, parameters)?;
    builder.queue_port_calls(port_calls)?;
    builder.with_validated_trace(facts)?.collect_chunks(facts)
}

impl<S: BitsCommitmentProver> ChunkBuilder<'_, S> {
    /// Queues a batch's port calls before its facts.
    pub fn queue_port_calls(&mut self, port_calls: &[PortCycle]) -> Result<(), ChunkingError> {
        self.queue_ports(port_calls, &[])
    }

    /// Queues a batch's port calls and fused straddles before its facts.
    pub fn queue_ports(
        &mut self,
        calls: &[PortCycle],
        straddles: &[StraddleCycle],
    ) -> Result<(), ChunkingError> {
        self.cut.queue_ports(calls, straddles)
    }

    /// Builds the queued chunks in order and collects their witnesses and snapshots.
    pub fn collect_chunks(mut self, facts: &[CycleFacts]) -> Result<ChunkWitnesses, ChunkingError> {
        let mut collected = ChunkWitnesses {
            chunks: Vec::new(),
            snapshots: Vec::new(),
        };
        for &fact in facts {
            if let Some(chunk) = self.push(fact)? {
                collected.push(chunk);
            }
        }
        loop {
            let chunk = self.finish_next()?;
            let terminal = chunk.is_terminal();
            collected.push(chunk);
            if terminal {
                return Ok(collected);
            }
        }
    }
}

impl<S: BitsCommitmentProver> ChunkAssembler<'_, S> {
    pub(super) fn take_supplied_records(
        &mut self,
        rows: usize,
        terminal: bool,
    ) -> Result<Option<SuppliedChunk>, ChunkingError> {
        self.supplied_records
            .as_mut()
            .map(|records| records.take_chunk(rows, terminal))
            .transpose()
    }
}

pub(super) struct SuppliedChunk {
    pub records: ExecutionRecords,
    pub gf_pairs: Option<Vec<GfPairWords>>,
}

pub(super) struct SuppliedRecords {
    start: usize,
    bigint: IntoIter<BigintCallRecord>,
    keccak: IntoIter<KeccakRecord>,
    gf: IntoIter<GfRecord>,
    gf_pairs: Option<IntoIter<GfPairWords>>,
    carryless: IntoIter<CarrylessRecord>,
}

impl From<ExecutionRecords> for SuppliedRecords {
    fn from(records: ExecutionRecords) -> Self {
        Self {
            start: 0,
            bigint: records.bigint.into_iter(),
            keccak: records.keccak.into_iter(),
            gf: records.gf.into_iter(),
            gf_pairs: None,
            carryless: records.carryless.into_iter(),
        }
    }
}

impl SuppliedRecords {
    pub(super) fn with_pairs(mut self, pairs: Vec<GfPairWords>) -> Self {
        self.gf_pairs = Some(pairs.into_iter());
        self
    }

    fn take_chunk(&mut self, rows: usize, terminal: bool) -> Result<SuppliedChunk, ChunkingError> {
        fn take_before<T, C: Ord>(
            records: &mut IntoIter<T>,
            end: C,
            terminal: bool,
            cycle: impl Fn(&T) -> C,
            rebase: impl Fn(&mut T) -> Option<()>,
        ) -> Result<Vec<T>, ChunkingError> {
            let count = records
                .as_slice()
                .partition_point(|record| cycle(record) < end);
            if terminal && count != records.len() {
                return Err(ChunkingError::Dimension);
            }
            records
                .by_ref()
                .take(count)
                .map(|mut record| {
                    rebase(&mut record).ok_or(ChunkingError::Dimension)?;
                    Ok(record)
                })
                .collect()
        }

        let start = self.start;
        let end = start.checked_add(rows).ok_or(ChunkingError::Dimension)?;
        let (start64, end64) = (start as u64, end as u64);
        let chunk = ExecutionRecords {
            bigint: take_before(
                &mut self.bigint,
                end,
                terminal,
                |record| record.cycle,
                |record| {
                    record.cycle = record.cycle.checked_sub(start)?;
                    Some(())
                },
            )?,
            keccak: take_before(
                &mut self.keccak,
                end,
                terminal,
                |record| record.cycle,
                |record| {
                    record.cycle = record.cycle.checked_sub(start)?;
                    Some(())
                },
            )?,
            gf: take_before(
                &mut self.gf,
                end64,
                terminal,
                |record| record.cycle,
                |record| {
                    record.cycle = record.cycle.checked_sub(start64)?;
                    Some(())
                },
            )?,
            carryless: take_before(
                &mut self.carryless,
                end64,
                terminal,
                |record| record.cycle,
                |record| {
                    record.cycle = record.cycle.checked_sub(start64)?;
                    Some(())
                },
            )?,
        };
        let gf_pairs = self
            .gf_pairs
            .as_mut()
            .map(|pairs| {
                take_before(
                    pairs,
                    end64,
                    terminal,
                    |pair| pair.cycle,
                    |pair| {
                        pair.cycle = pair.cycle.checked_sub(start64)?;
                        Some(())
                    },
                )
            })
            .transpose()?;
        self.start = end;
        Ok(SuppliedChunk {
            records: chunk,
            gf_pairs,
        })
    }
}

impl ChunkWitnesses {
    fn push(&mut self, mut chunk: ChunkWitness) {
        self.snapshots.extend(chunk.snapshot_out.take());
        self.chunks.push(chunk);
    }
}
