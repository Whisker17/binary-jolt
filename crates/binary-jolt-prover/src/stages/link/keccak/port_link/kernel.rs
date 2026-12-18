//! The early members' compact shared tables and their hosted provers.

use crate::stages::hosted::device::{HostedDeviceSpec, KeccakLinkSpec};
use crate::stages::hosted::HostedProver;
use crate::stages::link::ports::DigitRead;
use crate::stages::link::RecordPrepareError;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_kernels::link::{
    PendingFolds, ProductTerm as KernelTerm, RecordKernel, SharedColumnTable, SharedRecordTable,
};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::link::keccak_port::link::{
    LinkColumn, LinkMember, LinkOutput, STAGE,
};
use binary_jolt_verifier::stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape};
use binary_jolt_verifier::stages::link::pointer::{AuxRead, PointerLayout};
use binary_jolt_verifier::stages::link::record::RecordRelation;
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::VerifierError;
use rayon::prelude::*;

/// Live records per worker task when building the output prefixes.
const RECORD_BLOCK: usize = 512;

enum CompiledOutput {
    Flag(usize),
    Cycle(DigitRead),
}

impl CompiledOutput {
    fn new(
        output: LinkOutput,
        read: Option<&AuxRead>,
        layout: &PointerLayout,
    ) -> Result<Self, RecordPrepareError> {
        Ok(match output {
            LinkOutput::Flag(flag) => Self::Flag(flag),
            LinkOutput::Cycle(_) | LinkOutput::Mirror(_) | LinkOutput::Padding(_) => {
                let read = read.ok_or_else(|| prepare_error("a cycle output without its read"))?;
                let weights = read.weights();
                if weights.len() != layout.aux_columns() {
                    return Err(prepare_error("a cycle read does not match its layout"));
                }
                Self::Cycle(DigitRead::new(
                    layout,
                    |column| weights.get(column).copied().unwrap_or_default(),
                    read.constant(),
                ))
            }
        })
    }

    #[inline]
    fn value(&self, record: &KeccakPortRecord) -> F128 {
        match self {
            Self::Flag(flag) => {
                if record.flags.get(*flag).copied().unwrap_or(false) {
                    F128::one()
                } else {
                    F128::zero()
                }
            }
            Self::Cycle(read) => read.at(record.cycle),
        }
    }
}

/// Shared equality weights, flags and cycle reads over the record cube.
pub(super) struct LinkTables {
    partition: KeccakPartition,
    wire: Vec<LinkOutput>,
    outputs: Vec<SharedRecordTable>,
    r_link: Vec<F128>,
    calls: SharedRecordTable,
}

/// Ordered columns of `member`: its check columns followed by any missing wire
/// outputs when `member` is the `GroupFlags` sender.
pub fn link_member_columns(member: &LinkMember, wire: &[LinkOutput]) -> Vec<LinkColumn> {
    let mut columns = member.columns().to_vec();
    if member.check().relation() == RecordRelation::GroupFlags {
        for &output in wire {
            if !columns.contains(&LinkColumn::Output(output)) {
                columns.push(LinkColumn::Output(output));
            }
        }
    }
    columns
}

impl LinkTables {
    /// Trailing dead records join the periodic tail, so the prefixes hold
    /// only the records up to the last live one.
    pub(super) fn new(
        shape: &KeccakPortShape,
        records: &[KeccakPortRecord],
        reads: Vec<Option<AuxRead>>,
        r_link: &[F128],
    ) -> Result<Self, RecordPrepareError> {
        let record_bits = shape.record_bits();
        let fits = 1_usize
            .checked_shl(u32::try_from(record_bits).unwrap_or(u32::MAX))
            .is_some_and(|calls| records.len() <= calls);
        if !fits {
            return Err(prepare_error("more records than the record cube"));
        }
        if r_link.len() != record_bits {
            return Err(prepare_error("r_link spans the record bits"));
        }
        let dead = shape.dead();
        let live = records.iter().rposition(|record| record != dead);
        let live = records
            .get(..live.map_or(0, |last| last + 1))
            .unwrap_or_default();
        let layout = shape.cycle_layout();
        let cycle_bits = layout.bits();
        let wire = shape.link_outputs();
        if reads.len() != wire.len() {
            return Err(prepare_error("one read per early output"));
        }
        let columns = wire
            .iter()
            .copied()
            .zip(&reads)
            .map(|(output, read)| CompiledOutput::new(output, read.as_ref(), layout))
            .collect::<Result<Vec<_>, _>>()?;
        let mut prefixes: Vec<Vec<F128>> = columns
            .iter()
            .map(|_| unsafe_allocate_zero_vec(live.len()))
            .collect();
        let mut blocks: Vec<Vec<&mut [F128]>> = (0..live.len().div_ceil(RECORD_BLOCK))
            .map(|_| Vec::with_capacity(columns.len()))
            .collect();
        for prefix in &mut prefixes {
            for (block, slots) in blocks.iter_mut().zip(prefix.chunks_mut(RECORD_BLOCK)) {
                block.push(slots);
            }
        }
        (blocks.into_par_iter().zip(live.par_chunks(RECORD_BLOCK))).try_for_each(
            |(block, records)| {
                if records.iter().any(|record| record.cycle >> cycle_bits != 0) {
                    return Err(prepare_error("a cycle index outside its layout"));
                }
                for (slots, column) in block.into_iter().zip(&columns) {
                    for (slot, record) in slots.iter_mut().zip(records) {
                        *slot = column.value(record);
                    }
                }
                Ok::<_, RecordPrepareError>(())
            },
        )?;
        if dead.cycle >> cycle_bits != 0 {
            return Err(prepare_error("a dead cycle index outside its layout"));
        }
        let outputs = columns
            .into_iter()
            .zip(prefixes)
            .map(|(column, prefix)| {
                let pad = column.value(dead);
                Ok(SharedRecordTable::new(record_bits, prefix, vec![pad])?)
            })
            .collect::<Result<_, RecordPrepareError>>()?;
        let calls =
            SharedRecordTable::new(record_bits, equality_table(r_link)?, vec![F128::zero()])?;
        Ok(Self {
            partition: shape.partition(),
            wire,
            outputs,
            r_link: r_link.to_vec(),
            calls,
        })
    }

    /// GroupFlags folds every wire output, including reads used by the other checks.
    pub(super) fn prover(&self, member: &LinkMember) -> Result<LinkProver, RecordPrepareError> {
        let check = member.check();
        let sends = check.relation() == RecordRelation::GroupFlags;
        let geometry = check.geometry();
        let columns = link_member_columns(member, &self.wire);
        let tables = (columns.iter())
            .map(|&column| {
                let table = match column {
                    LinkColumn::Equality => {
                        if member.point() != self.r_link {
                            return Err(prepare_error("an equality outside the member point"));
                        }
                        self.calls.clone()
                    }
                    LinkColumn::Output(output) => (self.wire.iter())
                        .position(|&other| other == output)
                        .and_then(|index| self.outputs.get(index))
                        .ok_or_else(|| prepare_error("a member output outside the wire"))?
                        .clone(),
                };
                Ok(SharedColumnTable {
                    table,
                    variables: (0..geometry.rounds())
                        .map(|round| column.scope().contains(geometry, round))
                        .collect(),
                    common_weight: column == LinkColumn::Equality,
                })
            })
            .collect::<Result<Vec<_>, RecordPrepareError>>()?;
        let terms = (check.terms().iter())
            .map(|term| KernelTerm {
                coefficient: term.coefficient,
                factors: term.factors.clone(),
            })
            .collect();
        let kernel = RecordKernel::from_shared(check.rounds(), tables, terms)?;
        let sent = if sends {
            let column = |output| {
                columns
                    .iter()
                    .position(|&column| column == LinkColumn::Output(output))
            };
            let sent = self
                .wire
                .iter()
                .map(|&output| column(output))
                .collect::<Option<_>>();
            Some(sent.ok_or_else(|| prepare_error("an early output outside GroupFlags"))?)
        } else {
            None
        };
        Ok(LinkProver {
            partition: self.partition,
            input: kernel.initial_sum(),
            kernel,
            degrees: check.degrees(),
            sent,
            member: member.clone(),
            wire: self.wire.clone(),
        })
    }

    /// Lets the initial tables expire once every member advances past them.
    pub(super) fn release(&self) -> Result<(), RecordPrepareError> {
        for table in self.outputs.iter().chain([&self.calls]) {
            table.release_initial()?;
        }
        Ok(())
    }
}

fn prepare_error(reason: &str) -> RecordPrepareError {
    RecordPrepareError::Verifier(VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_owned(),
    })
}

/// An early member's kernel. GroupFlags sends the endpoint's output columns.
pub(super) struct LinkProver {
    partition: KeccakPartition,
    kernel: RecordKernel,
    input: F128,
    degrees: Vec<usize>,
    /// The GroupFlags column of each early output, in wire order.
    sent: Option<Vec<usize>>,
    member: LinkMember,
    wire: Vec<LinkOutput>,
}

impl ProveRounds<F128> for LinkProver {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.kernel.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.kernel.finish_rounds(bind)
    }
}

impl HostedProver for LinkProver {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::KeccakLink(KeccakLinkSpec {
            partition: Some(self.partition),
            kernel: &self.kernel,
            outputs: self.sent.as_deref().unwrap_or_default(),
            check: Some((&self.member, &self.wire)),
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn pending_folds(&self) -> PendingFolds<'_> {
        self.kernel.pending_folds()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let Some(sent) = &self.sent else {
            return Ok(Vec::new());
        };
        let endpoint = self.kernel.endpoint().map_err(SumcheckError::backend)?;
        let outputs = sent.iter().map(|&column| endpoint.get(column).copied());
        outputs.collect::<Option<_>>().ok_or_else(|| {
            SumcheckError::backend(prepare_error("an early output outside GroupFlags"))
        })
    }
}

/// Only the transcript prelude runs on the host. The resident projection supplies
/// all rounds and GroupFlags outputs from the authenticated headers.
pub(super) struct ResidentLink {
    pub(super) degrees: Vec<usize>,
    pub(super) input: F128,
}

impl ProveRounds<F128> for ResidentLink {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        _: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(prepare_error(
            "resident Keccak link requires device rounds",
        )))
    }

    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Err(SumcheckError::backend(prepare_error(
            "resident Keccak link requires device completion",
        )))
    }
}

impl HostedProver for ResidentLink {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(prepare_error(
            "resident Keccak link requires device outputs",
        )))
    }
}
