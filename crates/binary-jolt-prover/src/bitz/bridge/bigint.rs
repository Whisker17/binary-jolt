//! Bigint bridge gathers and the call-cycle pointer reduction.

use super::bigint_record::{self, PointerRows};
use super::cycles::{CycleRegistration, NativeCycles};
use super::error;
use super::members::BridgeMember;
use super::sources::{
    gather_tables, prefix_weights, record_weights, ColumnValues, NativeKind, Pointers, PushedRead,
    ReadColumn, ReadColumns, SourceColumn,
};
use crate::error::BinaryJoltProverError;
use crate::family::BigintRecords;
use crate::optimized::routers::attached::{CycleCompletion, RegisterCycleTerms};
use crate::plane::{BinaryJoltPlane, BinaryJoltWitness, DigitWord};
use crate::prover::bigint::ResidentBigintFinished;
use crate::stages::hosted::{HostedOutcome, HostedProver};
use crate::state::{BinaryProofState, HostMembers, MemberGroup, TakeHostedOutcomes};
use binary_jolt_kernels::router::cycle::SparseCycleColumn;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::bigint::BigintPlacement;
use binary_jolt_verifier::bitz::bridge::bigint::{
    increment_claim, owns_tag, BigintBridgeProof, BigintCycleValues, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::claims::{PendingCycleClaim, SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::ports::prefix::{ExitShape, PortExit};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::bridge::ports::{PortPrefix, PortView, PortWeights};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::bitz::front::FrontError;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::stages::reduce::cycles::{
    bits_reduction::BitsColumnClaim, family::TensorClaim,
};
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::transcript::PreparedTranscript;
#[cfg(not(target_os = "zkvm"))]
use jolt_field::Zero;
use jolt_field::{One, F128};
use jolt_kernels::KernelContext;
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use jolt_transcript::FieldTranscript;
use std::sync::Arc;
#[cfg(not(target_os = "zkvm"))]
use {super::sources::Fetched, crate::public_tables::fetched_advice_imm};

#[cfg(all(test, feature = "test-utils", not(target_os = "zkvm")))]
pub(crate) mod coverage_tests;
#[cfg(not(target_os = "zkvm"))]
pub(super) mod prefix;
#[cfg(not(target_os = "zkvm"))]
pub use prefix::{memory_words, PortedProvider};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub use prefix::{observe_prefix_memory, port_prefix_exit_fields};

pub(crate) struct Finished {
    pub proof: BigintBridgeProof,
    pub claims: Vec<TensorClaim>,
    pub columns: Option<BitsColumnClaim<F128>>,
    reductions: Vec<Arc<BigintRecordReduction>>,
    resident_members: Option<Vec<Box<dyn HostedProver>>>,
    #[cfg(not(target_os = "zkvm"))]
    port_prefix: Option<(RegisteredBigint, PendingCycleClaim)>,
}

impl Finished {
    pub(crate) fn from_resident(
        finished: ResidentBigintFinished,
    ) -> Result<Self, BinaryJoltProverError> {
        if finished.record_members.len() != finished.reductions.len() {
            return Err(shape());
        }
        Ok(Self {
            proof: finished.proof,
            claims: finished.claims,
            columns: finished.columns,
            reductions: finished.reductions,
            resident_members: Some(finished.record_members),
            #[cfg(not(target_os = "zkvm"))]
            port_prefix: finished.port_prefix,
        })
    }

    pub(crate) fn queue_records<B: ?Sized, D: DigitWord>(
        &mut self,
        rows: PointerRows<'_>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        let members = if let Some(members) = self.resident_members.take() {
            members
        } else {
            let PointerRows::Host(rows) = rows else {
                return Err(shape());
            };
            self.reductions
                .iter()
                .map(|reduction| bigint_record::member(Arc::clone(reduction), rows).map_err(error))
                .collect::<Result<Vec<_>, _>>()?
        };
        if !members.is_empty() {
            kernels.apply_state(HostMembers {
                group: MemberGroup::Xbigint,
                members,
            });
        }
        Ok(())
    }

    pub(crate) fn finish_records<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        let count = self.reductions.len();
        if count != 0 {
            let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Xbigint));
            if outcomes.len() != count {
                return Err(shape());
            }
            for (index, outcome) in outcomes.into_iter().enumerate() {
                self.finish_record(index, outcome)?;
            }
            #[cfg(feature = "test-utils")]
            crate::prover::wire_log::finish_bigint(&mut self.reductions);
        }
        Ok(())
    }

    fn finish_record(
        &mut self,
        index: usize,
        outcome: HostedOutcome,
    ) -> Result<(), BinaryJoltProverError> {
        let reduction = self.reductions.get(index).ok_or_else(shape)?;
        let terminal = self.proof.indicators.get_mut(index).ok_or_else(shape)?;
        self.claims.extend(
            reduction
                .claims(&outcome.point, &outcome.output_claims)
                .map_err(error)?,
        );
        *terminal = outcome.output_claims;
        Ok(())
    }
}

#[cfg(not(target_os = "zkvm"))]
impl Finished {
    pub(crate) fn port_prefix(
        &self,
        placement: &BigintPlacement,
    ) -> Result<Option<PortPrefix<'_>>, BinaryJoltProverError> {
        let deltas = self
            .proof
            .port_exit
            .deltas
            .get(..placement.ported().count())
            .ok_or_else(shape)?;
        self.port_prefix
            .as_ref()
            .map(|(registered, pending)| {
                registered
                    .port_prefix(placement, pending, deltas)
                    .map_err(BinaryJoltVerifierError::from)
            })
            .transpose()
            .map(Option::flatten)
            .map_err(Into::into)
    }
}

#[cfg(not(target_os = "zkvm"))]
pub(crate) fn port_weight_tables(
    weights: &PortWeights<'_>,
    view: PortView,
) -> Result<Vec<Vec<F128>>, BinaryJoltProverError> {
    let (ports, log_lanes, log_records) = weights.geometry();
    let extent = |bits| {
        u32::try_from(bits)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
    };
    let lanes = extent(log_lanes).ok_or_else(shape)?;
    let records = extent(log_records).ok_or_else(shape)?;
    let rows = lanes.checked_mul(records).ok_or_else(shape)?;
    let allocation = |source| BinaryJoltProverError::RamViewAllocation {
        words: rows,
        cycles: ports,
        source,
    };
    let mut tables = Vec::new();
    tables.try_reserve_exact(ports).map_err(allocation)?;
    for port in 0..ports {
        if !weights
            .lanes
            .iter()
            .any(|term| term.port == port && view.includes(term.source))
        {
            tables.push(Vec::new());
            continue;
        }
        let mut table = Vec::new();
        table.try_reserve_exact(rows).map_err(allocation)?;
        table.resize(rows, F128::zero());
        tables.push(table);
    }
    for term in weights
        .lanes
        .iter()
        .filter(|term| view.includes(term.source))
    {
        let table = tables.get_mut(term.port).ok_or_else(shape)?;
        let lane = table
            .get_mut(term.lane..)
            .filter(|_| term.lane < lanes)
            .ok_or_else(shape)?;
        let weights = record_weights(term.omega, log_records, weights.r_bit).map_err(error)?;
        for (cell, value) in lane.iter_mut().step_by(lanes).zip(weights) {
            *cell += term.coefficient * value;
        }
    }
    Ok(tables)
}

pub(crate) struct Run {
    registered: RegisteredBigint,
    source: RunSource,
    classes: Vec<ClassBases>,
    class_indices: [Option<usize>; BIGINT_CLASSES],
    host: Option<HostColumns>,
    log_t: usize,
    pending: Option<(PendingCycleClaim, F128)>,
    /// `[c_mem, c_{Δ,c}…]`, sent after `c_native` in port mode.
    #[cfg(not(target_os = "zkvm"))]
    exit_fields: Vec<F128>,
}

enum RunSource {
    Host(Arc<BinaryJoltWitness>),
}

struct ClassBases {
    ordinal: usize,
    log_records: usize,
    bases: Pointers,
    #[cfg(not(target_os = "zkvm"))]
    words: usize,
}

struct HostColumns {
    sources: Vec<SourceColumn>,
    /// The Advice and Imm values at the membership pointers, which the slot
    /// gathers read in place of the lazy columns the cycle lift reads.
    #[cfg(not(target_os = "zkvm"))]
    fetched: Vec<SourceColumn>,
}

impl Run {
    fn pointers(
        &self,
        ordinal: usize,
        offset: usize,
    ) -> Result<(usize, &Pointers), BinaryJoltProverError> {
        if offset != 0 {
            return Err(shape());
        }
        let index = self
            .class_indices
            .get(ordinal)
            .copied()
            .flatten()
            .ok_or_else(shape)?;
        let class = self.classes.get(index).ok_or_else(shape)?;
        Ok((class.log_records, &class.bases))
    }

    pub fn register<T: FieldTranscript<F128>>(
        families: &FamilyDescriptor,
        records: &BigintRecords,
        leaves: &NormalizedLeaves,
        transcript: (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Self, BinaryJoltProverError> {
        Self::register_classes(
            families,
            RunSource::Host(Arc::clone(&records.witness)),
            |ordinal| records.pointers.get(ordinal).cloned(),
            leaves,
            transcript,
        )
    }

    fn register_classes<T: FieldTranscript<F128>>(
        families: &FamilyDescriptor,
        source: RunSource,
        mut class_pointers: impl FnMut(usize) -> Option<Vec<usize>>,
        leaves: &NormalizedLeaves,
        transcript: (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Self, BinaryJoltProverError> {
        let placement = families.bigint_placement().ok_or_else(shape)?;
        let log_t = families.log_T();
        let cycles = 1_usize << log_t;
        let classes = placement
            .classes()
            .iter()
            .map(|class| {
                let ordinal = class.ordinal();
                let ports = class.ports().ok_or_else(shape)?;
                let bases = class_pointers(ordinal).ok_or_else(shape)?;
                if bases.len() as u64 != class.live() {
                    return Err(shape());
                }
                Ok(ClassBases {
                    ordinal,
                    log_records: ports.capacity_log() as usize,
                    bases: Pointers::sparse(bases, cycles).map_err(error)?,
                    #[cfg(not(target_os = "zkvm"))]
                    words: ports.words(),
                })
            })
            .collect::<Result<Vec<_>, BinaryJoltProverError>>()?;
        let mut class_indices = [None; BIGINT_CLASSES];
        for (index, class) in classes.iter().enumerate() {
            let slot = class_indices.get_mut(class.ordinal).ok_or_else(shape)?;
            if slot.replace(index).is_some() {
                return Err(shape());
            }
        }
        let registered = RegisteredBigint::register(placement, &leaves.bigint_native, transcript)?;
        Ok(Self {
            registered,
            source,
            classes,
            class_indices,
            host: None,
            log_t,
            pending: None,
            #[cfg(not(target_os = "zkvm"))]
            exit_fields: Vec::new(),
        })
    }

    fn host_witness(&self) -> Result<&Arc<BinaryJoltWitness>, BinaryJoltProverError> {
        match &self.source {
            RunSource::Host(witness) => Ok(witness),
        }
    }

    fn prepare_host(&mut self) -> Result<(), BinaryJoltProverError> {
        if self.host.is_some() {
            return Ok(());
        }
        let cycles = 1 << self.log_t;
        let witness = self.host_witness()?;
        let positions = witness.view().precompile_cycles().ok_or_else(shape)?;
        // Advice and Imm read one fetched row at each membership pointer, so
        // one checked fetch there gives both. The witness replay checked every
        // other cycle's fetch, which the cycle lift reads lazily.
        #[cfg(not(target_os = "zkvm"))]
        let fetched = {
            let mut entries = [Vec::new(), Vec::new()];
            let mut membership: Vec<_> = (self.registered.gathers().iter())
                .filter(|gather| matches!(gather.source, SourceId::Advice | SourceId::Imm))
                .flat_map(|gather| gather.weights.iter())
                .map(|weight| {
                    if weight.offset != 0 {
                        return Err(shape());
                    }
                    weight.provider.bigint_ordinal().ok_or_else(shape)
                })
                .collect::<Result<_, BinaryJoltProverError>>()?;
            membership.sort_unstable();
            membership.dedup();
            for ordinal in membership {
                let (_, pointers) = self.pointers(ordinal, 0)?;
                for &cycle in pointers.cycle_indices() {
                    let row = fetched_advice_imm(witness.view(), cycle)?;
                    for (entries, value) in entries.iter_mut().zip(row) {
                        entries.push((cycle, value));
                    }
                }
            }
            let sources = [SourceId::Advice, SourceId::Imm];
            (sources.into_iter().zip(entries))
                .map(|(source, entries)| SourceColumn {
                    source,
                    values: ColumnValues::sparse(cycles, entries),
                })
                .collect()
        };
        let column = |source| {
            Ok(match source {
                SourceId::RamPre => ColumnValues::native(
                    witness,
                    cycles,
                    NativeKind::Word(NativeKind::source_word(source).ok_or_else(shape)?),
                ),
                SourceId::RamPost => ColumnValues::native(
                    witness,
                    cycles,
                    NativeKind::affine(source).ok_or_else(shape)?,
                ),
                SourceId::GlobalTag => ColumnValues::sparse(
                    cycles,
                    positions
                        .tagged_lanes()
                        .map(|(_, cycle, tag)| (cycle, u64::from(tag)))
                        .collect(),
                ),
                SourceId::BigintLane => ColumnValues::sparse(
                    cycles,
                    positions
                        .bigint_lanes()
                        .iter()
                        .map(|&(cycle, _)| (cycle, 1))
                        .collect(),
                ),
                #[cfg(not(target_os = "zkvm"))]
                SourceId::Advice | SourceId::Imm => {
                    let field = if source == SourceId::Advice {
                        Fetched::Advice
                    } else {
                        Fetched::Imm
                    };
                    ColumnValues::native(witness, cycles, NativeKind::Fetched(field))
                }
                _ => return Err(shape()),
            })
        };
        // The cycle join reads the gathers' columns in gather order, then the
        // lane indicator.
        let sources = (self.registered.gathers().iter())
            .map(|gather| gather.source)
            .chain([SourceId::BigintLane])
            .map(|source| {
                Ok(SourceColumn {
                    source,
                    values: column(source)?,
                })
            })
            .collect::<Result<_, BinaryJoltProverError>>()?;
        self.host = Some(HostColumns {
            sources,
            #[cfg(not(target_os = "zkvm"))]
            fetched,
        });
        Ok(())
    }

    pub fn queue_prefix<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        self.prepare_host()?;
        let members = self.prefix_members()?;
        kernels.apply_state(HostMembers {
            group: MemberGroup::BigintPrefix,
            members,
        });
        Ok(())
    }

    fn prefix_members(&self) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        let mut members = Vec::new();
        let host = self.host.as_ref().ok_or_else(shape)?;
        for (gather, source) in self.registered.gathers().iter().zip(&host.sources) {
            #[cfg(not(target_os = "zkvm"))]
            let source = (host.fetched.iter())
                .find(|column| column.source == source.source)
                .unwrap_or(source);
            let mut tables = Vec::new();
            if source.source == SourceId::GlobalTag {
                let mut inner = F128::default();
                for weight in &gather.weights {
                    let (log_records, pointers) = self.pointers(
                        weight.provider.bigint_ordinal().ok_or_else(shape)?,
                        weight.offset,
                    )?;
                    let weights = prefix_weights(
                        &weight.omega,
                        log_records,
                        &[F128::default(); 6],
                        pointers.live(),
                    )
                    .map_err(error)?;
                    inner += weights
                        .into_iter()
                        .enumerate()
                        .map(|(record, weight)| {
                            weight
                                * source
                                    .source
                                    .embed_scalar(source.values.word(pointers.cycle(record)))
                        })
                        .sum::<F128>();
                }
                tables.push(Self::tag_factor(inner));
            } else {
                for weight in &gather.weights {
                    let (_, pointers) = self.pointers(
                        weight.provider.bigint_ordinal().ok_or_else(shape)?,
                        weight.offset,
                    )?;
                    let source_gather = SourceGather {
                        source: gather.source,
                        omega: weight.omega.clone(),
                        value: F128::default(),
                    };
                    tables.extend(gather_tables(&source_gather, source, pointers).map_err(error)?);
                }
            }
            #[cfg(not(target_os = "zkvm"))]
            let shares = self.port_tables(gather, &mut tables)?;
            let member = BridgeMember::gather(tables, gather.value).map_err(error)?;
            #[cfg(not(target_os = "zkvm"))]
            let member = member.with_shares(shares);
            members.push(Box::new(member) as Box<dyn HostedProver>);
        }
        Ok(members)
    }

    fn tag_factor(inner: F128) -> [Vec<F128>; 2] {
        let mut bit_zero = vec![F128::default(); 64];
        bit_zero[0] = F128::one();
        [bit_zero, vec![inner; 64]]
    }

    /// Takes the slot gathers' outcomes at `r_bit` and records the pending cycle claim.
    pub fn finish_prefix<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        r_bit: &[F128],
        hash_residual: F128,
    ) -> Result<(), BinaryJoltProverError> {
        let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::BigintPrefix));
        let (pending, exit, exit_fields) = collect_prefix_outcomes(
            &outcomes,
            self.registered.gathers().len(),
            r_bit,
            hash_residual,
        )?;
        #[cfg(not(target_os = "zkvm"))]
        {
            self.exit_fields = exit_fields;
        }
        #[cfg(target_os = "zkvm")]
        let _ = exit_fields;
        self.pending = Some((pending, exit));
        Ok(())
    }

    /// Visits each gather weight's coefficient, pointers and record weights at `r_bit`.
    fn gather_weights(
        &self,
        mut visit: impl FnMut(usize, F128, &Pointers, Vec<F128>) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        let (pending, _) = self.pending.as_ref().ok_or_else(shape)?;
        for (source, (gather, &alpha)) in self
            .registered
            .gathers()
            .iter()
            .zip(&pending.alphas)
            .enumerate()
        {
            for weight in &gather.weights {
                let (log_records, pointers) = self.pointers(
                    weight.provider.bigint_ordinal().ok_or_else(shape)?,
                    weight.offset,
                )?;
                let weights =
                    prefix_weights(&weight.omega, log_records, &pending.r_bit, pointers.live())
                        .map_err(error)?;
                visit(source, alpha, pointers, weights)?;
            }
        }
        Ok(())
    }

    /// The scalar outputs: the lane indicator after the gathers' columns, then
    /// the owned tag.
    fn scalars(&self, families: &FamilyDescriptor) -> Vec<usize> {
        if !BigintCycleValues::sends_scalar_cells(families) {
            return Vec::new();
        }
        let mut scalars = vec![self.registered.gathers().len()];
        if owns_tag(families) {
            scalars.push(2);
        }
        scalars
    }

    fn coverage(&self) -> Result<Vec<PushedRead>, BinaryJoltProverError> {
        self.classes
            .iter()
            .map(|class| {
                class
                    .bases
                    .read(vec![F128::one(); class.bases.live()])
                    .map_err(error)
            })
            .collect()
    }

    pub fn cycle_registration(
        &mut self,
        families: &FamilyDescriptor,
    ) -> Result<CycleRegistration, BinaryJoltProverError> {
        self.prepare_host()?;
        let mut pushed = Vec::new();
        let mut entries = vec![Vec::new(); self.registered.gathers().len()];
        self.gather_weights(|source, alpha, pointers, weights| {
            entries
                .get_mut(source)
                .ok_or_else(shape)?
                .extend(pointers.contributions(&weights, alpha).map_err(error)?);
            pushed.push(pointers.read(weights).map_err(error)?);
            Ok(())
        })?;
        let (pending, _) = self.pending.as_ref().ok_or_else(shape)?;
        let cycle_weights = entries
            .into_iter()
            .chain([Vec::new()])
            .map(|entries| {
                SparseCycleColumn::new(self.log_t, entries)
                    .map_err(SumcheckError::backend)
                    .map_err(ProverError::from)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let trace = 1 << self.log_t;
        let coverage = self.coverage()?;
        let reads = ReadColumns {
            columns: vec![ReadColumn {
                read: Read::Inc,
                values: ColumnValues::native(
                    self.host_witness()?,
                    trace,
                    NativeKind::read(Read::Inc),
                ),
            }],
            order: vec![0],
        };
        let completion = Arc::new(CycleCompletion::default());
        let terms = RegisterCycleTerms {
            columns: self.host.take().ok_or_else(shape)?.sources,
            weights: cycle_weights,
            reads,
            completion: Arc::clone(&completion),
            r_bit: pending.r_bit.clone(),
            extra_weights: None,
            projection: None,
        };
        let member = NativeCycles::new(
            completion,
            self.log_t,
            pending.residual,
            pushed,
            None,
            self.scalars(families),
        )
        .with_coverage(coverage);
        Ok(CycleRegistration::new(terms, member))
    }

    pub fn cycle_values<B: ?Sized, D: DigitWord>(
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        r_3: &[F128],
    ) -> Result<HostedOutcome, BinaryJoltProverError> {
        let mut outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Gather));
        if outcomes.len() != 1 {
            return Err(shape());
        }
        let outcome = outcomes.pop().ok_or_else(shape)?;
        if outcome.point != r_3 {
            return Err(shape());
        }
        Ok(outcome)
    }

    pub(crate) fn prepare_records<T: PreparedTranscript>(
        self,
        families: &FamilyDescriptor,
        cycle: BigintCycleValues,
        r_3: &[F128],
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Finished, BinaryJoltProverError> {
        let (pending, exit) = self.pending.ok_or_else(shape)?;
        let placement = families.bigint_placement().ok_or_else(shape)?;
        let reductions = self.registered.prepare(
            placement,
            &cycle,
            &pending.r_bit,
            r_3,
            (transcript, vectors),
        )?;
        let columns =
            increment_claim(cycle.inc, families, &pending.r_bit, transcript).map_err(error)?;
        let indicators = vec![Vec::new(); reductions.len()];
        let proof = BigintBridgeProof {
            exit,
            #[cfg(not(target_os = "zkvm"))]
            port_exit: PortExit::from_fields(
                {
                    let increments = placement.ported().count() + families.keccak_ports().len();
                    ExitShape {
                        memory: increments > 0
                            || families.straddle_records().iter().any(Option::is_some),
                        increments,
                    }
                },
                self.exit_fields,
            )
            .map_err(BinaryJoltVerifierError::from)?,
            #[cfg(target_os = "zkvm")]
            port_exit: PortExit::default(),
            cycle,
            indicators,
        };
        Ok(Finished {
            #[cfg(not(target_os = "zkvm"))]
            port_prefix: (!proof.port_exit.deltas.is_empty()).then_some((self.registered, pending)),
            proof,
            claims: Vec::new(),
            columns,
            reductions: reductions.into_iter().map(Arc::new).collect(),
            resident_members: None,
        })
    }
}

pub(crate) fn collect_prefix_outcomes(
    outcomes: &[HostedOutcome],
    expected: usize,
    r_bit: &[F128],
    hash_residual: F128,
) -> Result<(PendingCycleClaim, F128, Vec<F128>), BinaryJoltProverError> {
    if outcomes.len() != expected {
        return Err(shape());
    }
    let exit = outcomes
        .first()
        .and_then(|outcome| outcome.exit_claim)
        .ok_or_else(shape)?;
    if outcomes.iter().any(|outcome| outcome.point != r_bit) {
        return Err(shape());
    }
    let residual = hash_residual + outcomes.iter().map(HostedOutcome::residual).sum::<F128>();
    // `c_trace = c_gather + c_mem + Σ_c c_{Δ,c}`: the sent fields carry the
    // port words out of the cycle join's input.
    #[cfg(not(target_os = "zkvm"))]
    let (residual, exit_fields) = {
        let fields = (outcomes.first())
            .map(|outcome| outcome.exit_fields.clone())
            .unwrap_or_default();
        let residual = fields.iter().fold(residual, |trace, &part| trace + part);
        (residual, fields)
    };
    #[cfg(target_os = "zkvm")]
    let exit_fields = Vec::new();
    let pending = PendingCycleClaim {
        r_bit: r_bit.to_vec(),
        alphas: outcomes.iter().map(|outcome| outcome.coefficient).collect(),
        residual,
    };
    Ok((pending, exit, exit_fields))
}

fn shape() -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(FrontError::Shape).into()
}
