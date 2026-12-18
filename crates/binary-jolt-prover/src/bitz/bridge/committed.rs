//! The committed P7 coverage session between the existing native batches.

use super::cycles::{CycleRegistration, NativeCycles};
use super::members::{BridgeMember, RecordCheck};
use super::native::NativeColumns;
use super::sources::projection::cycle::{
    CycleScale, EndpointBatch, EndpointPlan, SharedPoints, Weights,
};
use super::sources::{GatherBatch, GatherTables, Pointers, ReadColumns, SourceColumn};
use super::{error, failure};
use crate::bitz::front::IntegerSlot;
use crate::error::BinaryJoltProverError;
use crate::integer::IntegerRecords;
use crate::optimized::routers::attached::{
    CycleCompletion, CycleProjectionData, RegisterCycleTerms,
};
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::stages::hosted::{HostedOutcome, HostedProver};
use crate::state::{BinaryProofState, HostMembers, MemberGroup, TakeHostedOutcomes};
use binary_jolt_arith::family::dyadic_tiles::DyadicTile;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{BitsRow, FamilyKind};
use binary_jolt_kernels::router::cycle::SparseCycleColumn;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::bridge::claims::{PendingCycleClaim, SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::coverage::{
    RecordReduction, RegisteredCoverage, RegisteredProduct,
};
use binary_jolt_verifier::bitz::bridge::gather::SourceIndex;
use binary_jolt_verifier::bitz::bridge::reads::ReadPlan;
use binary_jolt_verifier::bitz::leaves::PrimitiveEndpoint;
use binary_jolt_verifier::grinding::{VectorChallenges, VectorProver};
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::router::cycles::ports::PortClasses;
use jolt_field::F128;
use jolt_kernels::KernelContext;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::VerifierError;
use std::sync::Arc;

/// Retained producer records and the completed coverage proof for one execution.
pub(crate) struct CoverageSlot {
    pub records: Option<Arc<IntegerRecords>>,
    pub integer: Option<IntegerSlot>,
}

pub(crate) struct ArithmeticSources<'a> {
    pub endpoints: &'a [PrimitiveEndpoint],
    pub reads: ReadColumns,
    pub read_plan: &'a ReadPlan,
}

pub(crate) struct CoverageOutput {
    pub claims: Vec<TensorClaim>,
    pub columns: Option<BitsColumnClaim<F128>>,
}

struct Records {
    reductions: Vec<RecordReduction>,
    rows: Option<RecordRows>,
}

enum RecordRows {
    Host(Arc<[BitsRow]>),
    Resident,
}

impl RecordRows {
    fn members(
        self,
        reductions: &[RecordReduction],
    ) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        match self {
            Self::Host(rows) => Ok(reductions
                .iter()
                .map(|reduction| {
                    Box::new(RecordCheck::new(reduction, &rows)) as Box<dyn HostedProver>
                })
                .collect()),
            Self::Resident => Err(error(failure(
                "resident record rows cannot construct host RecordCheck members",
            ))),
        }
    }
}

pub(crate) enum CommittedRecordRows<'a> {
    Host(&'a Arc<[BitsRow]>),
    Resident,
}

struct HostSources {
    slots: SourceIndex,
    wire: SourceIndex,
    remap: Vec<usize>,
    pointers: Option<Pointers>,
    columns: Vec<SourceColumn>,
    reads: ReadColumns,
}

/// The record spaces share a slot exit and a single native cycle attachment.
pub(crate) struct G2Run {
    integer: Option<IntegerCoverage>,
    products: Vec<ProductRun>,
}

pub(crate) struct ProductRun {
    pub registered: RegisteredProduct,
    pub read_plan: ReadPlan,
    pub reads: Vec<F128>,
    pub weights: Vec<F128>,
    pub coverage: F128,
    pub high: Option<[F128; 3]>,
    pub r_bit: Vec<F128>,
    host: HostSources,
    log_records: usize,
    pending: Option<PendingCycleClaim>,
    cycle_endpoints: Option<Arc<EndpointBatch>>,
}

impl ProductRun {
    pub fn new(
        registered: RegisteredProduct,
        (columns, read_plan): (NativeColumns, ReadPlan),
        log_t: usize,
    ) -> Result<Self, BinaryJoltProverError> {
        let cycles = columns.record_cycles;
        if cycles.len() != registered.live() {
            return Err(error(failure(
                "binary product and gather live counts differ",
            )));
        }
        let log_records = registered.rounds();
        let host = HostSources::new(
            registered.gathers(),
            Some(Pointers::sparse(cycles, 1 << log_t).map_err(error)?),
            columns.sources,
            columns.reads,
        )
        .map_err(error)?;
        Ok(Self {
            registered,
            read_plan,
            reads: Vec::new(),
            weights: Vec::new(),
            coverage: F128::default(),
            high: None,
            r_bit: Vec::new(),
            host,
            log_records,
            pending: None,
            cycle_endpoints: None,
        })
    }

    fn reflected(&self) -> bool {
        self.registered.family() == FamilyKind::GfMultiply
    }

    fn outputs(&self) -> usize {
        self.registered.gathers().len()
            + self.read_plan.len()
            + if self.reflected() { 3 } else { 0 }
    }
}

struct IntegerCoverage {
    placement: RecordPlacement,
    registered: RegisteredCoverage,
    host: HostSources,
    read_plan: Option<ReadPlan>,
    reads: Vec<F128>,
    column_claim: Option<BitsColumnClaim<F128>>,
    pending: Option<PendingCycleClaim>,
    weights: Vec<F128>,
    coverage: Vec<F128>,
    records: Option<Records>,
    cycle_endpoints: Option<Arc<EndpointBatch>>,
}

impl G2Run {
    #[tracing::instrument(skip_all, name = "bitz.bridge.register")]
    pub fn register<T: FieldTranscript<F128>>(
        records: &IntegerRecords,
        placement: &RecordPlacement,
        columns: Vec<SourceColumn>,
        arithmetic: Option<ArithmeticSources<'_>>,
        transcript: (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Self, BinaryJoltProverError> {
        if records.counts().map(|count| count as u64) != *placement.counts() {
            return Err(error(failure(
                "integer producer counts disagree with P7 placement",
            )));
        }
        let pointers = unified_pointers(records, placement).map_err(error)?;
        let (endpoints, reads) = match arithmetic {
            Some(sources) => (Some((sources.endpoints, sources.read_plan)), sources.reads),
            None => (None, ReadColumns::default()),
        };
        let registered = RegisteredCoverage::register(
            placement,
            endpoints.map_or(&[][..], |(values, _)| values),
            transcript,
        )?;
        let host =
            HostSources::new(registered.gathers(), pointers, columns, reads).map_err(error)?;
        Ok(Self {
            integer: Some(IntegerCoverage {
                placement: placement.clone(),
                registered,
                host,
                read_plan: endpoints.map(|(_, plan)| plan.clone()),
                reads: Vec::new(),
                column_claim: None,
                pending: None,
                weights: Vec::new(),
                coverage: Vec::new(),
                records: None,
                cycle_endpoints: None,
            }),
            products: Vec::new(),
        })
    }

    pub fn add_product(run: &mut Option<Self>, product: ProductRun) {
        run.get_or_insert_with(|| Self {
            integer: None,
            products: Vec::new(),
        })
        .products
        .push(product);
    }

    pub fn has_integer(&self) -> bool {
        self.integer.is_some()
    }

    pub fn products(&self) -> &[ProductRun] {
        &self.products
    }

    fn m_gathers(&self) -> usize {
        self.integer
            .as_ref()
            .map_or(0, |m| m.registered.gathers().len())
    }

    pub fn has_gathers(&self) -> bool {
        self.m_gathers() != 0 || !self.products.is_empty()
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge.queue_prefix")]
    pub fn queue_prefix<B: ?Sized, D: DigitWord>(
        &self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        if !self.has_gathers() {
            return Ok(());
        }
        kernels.apply_state(HostMembers {
            group: MemberGroup::IntegerPrefix,
            members: self.prefix_members()?,
        });
        Ok(())
    }

    fn prefix_members(&self) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        let mut members = Vec::new();
        if let Some(m) = &self.integer {
            members.extend(Self::gather_members(&m.host, m.registered.gathers())?);
        }
        for product in &self.products {
            members.extend(Self::gather_members(
                &product.host,
                product.registered.gathers(),
            )?);
        }
        Ok(members)
    }

    fn gather_members(
        host: &HostSources,
        gathers: &[SourceGather],
    ) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        let mut members: Vec<Box<dyn HostedProver>> = Vec::with_capacity(gathers.len());
        if !gathers.is_empty() {
            let pointers = host
                .pointers
                .as_ref()
                .ok_or_else(|| error(failure("live M pointer rows missing")))?;
            let _prepare = tracing::info_span!("bitz.bridge.prefix_tables").entered();
            let tables = GatherBatch::checked(gathers, &host.columns, &host.remap, pointers)
                .and_then(|batch| batch.tables())
                .map_err(error)?;
            Self::append_prefix(&mut members, gathers, tables)?;
        }
        Ok(members)
    }

    fn append_prefix(
        members: &mut Vec<Box<dyn HostedProver>>,
        gathers: &[SourceGather],
        tables: Vec<GatherTables>,
    ) -> Result<(), BinaryJoltProverError> {
        if gathers.len() != tables.len() {
            return Err(error(failure("integer prefix gather table count")));
        }
        for (gather, tables) in gathers.iter().zip(tables) {
            members.push(Box::new(
                BridgeMember::gather(tables, gather.value).map_err(error)?,
            ));
        }
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge.finish_prefix")]
    pub fn finish_prefix<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        r_bit: &[F128],
    ) -> Result<(), BinaryJoltProverError> {
        if !self.has_gathers() {
            return Ok(());
        }
        let m_count = self.m_gathers();
        let product_count: usize = self
            .products
            .iter()
            .map(|p| p.registered.gathers().len())
            .sum();
        let outcomes = Self::take(kernels, MemberGroup::IntegerPrefix, m_count + product_count)?;
        if outcomes
            .iter()
            .any(|outcome| outcome.point != r_bit || outcome.exit_claim.is_none())
        {
            return Err(error(failure(
                "slot gather exit differs from the native bit point",
            )));
        }
        let pending = |outcomes: &[HostedOutcome]| PendingCycleClaim {
            r_bit: r_bit.to_vec(),
            alphas: outcomes.iter().map(|outcome| outcome.coefficient).collect(),
            residual: outcomes.iter().map(HostedOutcome::residual).sum(),
        };
        let (m_part, mut product_part) = outcomes.split_at(m_count);
        if let Some(m) = &mut self.integer {
            m.pending = Some(pending(m_part));
        }
        for product in &mut self.products {
            product.r_bit = r_bit.to_vec();
            product.pending = Some(pending(
                product_part
                    .split_off(..product.registered.gathers().len())
                    .ok_or_else(|| error(failure("missing product prefix")))?,
            ));
        }
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge.queue_cycles")]
    pub fn queue_cycles<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        if let Some(registration) = self.host_cycle_registration()? {
            registration.queue(kernels)?;
        }
        Ok(())
    }

    pub(crate) fn host_cycle_registration(
        &mut self,
    ) -> Result<Option<CycleRegistration>, BinaryJoltProverError> {
        let integer = if let Some(m) = self
            .integer
            .as_mut()
            .filter(|m| !m.registered.gathers().is_empty())
        {
            let log_records = m
                .placement
                .log_records()
                .ok_or_else(|| error(failure("missing M record shape")))?;
            let (registration, endpoints) = Self::cycle_registration(
                &mut m.host,
                m.pending.as_ref(),
                m.registered.gathers(),
                log_records as usize,
                Some(m.placement.tiles()),
                &[],
            )?;
            m.cycle_endpoints = Some(endpoints);
            Some(registration)
        } else {
            None
        };
        let mut joined = integer;
        for product in &mut self.products {
            let high: &[SourceId] = if product.reflected() {
                &[SourceId::Rs1Hi, SourceId::Rs2Hi, SourceId::RdPreHi]
            } else {
                &[]
            };
            let (registration, endpoints) = Self::cycle_registration(
                &mut product.host,
                product.pending.as_ref(),
                product.registered.gathers(),
                product.log_records,
                None,
                high,
            )?;
            product.cycle_endpoints = Some(endpoints);
            joined = Some(match joined {
                Some(previous) => previous.join(registration)?,
                None => registration,
            });
        }
        Ok(joined)
    }

    fn cycle_registration(
        host: &mut HostSources,
        pending: Option<&PendingCycleClaim>,
        gathers: &[SourceGather],
        log_records: usize,
        integer_tiles: Option<&[DyadicTile<MOpcode>]>,
        reflected: &[SourceId],
    ) -> Result<(CycleRegistration, Arc<EndpointBatch>), BinaryJoltProverError> {
        let pending =
            pending.ok_or_else(|| error(failure("cycle gather precedes the slot prefix")))?;
        let pointers = host
            .pointers
            .as_ref()
            .ok_or_else(|| error(failure("live pointer rows missing")))?;
        let log_T = pointers.log_trace();
        let scalars = reflected
            .iter()
            .map(|&source| host.slots.slot(source).map_err(error))
            .collect::<Result<Vec<_>, _>>()?;
        if pending.alphas.len() != gathers.len() || host.remap.len() != gathers.len() {
            return Err(error(failure("cycle gather coefficient count")));
        }
        let scales = host
            .remap
            .iter()
            .zip(&pending.alphas)
            .map(|(&source, &alpha)| {
                let empty = host.columns[source]
                    .values
                    .sparse_entries()
                    .is_some_and(<[_]>::is_empty);
                (!empty).then_some(CycleScale { source, alpha })
            })
            .collect::<Vec<_>>();
        // M can gather the same sources as Zbc at several different points.
        let shared = if integer_tiles.is_some() {
            SharedPoints::Membership
        } else {
            SharedPoints::MembershipAndProduct
        };
        let plan = Weights::for_gathers(
            shared,
            gathers,
            &host.wire,
            pointers.live(),
            log_records,
            &pending.r_bit,
        )
        .map_err(error)?;
        let (pushed, supports) = plan
            .push(
                pointers,
                integer_tiles.unwrap_or_default(),
                &scales,
                host.columns.len(),
            )
            .map_err(error)?;
        let weights = supports
            .into_iter()
            .map(|support| SparseCycleColumn::from_support(log_T, support))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|source| error(failure(source.to_string())))?;
        let completion = Arc::new(CycleCompletion::default());
        let endpoints = Arc::new(EndpointBatch::new(EndpointPlan::new(
            pointers,
            gathers.len(),
        )));
        tracing::info!(
            trace_rows = 1usize << log_T,
            weight_bytes = weights
                .iter()
                .map(SparseCycleColumn::retained_bytes)
                .sum::<usize>(),
            pushed_bytes = pushed
                .iter()
                .map(|read| read.retained_bytes())
                .sum::<usize>(),
            pointer_bytes = pointers.retained_bytes(),
            column_bytes = host
                .columns
                .iter()
                .map(|column| column.values.retained_bytes())
                .sum::<usize>(),
            "bridge retained allocation inventory"
        );
        let terms = RegisterCycleTerms {
            columns: std::mem::take(&mut host.columns),
            weights,
            extra_weights: integer_tiles.is_none().then(Vec::new),
            reads: std::mem::take(&mut host.reads),
            completion: Arc::clone(&completion),
            r_bit: pending.r_bit.clone(),
            projection: Some(CycleProjectionData {
                gathers: gathers.to_vec(),
                alphas: pending.alphas.clone(),
                record_cycles: pointers.shared_cycles(),
            }),
        };
        let member = NativeCycles::new(
            completion,
            log_T,
            pending.residual,
            pushed,
            Some(Arc::clone(&endpoints)),
            scalars,
        )
        .with_device_scales(scales);
        Ok((CycleRegistration::new(terms, member), endpoints))
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge.finish_cycles")]
    pub fn finish_cycles<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        r_3: &[F128],
    ) -> Result<(), BinaryJoltProverError> {
        if !self.has_gathers() {
            return Ok(());
        }
        let outcome = Self::take(kernels, MemberGroup::Gather, 1)?
            .pop()
            .ok_or_else(|| error(failure("integer cycle member has no outcome")))?;
        self.finish_cycle_outcome(&outcome.point, outcome.output_claims, r_3)
    }

    pub(crate) fn finish_mixed_cycle_outcome(
        &mut self,
        point: &[F128],
        mut outputs: Vec<F128>,
        r_3: &[F128],
    ) -> Result<Vec<F128>, BinaryJoltProverError> {
        let count = self.cycle_output_count();
        if outputs.len() < count {
            return Err(error(failure("missing integer cycle outputs")));
        }
        let bigint = outputs.split_off(count);
        self.finish_cycle_outcome(point, outputs, r_3)?;
        Ok(bigint)
    }

    fn cycle_output_count(&self) -> usize {
        self.m_gathers()
            + self
                .integer
                .as_ref()
                .and_then(|m| m.read_plan.as_ref())
                .map_or(0, ReadPlan::len)
            + self.products.iter().map(ProductRun::outputs).sum::<usize>()
    }

    fn finish_cycle_outcome(
        &mut self,
        point: &[F128],
        mut outputs: Vec<F128>,
        r_3: &[F128],
    ) -> Result<(), BinaryJoltProverError> {
        if point != r_3 || outputs.len() != self.cycle_output_count() {
            return Err(error(failure("cycle gather output shape mismatch")));
        }
        let count = |endpoints: &Option<Arc<EndpointBatch>>| {
            Ok::<_, BinaryJoltProverError>(
                endpoints
                    .as_ref()
                    .and_then(|batch| batch.completed())
                    .ok_or_else(|| error(failure("native cycle endpoints are missing")))?
                    .map_err(|source| error(failure(source.to_string())))?
                    .coverage,
            )
        };
        for product in self.products.iter_mut().rev() {
            let mut fields = outputs.split_off(outputs.len() - product.outputs());
            let mut reads = fields.split_off(product.registered.gathers().len());
            if product.reflected() {
                product.high = Some(
                    reads
                        .split_off(product.read_plan.len())
                        .try_into()
                        .map_err(|_| error(failure("reflected cycle output count")))?,
                );
            }
            product.reads = reads;
            product.weights = fields;
            product.coverage = count(&product.cycle_endpoints)?;
        }
        if let Some(m) = self
            .integer
            .as_mut()
            .filter(|m| !m.registered.gathers().is_empty())
        {
            m.reads = outputs.split_off(m.registered.gathers().len());
            m.weights = outputs;
            m.coverage = vec![count(&m.cycle_endpoints)?];
            if m.coverage.len() != usize::from(m.placement.pointer().is_some()) {
                return Err(error(failure("integer cycle coverage output count")));
            }
        }
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge.prepare_records")]
    pub fn prepare_records<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        rows: CommittedRecordRows<'_>,
        values: (&RouterCycleValues, PortClasses<'_>),
        r_3: &[F128],
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut Output),
    ) -> Result<(), BinaryJoltProverError> {
        let Some(m) = &mut self.integer else {
            return Ok(());
        };
        let coverage = m
            .registered
            .write_coverage(
                |fields| wire.fields("integer.coverage", fields),
                &m.coverage,
                values,
                transcript,
            )
            .map_err(error)?;
        let r_bit = m
            .pending
            .as_ref()
            .map_or(&[][..], |pending| pending.r_bit.as_slice());
        let reductions = m.registered.prepare(
            &m.weights,
            coverage,
            r_bit,
            r_3,
            (
                transcript,
                &mut vectors
                    .writing(|word| wire.append("integer.pointer", "nonce", &word.to_le_bytes())),
            ),
        )?;
        m.column_claim = m
            .read_plan
            .as_ref()
            .map(|plan| plan.column_claim(&m.reads, r_bit, transcript))
            .transpose()
            .map_err(error)?
            .flatten();
        let rows = match rows {
            CommittedRecordRows::Host(rows) => RecordRows::Host(Arc::clone(rows)),
            CommittedRecordRows::Resident => RecordRows::Resident,
        };
        m.records = Some(Records {
            reductions,
            rows: Some(rows),
        });
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge.queue_records")]
    pub fn queue_records<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        let Some(Records { rows, reductions }) =
            self.integer.as_mut().and_then(|m| m.records.as_mut())
        else {
            return Ok(());
        };
        let rows = rows
            .take()
            .ok_or_else(|| error(failure("integer record members queued twice")))?;
        let members = rows.members(reductions)?;
        if members.is_empty() {
            return Ok(());
        }
        kernels.apply_state(HostMembers {
            group: MemberGroup::M,
            members,
        });
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "bitz.bridge.finish")]
    pub(crate) fn finish<B: ?Sized, D: DigitWord>(
        self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<CoverageOutput, BinaryJoltProverError> {
        let m = self
            .integer
            .ok_or_else(|| error(failure("M coverage missing")))?;
        let reductions = m
            .records
            .ok_or_else(|| error(failure("integer record members were not prepared")))?
            .reductions;
        let outcomes = if reductions.is_empty() {
            Vec::new()
        } else {
            Self::take(kernels, MemberGroup::M, reductions.len())?
        };
        let claims = reductions.iter().zip(&outcomes).try_fold(
            Vec::new(),
            |mut claims, (reduction, outcome)| {
                claims.extend(
                    reduction
                        .claims(&outcome.point, &outcome.output_claims)
                        .map_err(error)?,
                );
                Ok::<_, BinaryJoltProverError>(claims)
            },
        )?;
        Ok(CoverageOutput {
            claims,
            columns: m.column_claim,
        })
    }

    fn take<B: ?Sized, D: DigitWord>(
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        group: MemberGroup,
        count: usize,
    ) -> Result<Vec<HostedOutcome>, BinaryJoltProverError> {
        let outcomes = kernels.apply_state(TakeHostedOutcomes(group));
        (outcomes.len() == count)
            .then_some(outcomes)
            .ok_or_else(|| error(failure("integer hosted outcomes are missing")))
    }
}

impl HostSources {
    fn new(
        gathers: &[SourceGather],
        pointers: Option<Pointers>,
        columns: Vec<SourceColumn>,
        reads: ReadColumns,
    ) -> Result<Self, VerifierError> {
        let slots = SourceIndex::new(columns.iter().map(|c| c.source))?;
        let (wire, remap) = Self::wire_map(gathers, |source| slots.slot(source))?;
        Ok(Self {
            slots,
            wire,
            remap,
            pointers,
            columns,
            reads,
        })
    }

    fn wire_map(
        gathers: &[SourceGather],
        mut column: impl FnMut(SourceId) -> Result<usize, VerifierError>,
    ) -> Result<(SourceIndex, Vec<usize>), VerifierError> {
        let mut wire = SourceIndex::default();
        let mut remap = Vec::with_capacity(gathers.len());
        for (position, gather) in gathers.iter().enumerate() {
            let first = wire.intern(gather.source, position)?;
            let slot = match remap.get(first) {
                Some(&slot) => slot,
                None => column(gather.source)?,
            };
            remap.push(slot);
        }
        Ok((wire, remap))
    }
}

pub(super) fn unified_pointers(
    records: &IntegerRecords,
    placement: &RecordPlacement,
) -> Result<Option<Pointers>, VerifierError> {
    if placement.pointer().is_none() {
        return Ok(None);
    }
    let mut cycles = Vec::with_capacity(placement.live() as usize);
    for tile in placement.tiles() {
        let start = tile.local_start as usize;
        let end = start + (1 << tile.log_size);
        let slice = records
            .cycles(tile.class_id)
            .get(start..end)
            .ok_or_else(|| failure("an admitted tile leaves its producer's cycles"))?;
        cycles.extend(slice.iter().map(|&cycle| cycle as usize));
    }
    Pointers::sparse(cycles, 1 << placement.log_t()).map(Some)
}

#[cfg(test)]
mod tests {
    use super::{
        G2Run, HostSources, Pointers, SourceGather, SourceId, SourceIndex, VerifierError, F128,
    };
    use binary_jolt_verifier::bitz::bridge::weights::Omega;

    // keep: (c) a permuted wire resolves each distinct source once across repeated gathers
    #[test]
    fn wire_remap_checks_identity_once_per_source() -> Result<(), VerifierError> {
        let ids = [SourceId::Imm, SourceId::Advice, SourceId::Rs2Value];
        let slots = SourceIndex::new(ids)?;
        let gathers = [ids[2], ids[1], ids[2], ids[0], ids[1]].map(|source| SourceGather {
            source,
            omega: Omega::default(),
            value: F128::default(),
        });
        let mut probes = 0;
        let (wire, remap) = HostSources::wire_map(&gathers, |source| {
            probes += 1;
            slots.slot(source)
        })?;
        assert_eq!(probes, ids.len());
        assert_eq!(remap, [2, 1, 2, 0, 1]);
        assert_eq!(wire.slot(SourceId::Advice)?, 1);
        assert_eq!(wire.slot(SourceId::Imm)?, 3);
        let missing = SourceIndex::new([ids[1], ids[2]])?;
        assert!(HostSources::wire_map(&gathers, |source| missing.slot(source)).is_err());
        assert!(SourceIndex::new([ids[0], ids[0]]).is_err());
        Ok(())
    }

    // keep: (e) a live gather cannot disappear when pointer rows or its native column are missing
    #[test]
    fn prefix_requires_pointers_sources_and_exact_count() -> Result<(), VerifierError> {
        let mut host = HostSources {
            slots: Default::default(),
            wire: Default::default(),
            remap: Vec::new(),
            pointers: None,
            columns: vec![],
            reads: Default::default(),
        };
        assert!(G2Run::gather_members(&host, &[]).is_ok_and(|members| members.is_empty()));
        let gathers = [SourceGather {
            source: SourceId::Rs1Value,
            omega: Omega::tensors(vec![])?,
            value: F128::from_raw(0),
        }];
        assert!(G2Run::gather_members(&host, &gathers).is_err());
        host.pointers = Some(Pointers::sparse(vec![0, 0], 1)?);
        assert!(G2Run::gather_members(&host, &gathers).is_err());
        assert!(G2Run::append_prefix(&mut Vec::new(), &gathers, vec![]).is_err());
        Ok(())
    }
}
