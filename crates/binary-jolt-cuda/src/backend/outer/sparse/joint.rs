//! The prologue and mixed outer batch retain their draw slots on the proof stream.
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(feature = "cuda")]
use crate::bitz::aux_reduce::records_projection::PlacedM;
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_prover::bitz::front::{PlacedOutcome, PlacedOutcomes};
use binary_jolt_prover::stages::hosted::device::{
    DeviceCompletion, DeviceMemberTerminal, HostedDeviceSpec,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_transcript::schedule::{
    EndState, Failure, Op, Output as WireOutput, Schedule, ValueRange,
};
use binary_jolt_verifier::bitz::auxiliary::{reduce::AuxMember, AuxSource};
use binary_jolt_verifier::bitz::leaves::AuxiliaryEndpoint;
use binary_jolt_verifier::bitz::sparse::{SparseGeometry, SparsePrologue};
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::hosted::{boolean_rounds, gf, HostedMember};
use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
use binary_jolt_verifier::stages::spartan::lane::{
    verify::expand, Output, SpartanLaneBatchChallenges, SpartanLaneBatchInputClaims,
    SpartanLaneBatchSumchecks, SpartanOuterOutputClaims,
};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;
use jolt_sumcheck::SumcheckError;

use super::super::{DeviceOuterProof, OuterError, OUTPUTS};
use super::{
    pack, EndpointValues, PlacedRows, ResidentMember, SparseLayout, Terminal, STAMP_FIELDS,
};
use crate::backend::{
    bitz::BitzError,
    memory::{replay_verifier, run_batch},
};
use crate::bitz::aux_reduce::FoldedReduction;
use crate::device::encoding::{from_limbs, limbs};
use crate::device::schedule::bytecode::hosted::{RecordSchedule, Source};
use crate::device::schedule::hosted_records::{
    Cuda, RecordBuffers, RecordCore, RecordIds, RecordImage, RecordStep,
};
use crate::device::schedule::outer::{FoldedOuter, FoldedOuterRows, ProductRounds};
use crate::device::schedule::ram::batch::{Batch, BoundMember, LocalStep};
use crate::device::schedule::{ScheduleError, SchedulePlan};
use crate::device::{DeviceTable, ProofContext, Shape, TableId, OUTER};
#[cfg(feature = "cuda")]
use binary_jolt_prover::bitz::front::{IntegerRun, PlacedGeometry};
#[cfg(feature = "cuda")]
use binary_jolt_verifier::transcript::PreparedTranscript;

#[cfg(any(test, feature = "cuda"))]
use super::{interpolate, NODES};
#[cfg(feature = "cuda")]
use super::{Args, FactorPlan, TABLES};
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::{MemberShape, Program};
#[cfg(feature = "cuda")]
use crate::device::schedule::ram::batch::Projection;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use binary_jolt_verifier::bitz::leaves::BoundPiece;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "sparse members bind the checked scratch and row leases"
)]
unsafe extern "C" {
    pub(super) fn binary_jolt_launch_bitz_sparse_placed(
        stream: *mut c_void,
        args: *const Args,
        placed: *const PlacedM,
        first: u64,
        pointers: u64,
        terminal: *const Terminal,
        plan: *const FactorPlan,
    ) -> i32;
}

#[derive(Debug)]
pub(crate) struct JointBatch {
    driver: Driver,
    products: Vec<ProductSlot>,
}

#[derive(Debug)]
enum Driver {
    Scheduled(Box<(RecordSchedule, Batch)>),
    Hosted {
        prefix: usize,
        tables: Vec<[TableId<F128>; 2]>,
    },
}

#[derive(Debug)]
struct ProductSlot {
    capacity: usize,
    degrees: Vec<usize>,
    ids: RecordIds,
}

#[derive(Debug)]
pub(super) struct Layout {
    pub(super) joint: Arc<JointBatch>,
    completion: TableId<F128>,
    slots: Vec<Slots>,
    prologue: SchedulePlan,
}

#[derive(Debug)]
struct Slots {
    point: TableId<F128>,
    inputs: TableId<F128>,
    draws: Range<usize>,
}

fn placed_windows(geometry: &SparseGeometry) -> impl Iterator<Item = (&[usize], usize)> {
    let widths = geometry
        .members()
        .iter()
        .map(|m| m.endpoint().values().len())
        .chain([PARTIALS]);
    geometry.degrees().zip(widths)
}

impl JointBatch {
    pub(crate) fn new(
        shape: &mut Shape,
        geometry: Option<&SparseGeometry>,
        records: Option<&RecordEntries>,
        placed: bool,
    ) -> Result<Self, BitzError> {
        let native = SpartanLaneBatchSumchecks::<F128>::for_geometry(shape.log_t() as usize)
            .map_err(|_| BitzError::Shape)?
            .degree_schedule()
            .map_err(|_| BitzError::Shape)?;
        let mut products = Vec::new();
        if let Some(records) = records {
            for (family, rounds) in gf::rounds(records) {
                let capacity = usize::try_from(records.family_capacity(family))
                    .map_err(|_| BitzError::Shape)?;
                products.push(ProductSlot {
                    capacity,
                    degrees: gf::degrees(rounds),
                    ids: RecordIds::outer_product(shape, rounds, capacity, OUTER..=OUTER)?,
                });
            }
        }
        if let Some(sparse) = geometry {
            let prefix = sparse.degrees().count();
            if prefix != 0 && (!placed || sparse.members().is_empty()) {
                let mut tables = Vec::with_capacity(products.len());
                for product in &products {
                    tables.push([
                        shape.table(product.degrees.len() + 1, OUTER..=OUTER)?,
                        shape.table(4, OUTER..=OUTER)?,
                    ]);
                }
                return Ok(Self {
                    driver: Driver::Hosted { prefix, tables },
                    products,
                });
            }
        }
        let (degrees, widths): (Vec<_>, Vec<_>) = geometry
            .into_iter()
            .flat_map(placed_windows)
            .chain(products.iter().map(|p| (p.degrees.as_slice(), 4)))
            .unzip();
        let schedule =
            RecordSchedule::from_windows(&boolean_rounds(&native), OUTPUTS, &degrees, &widths)?;
        let batch = Batch::declare(
            shape,
            schedule.schedule().clone(),
            schedule.members().map(|(_, m)| m.clone()).collect(),
            OUTER..=OUTER,
        )?;
        Ok(Self {
            driver: Driver::Scheduled(Box::new((schedule, batch))),
            products,
        })
    }

    pub(in crate::backend) fn accepts(&self, members: &[Box<dyn HostedProver>]) -> bool {
        let prefix = match &self.driver {
            Driver::Scheduled(_) => 0,
            Driver::Hosted { prefix, .. } => *prefix,
        };
        let Some((other, products)) = members.split_at_checked(prefix) else {
            return false;
        };
        products.len() == self.products.len()
            && other.iter().all(|member| {
                matches!(
                    member.device_spec(),
                    Some(HostedDeviceSpec::Sparse(_) | HostedDeviceSpec::ResidentAuxiliary)
                )
            })
            && products.iter().zip(&self.products).all(|(member, slot)| {
                member.outer_product().is_some_and(|product| {
                    product.rows.len() <= slot.capacity
                        && product.tau.len() == slot.degrees.len()
                        && member.degrees() == slot.degrees.as_slice()
                        && member.num_rounds() == slot.degrees.len()
                        && !member.exits()
                        && !member.absorbs_input()
                        && member.input_claim() == F128::default()
                })
            })
    }

    pub(in crate::backend) fn lower_hosted(
        &self,
        ctx: &ProofContext,
        members: &mut [Box<dyn HostedProver>],
    ) -> Result<bool, OuterError> {
        let Driver::Hosted { prefix, tables } = &self.driver else {
            return Ok(false);
        };
        let products = members.get_mut(*prefix..).ok_or(OuterError::Relation)?;
        if products.len() != self.products.len() {
            return Err(OuterError::Relation);
        }
        let slots = products.iter_mut().zip(&self.products);
        for ((member, slot), &[draws, reply]) in slots.zip(tables) {
            let Product { image, buffers } = slot.upload(ctx, member.as_ref())?;
            *member = Box::new(ProductRounds::new(
                image,
                buffers,
                ctx.reserve(draws, slot.degrees.len() + 1)?,
                ctx.reserve(reply, 4)?,
            )?);
        }
        Ok(true)
    }
}

impl Layout {
    pub(super) fn new(
        shape: &mut Shape,
        geometry: &SparseGeometry,
        auxiliary: Option<&AuxSource>,
    ) -> Result<Self, BitzError> {
        if geometry.degrees().count() != geometry.members().len() + usize::from(auxiliary.is_some())
        {
            return Err(BitzError::Shape);
        }
        let joint = match &shape.outer_products {
            Some(products) => Arc::clone(products),
            None => Arc::new(JointBatch::new(shape, Some(geometry), None, true)?),
        };
        let Driver::Scheduled(driver) = &joint.driver else {
            return Err(BitzError::Shape);
        };
        let mut planned = driver.0.members().skip(1);
        for (degrees, width) in placed_windows(geometry) {
            let (_, member) = planned.next().ok_or(BitzError::Shape)?;
            let rounds = member.degrees.iter().copied().map(usize::from);
            if member.outputs != width || !rounds.eq(degrees.iter().copied()) {
                return Err(BitzError::Shape);
            }
        }
        if planned.count() != joint.products.len() {
            return Err(BitzError::Shape);
        }
        let mut slots = Vec::with_capacity(geometry.members().len());
        for (member, draws) in geometry.member_draws() {
            let decoder = matches!(member.endpoint(), EndpointValues::Decoder(_));
            slots.push(Slots {
                point: shape.table(member.degrees().len() + 1, OUTER..=OUTER)?,
                inputs: shape
                    .table(4 + draws.len() + if decoder { 3 } else { 0 }, OUTER..=OUTER)?,
                draws,
            });
        }
        let count =
            u32::try_from(geometry.prologue_draws(auxiliary)).map_err(|_| BitzError::Shape)?;
        let mut builder = Schedule::builder(count, 0, 1);
        let bits = geometry.prologue_bits().map_err(|_| BitzError::Shape)?;
        builder
            .push(Op::Grind { bits, nonce: 0 })
            .map_err(|_| BitzError::Shape)?;
        builder
            .push(Op::Squeeze {
                into: ValueRange {
                    start: 0,
                    len: count,
                },
            })
            .map_err(|_| BitzError::Shape)?;
        let prologue =
            SchedulePlan::new(shape, builder.build(None).map_err(|_| BitzError::Shape)?)?;
        Ok(Self {
            joint,
            completion: shape.table(STAMP_FIELDS, OUTER..=OUTER)?,
            slots,
            prologue,
        })
    }
}

struct Auxiliary {
    source: AuxSource,
    claims: Vec<AuxiliaryEndpoint>,
    before: BinaryJoltTranscript,
    rows: DeviceTable<[u64; 4]>,
    reduction: FoldedReduction,
    input: F128,
    gamma_start: usize,
}
struct Bound {
    prologue: SparsePrologue,
    draws: DeviceTable<F128>,
    start: usize,
    pieces: Vec<Option<Decoder>>,
    auxiliary: Option<Auxiliary>,
    publish: PlacedOutcomes,
}
pub(super) struct Decoder {
    pub(super) metadata: Vec<u64>,
    pub(super) fields: Vec<F128>,
    values: [F128; 2],
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
impl Decoder {
    pub(super) fn new(member: &MemberShape, pieces: &[BoundPiece]) -> Result<Self, BitzError> {
        use binary_jolt_verifier::bitz::{
            leaves::{PieceClass, PieceWeight},
            sparse::DecoderWeights,
        };
        let opcode = member.opcode();
        let mut terms = pieces.iter().filter(
            |p| matches!(p.piece.class,PieceClass::Quotient(op)|PieceClass::Gap(op) if op==opcode),
        );
        let q = terms.next().ok_or(BitzError::Shape)?;
        let g = terms.next().ok_or(BitzError::Shape)?;
        if q.piece.class != PieceClass::Quotient(opcode)
            || g.piece.class != PieceClass::Gap(opcode)
            || terms.next().is_some()
        {
            return Err(BitzError::Shape);
        }
        let (PieceWeight::Original(qw), PieceWeight::Original(gw)) =
            (&q.piece.weight, &g.piece.weight)
        else {
            return Err(BitzError::Shape);
        };
        let width = opcode.width().bits();
        let weights = DecoderWeights::new(
            qw.clone(),
            gw.clone(),
            width as usize,
            member.block().log_capacity,
        )
        .map_err(|_| BitzError::Shape)?;
        let (metadata, fields) = Program::decoder(u64::from(width), &weights)?;
        Ok(Self {
            metadata,
            fields,
            values: [q.value, g.value],
        })
    }
}

#[derive(Default)]
pub(in crate::backend) struct JointOuter(Mutex<Option<Bound>>);
impl Debug for JointOuter {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("JointOuter").finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl JointOuter {
    pub(in crate::backend) fn bind(
        &self,
        ctx: &ProofContext,
        run: IntegerRun,
        prepared: PlacedGeometry<'_>,
        transcript: &mut impl PreparedTranscript,
        reduction: Option<&FoldedReduction>,
        layouts: &[SparseLayout],
    ) -> Result<IntegerRun, BitzError> {
        use crate::backend::pcs::CudaAuxiliaryCommitted;
        use binary_jolt_verifier::bitz::sparse::PROLOGUE_TAG;
        use jolt_transcript::Transcript;
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let layout = layouts
            .first()
            .and_then(|l| l.completion.as_deref())
            .ok_or(BitzError::Shape)?;
        if slot.is_some() || layout.slots.len() != layouts.len() {
            return Err(BitzError::Shape);
        }
        let mut before = replay_verifier(transcript.integer_prover_transcript());
        if prepared.sparse.prologue_loss() != 0 {
            before.append_bytes(PROLOGUE_TAG);
        }
        let initial = EndState::capture(&before).map_err(|_| BitzError::ScheduleReceipt)?;
        let (receipt, draws, start) = layout
            .prologue
            .prepare(ctx)?
            .draws(&initial, layout.prologue.value_count())?;
        let mut pieces = Vec::with_capacity(layouts.len());
        for l in layouts {
            if l.descriptor[0] != 2 {
                pieces.push(None);
                continue;
            }
            let decoder = Decoder::new(&l.member, run.placed_decoder())?;
            if decoder.metadata.len().div_ceil(2) > l.lengths[1]
                || decoder.fields.len() > l.lengths[2]
            {
                return Err(BitzError::Shape);
            }
            pieces.push(Some(decoder));
        }
        let nonce = *receipt
            .records
            .nonces
            .first()
            .ok_or(BitzError::ScheduleReceipt)?;
        let run = run
            .with_placed_outer(prepared, nonce, transcript)
            .map_err(|e| BitzError::Device(Box::new(e)))?;
        let (prologue, publish) = run.placed_outer().ok_or(BitzError::Shape)?;
        if !layouts
            .iter()
            .map(|l| &l.member)
            .eq(prologue.members().iter().map(|m| m.shape()))
        {
            return Err(BitzError::Shape);
        }
        let before = replay_verifier(transcript.integer_prover_transcript());
        let auxiliary = match (
            run.placed_auxiliary(transcript)
                .map_err(|e| BitzError::Device(Box::new(e)))?,
            reduction,
        ) {
            (Some(aux), Some(reduction)) => {
                let oracle = &aux
                    .state
                    .downcast_ref::<CudaAuxiliaryCommitted>()
                    .ok_or(BitzError::Shape)?
                    .oracle;
                let gamma_start = prepared.sparse.sparse_coordinates();
                if receipt.records.squeezed.get(gamma_start..) != Some(aux.gammas.as_slice()) {
                    return Err(BitzError::ScheduleReceipt);
                }
                Some(Auxiliary {
                    source: aux.source.clone(),
                    claims: aux.claims.to_vec(),
                    before,
                    rows: oracle.rows().clone(),
                    reduction: reduction.clone(),
                    input: aux.input,
                    gamma_start: start + gamma_start,
                })
            }
            (None, None) => None,
            _ => return Err(BitzError::Shape),
        };
        if EndState::capture(transcript.integer_prover_transcript())
            .map_err(|_| BitzError::ScheduleReceipt)?
            != receipt.end_state
        {
            return Err(BitzError::ScheduleReceipt);
        }
        *slot = Some(Bound {
            prologue: prologue.clone(),
            draws,
            start,
            pieces,
            auxiliary,
            publish,
        });
        Ok(run)
    }
}

pub(in crate::backend) struct SparseWriter<'a> {
    rows: &'a PlacedRows,
    plan: &'a Layout,
    bound: Bound,
    producers: Vec<ResidentMember<'a>>,
    completion: DeviceTable<F128>,
}

impl<'a> SparseWriter<'a> {
    pub(super) fn new(
        ctx: &ProofContext,
        rows: &'a PlacedRows,
        writer: &JointOuter,
        layouts: &'a [SparseLayout],
        plan: &'a Layout,
    ) -> Result<Self, OuterError> {
        let bound = writer
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or(OuterError::Relation)?;
        if !rows.slab.is_read_only()
            || !rows.slab.ctx.same_context(ctx)
            || !rows.rows.belongs_to(ctx.whir_workspace())
            || rows.rows.retired()
            || !bound.draws.is_read_only()
            || !bound.draws.ctx.same_context(ctx)
            || bound.start + plan.prologue.value_count() as usize > bound.draws.len()
            || bound.pieces.len() != layouts.len()
            || plan.slots.len() != layouts.len()
        {
            return Err(OuterError::Relation);
        }
        let mut producers = Vec::with_capacity(layouts.len());
        for (((l, slots), decoder), member) in layouts
            .iter()
            .zip(&plan.slots)
            .zip(&bound.pieces)
            .zip(bound.prologue.members())
        {
            let (first, pointers) = rows
                .span(l.member.opcode(), l.descriptor[3])
                .ok_or(OuterError::Relation)?;
            if first != l.first as u64
                || !rows.reader().contains_class(
                    rows.slab.device().addr() as u64,
                    rows.slab.len(),
                    first,
                    pointers,
                    l.descriptor[3],
                )
            {
                return Err(OuterError::Relation);
            }
            let mut p = ResidentMember::reserve(ctx, l, first, pointers)?;
            p.attach(
                ctx,
                slots,
                &bound.draws,
                bound.start,
                decoder.as_ref(),
                member.input_claim(),
            )?;
            producers.push(p);
        }
        Ok(Self {
            rows,
            plan,
            bound,
            producers,
            completion: ctx.reserve(plan.completion, STAMP_FIELDS)?,
        })
    }

    pub(in crate::backend) fn joint(&self) -> &'a JointBatch {
        &self.plan.joint
    }

    fn validate_stamp(&self, terminal: Terminal) -> Result<(), OuterError> {
        let stamp = self
            .completion
            .to_host()?
            .into_iter()
            .flat_map(limbs)
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| OuterError::Relation)?;
        terminal.publish(
            self.producers.len(),
            self.rows.fault().device().addr() as u64,
            stamp,
            (),
        )?;
        if self.rows.rows.retired() {
            return Err(OuterError::Relation);
        }
        Ok(())
    }
}

struct Product {
    image: RecordImage,
    buffers: RecordBuffers,
}

impl ProductSlot {
    fn upload(&self, ctx: &ProofContext, member: &dyn HostedProver) -> Result<Product, OuterError> {
        let product = member.outer_product().ok_or(OuterError::Relation)?;
        let image = RecordImage::outer_product(product.tau, product.rows)
            .map_err(SumcheckError::backend)?;
        let buffers = RecordBuffers::upload(ctx, &image, &self.ids)?;
        Ok(Product { image, buffers })
    }
}

impl Product {
    fn bound(&self) -> Result<BoundMember<'_>, OuterError> {
        let regions = self.buffers.regions();
        let core = RecordCore::for_batch(&self.image, regions)?;
        Ok(BoundMember {
            inputs: regions.all().to_vec(),
            emit: Box::new(move |slots, step| {
                let local = match step {
                    LocalStep::Round(round) => RecordStep::Round {
                        round,
                        degree: *self.image.degrees().get(round).ok_or(Failure::RoundWidth)?,
                    },
                    LocalStep::Outputs { first, len } => RecordStep::Terminal { first, len },
                };
                core.emit(slots, &Cuda, local)
            }),
        })
    }
}

impl JointBatch {
    #[expect(
        clippy::too_many_arguments,
        reason = "the native lane, placed writer and queued products share one transcript"
    )]
    pub(in crate::backend) fn prove(
        &self,
        ctx: &ProofContext,
        (native, used_resident): (&FoldedOuter<'_, FoldedOuterRows<'_>>, bool),
        mut writer: Option<SparseWriter<'_>>,
        queued: Vec<Box<dyn HostedProver>>,
        batch: &SpartanLaneBatchSumchecks<F128>,
        challenges: &SpartanLaneBatchChallenges<F128>,
        transcript: &mut BinaryJoltTranscript,
        out: &mut WireOutput,
    ) -> Result<DeviceOuterProof, OuterError> {
        if !self.accepts(&queued) {
            return Err(OuterError::Relation);
        }
        let Driver::Scheduled(driver) = &self.driver else {
            return Err(OuterError::Relation);
        };
        let (schedule, device_batch) = driver.as_ref();
        let products = queued
            .iter()
            .zip(&self.products)
            .map(|(member, slot)| slot.upload(ctx, member.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut inputs = writer
            .iter()
            .flat_map(|w| w.bound.prologue.members())
            .map(|m| m.input_claim())
            .collect::<Vec<_>>();
        let auxiliary = writer
            .as_ref()
            .and_then(|w| w.bound.auxiliary.as_ref().map(|aux| (w, aux)))
            .map(|(w, aux)| {
                aux.reduction
                    .joint_member(
                        &aux.rows,
                        &aux.source,
                        &aux.claims,
                        (&w.bound.draws, aux.gamma_start),
                        aux.input,
                    )
                    .map_err(SumcheckError::backend)
            })
            .transpose()?;
        let mut members = vec![native.member()];
        let stamp = if let Some(w) = &writer {
            let mut terminal = Terminal::new(w.completion.device().addr() as u64, w.rows.source())?;
            for producer in &w.producers {
                members.push(producer.bound(w.rows, &w.bound.draws, &w.completion, terminal));
                terminal.completed += 1;
            }
            Some((w, terminal))
        } else {
            None
        };
        if let Some(aux) = &auxiliary {
            inputs.push(aux.input_claim());
            members.push(aux.bound());
        }
        let placed = inputs.len();
        for product in &products {
            inputs.push(F128::default());
            members.push(product.bound()?);
        }
        let mut values = schedule.values(F128::default(), &inputs)?;
        let mut verifier = replay_verifier(transcript);
        let (rounds, reduced, _) = run_batch(
            device_batch,
            ctx,
            (transcript, out, 0..0),
            &mut values,
            &members,
            tracing::info_span!("cuda.outer.joint"),
            tracing::info_span!("cuda.outer.joint.replay"),
        )
        .map_err(|e| OuterError::Lane(Box::new(e)))?;
        drop(members);
        if let Some((w, terminal)) = stamp {
            w.validate_stamp(terminal)?;
        }
        let wire = schedule.outputs(Source::Native, &values)?;
        let [az, bz, cz] = wire.try_into().map_err(|_| OuterError::Relation)?;
        let lane = SpartanOuterOutputClaims { az, bz, cz };
        let claims = expand(&lane);
        let wires = (0..inputs.len())
            .map(|i| schedule.outputs(Source::Record(i), &values))
            .collect::<Result<Vec<_>, _>>()?;
        let (placed_wires, product_wires) = wires.split_at(placed);
        let (prologue, aux) = match &mut writer {
            Some(w) => (Some(&w.bound.prologue), w.bound.auxiliary.as_mut()),
            None => (None, None),
        };
        let endpoints = prologue
            .into_iter()
            .flat_map(SparsePrologue::members)
            .zip(placed_wires)
            .map(|(m, w)| m.endpoint_shape().from_values(w))
            .collect::<Result<Vec<_>, _>>()
            .map_err(SumcheckError::backend)?;
        let sparse = prologue
            .map(|p| p.checks(&endpoints))
            .transpose()
            .map_err(SumcheckError::backend)?
            .unwrap_or_default();
        let mut checks = sparse
            .iter()
            .map(|s| s as &dyn HostedMember)
            .collect::<Vec<_>>();
        let aux_check;
        if let Some(aux) = aux {
            let partials = (*placed_wires.last().ok_or(OuterError::Relation)?)
                .try_into()
                .map_err(|_| OuterError::Relation)?;
            aux_check = AuxMember::draw(&aux.source, &aux.claims, partials, &mut aux.before)
                .map_err(SumcheckError::backend)?;
            checks.push(&aux_check);
        }
        let product_checks = queued
            .iter()
            .zip(product_wires)
            .map(|(member, &wire)| {
                let product = member.outer_product().ok_or(OuterError::Relation)?;
                Ok(product.check(wire.try_into().map_err(|_| OuterError::Relation)?))
            })
            .collect::<Result<Vec<_>, OuterError>>()?;
        checks.extend(product_checks.iter().map(|p| p as &dyn HostedMember));
        let (points, mut outputs) = batch
            .verify_hosted(
                &SpartanLaneBatchInputClaims {
                    spartan_outer: Default::default(),
                },
                &batch.empty_input_points(),
                challenges,
                &claims,
                &rounds,
                &checks,
                &mut verifier,
                wire,
            )
            .map_err(SumcheckError::backend)?;
        let state = |t: &BinaryJoltTranscript| {
            EndState::capture(t).map_err(|kind| ScheduleError::at(0, kind))
        };
        if state(&verifier)? != state(transcript)? || outputs.len() != wires.len() {
            return Err(OuterError::Relation);
        }
        let outcomes = outputs
            .drain(placed..)
            .zip(queued)
            .zip(product_checks)
            .map(|((endpoint, member), check)| {
                let final_claim = check
                    .expected_final_claim(&endpoint.point)
                    .map_err(SumcheckError::backend)?;
                let terminal = DeviceMemberTerminal {
                    coefficient: endpoint.coefficient,
                    final_claim,
                    output_claims: check.output_claims().to_vec(),
                    completion: DeviceCompletion::Wire,
                };
                let outcome = terminal.complete(member, &reduced.point, None)?;
                if outcome.point != endpoint.point || outcome.scale != endpoint.scale {
                    return Err(OuterError::Relation);
                }
                Ok(outcome)
            })
            .collect::<Result<Vec<_>, OuterError>>()?;
        if let Some(w) = writer {
            let placed = outputs
                .into_iter()
                .zip(placed_wires)
                .map(|(o, w)| PlacedOutcome {
                    point: o.point,
                    output_claims: w.to_vec(),
                })
                .collect();
            w.bound
                .publish
                .set(placed)
                .map_err(|_| OuterError::Relation)?;
        }
        Ok(DeviceOuterProof {
            proof: (
                BatchProof {
                    rounds,
                    values: lane,
                },
                Output { claims, points },
            ),
            outcomes,
            used_resident,
        })
    }
}

impl ResidentMember<'_> {
    fn attach(
        &mut self,
        ctx: &ProofContext,
        slots: &Slots,
        draws: &DeviceTable<F128>,
        start: usize,
        decoder: Option<&Decoder>,
        claim: F128,
    ) -> Result<(), OuterError> {
        let inputs = ctx.reserve(
            slots.inputs,
            4 + slots.draws.len() + if decoder.is_some() { 3 } else { 0 },
        )?;
        let point = ctx.reserve(slots.point, self.shape.degrees().len() + 1)?;
        if let Some(d) = decoder {
            ctx.write_host_at(&self.tables[0], 0, &pack(&d.metadata))?;
            ctx.write_host_at(&self.tables[1], 0, &d.fields)?;
            ctx.write_host_at(
                &inputs,
                4 + slots.draws.len(),
                &[from_limbs(self.plan.pieces), d.values[0], d.values[1]],
            )?;
        }
        self.args.point[0] = [inputs.device().addr() as u64, inputs.len() as u64];
        self.args.point[1] = [self.plan.ordinal, 0];
        self.args.point[2] = [
            draws
                .device()
                .cast::<F128>()
                .wrapping_add(start + slots.draws.start)
                .addr() as u64,
            slots.draws.len() as u64,
        ];
        self.args.point[3] = limbs(claim);
        self.args.pointers[0] = point.device().addr() as u64;
        self.tables.extend([inputs, point]);
        Ok(())
    }

    fn bound<'b>(
        &'b self,
        rows: &'b PlacedRows,
        draws: &'b DeviceTable<F128>,
        completion: &'b DeviceTable<F128>,
        terminal: Terminal,
    ) -> BoundMember<'b> {
        BoundMember {
            inputs: self
                .tables
                .iter()
                .chain(rows.leases())
                .chain([draws, completion])
                .collect(),
            emit: Box::new(move |slots, step| {
                if rows.rows.retired()
                    || terminal.completed != self.plan.ordinal
                    || self.shape.degrees().is_empty()
                    || !rows.reader().contains_class(
                        rows.slab.device().addr() as u64,
                        rows.slab.len(),
                        self.first,
                        self.pointers,
                        self.args.member[3],
                    )
                {
                    return Err(Failure::TableShape);
                }
                #[cfg(feature = "cuda")]
                {
                    self.emit(rows.reader(), terminal, slots, step)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (slots, step);
                    Err(Failure::Sink)
                }
            }),
        }
    }

    #[cfg(feature = "cuda")]
    #[expect(
        unsafe_code,
        reason = "all pointers reference the bound joint schedule and member leases"
    )]
    fn emit(
        &self,
        reader: &PlacedM,
        terminal: Terminal,
        slots: &Projection<'_, '_>,
        step: LocalStep,
    ) -> Result<(i32, u8), Failure> {
        use super::{run_step, THREADS};
        use crate::device::schedule::outer::Slots;
        use crate::device::schedule::{cuda_memcpy_async, MEMCPY_DEVICE_TO_DEVICE, SUCCESS};

        unsafe extern "C" {
            fn binary_jolt_launch_bitz_sparse_step(
                stream: *mut c_void,
                args: *const Args,
                placed: *const PlacedM,
                terminal: *const Terminal,
                draw: *const c_void,
            ) -> i32;
            fn binary_jolt_launch_bitz_sparse_reply(
                stream: *mut c_void,
                src: *const c_void,
                dst: *mut c_void,
                coefficient: *const c_void,
                matrix: *const Matrix,
                width: usize,
            ) -> i32;
        }
        let n = self.shape.degrees().len();
        let outputs = self.shape.endpoint().values().len();
        let round = match step {
            LocalStep::Round(round) if round < n => round,
            LocalStep::Outputs { first: 0, len } if len == outputs => n,
            _ => return Err(Failure::TableShape),
        };
        let mut args = self.args;
        args.round = round as u64;
        let (out, stream) = slots.destination();
        let draw = slots.draw(round)?;
        let status = SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_step", || {
            // SAFETY: the projected draw is live and point has n coordinates and one prefix stamp.
            unsafe {
                binary_jolt_launch_bitz_sparse_step(
                    stream,
                    &raw const args,
                    reader,
                    &raw const terminal,
                    draw,
                )
            }
        });
        if status != SUCCESS {
            return Ok((status, 0));
        }
        let descriptor = args.member;
        let mut launch = |op, work: usize| {
            args.op = op;
            args.tiles = work.div_ceil(THREADS) as u64;
            let status = SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_placed", || {
                // SAFETY: the stream holds the immutable row view and the checked scratch tables.
                unsafe {
                    binary_jolt_launch_bitz_sparse_placed(
                        stream,
                        &raw const args,
                        reader,
                        self.first,
                        self.pointers,
                        &raw const terminal,
                        self.plan,
                    )
                }
            });
            if status == SUCCESS {
                Ok(())
            } else {
                Err(status)
            }
        };
        if round == 0 {
            let work = if descriptor[0] == 2 {
                self.tables[1].len()
            } else {
                descriptor[3] as usize + 1
            };
            if let Err(status) = launch(4, 1).and_then(|()| launch(0, work)) {
                return Ok((status, 0));
            }
        }
        let degree = self.shape.degrees().get(round).copied();
        if let Err(status) = run_step(descriptor, degree, outputs, round, launch) {
            return Ok((status, 0));
        }
        let reply = self.tables[TABLES - 2].device();
        let Some(degree) = degree else {
            return Ok((
                // SAFETY: the member sends its full, unweighted endpoint into a matching sender window.
                unsafe {
                    cuda_memcpy_async(
                        out,
                        reply,
                        std::mem::size_of_val(self.shape.endpoint().values()),
                        MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                0,
            ));
        };
        let matrix = matrix(degree)?;
        let coefficient = slots.draw(0)?;
        let status = SchedulePlan::bitz_launch("binary_jolt_launch_bitz_sparse_reply", || {
            // SAFETY: the joint batch allocates degree + 1 slots and the kernel copies its matrix.
            unsafe {
                binary_jolt_launch_bitz_sparse_reply(
                    stream,
                    reply,
                    out,
                    coefficient,
                    matrix,
                    degree + 1,
                )
            }
        });
        Ok((status, degree as u8))
    }
}

#[cfg(any(test, feature = "cuda"))]
type Matrix = [[[u64; 2]; NODES]; NODES];

pub fn prime_sparse_round_matrices() {
    #[cfg(any(test, feature = "cuda"))]
    for degree in 1..NODES {
        let _ = matrix(degree);
    }
}

#[cfg(any(test, feature = "cuda"))]
fn matrix(degree: usize) -> Result<&'static Matrix, Failure> {
    use std::sync::OnceLock;
    static MATRICES: [OnceLock<Matrix>; NODES] = [const { OnceLock::new() }; NODES];
    if degree == 0 {
        return Err(Failure::RoundWidth);
    }
    Ok(MATRICES
        .get(degree)
        .ok_or(Failure::RoundWidth)?
        .get_or_init(|| {
            let mut basis = [F128::default(); NODES];
            let mut result = [[[0; 2]; NODES]; NODES];
            for j in 0..=degree {
                basis[j] = F128::from_raw(1);
                let polynomial = interpolate(&basis[..=degree]);
                for (row, &coefficient) in result.iter_mut().zip(polynomial.coefficients()) {
                    row[j] = limbs(coefficient);
                }
                basis[j] = F128::default();
            }
            result
        }))
}

// keep: (c) Every sparse message uses the hosted interpolator's coefficient basis.
#[test]
fn sparse_round_matrix_matches_host() -> Result<(), Failure> {
    for degree in 2..NODES {
        let values: Vec<_> = (0..=degree)
            .map(|i| F128::from_raw((i as u128 + 7).pow(3)))
            .collect();
        let expected = interpolate(&values);
        let matrix = matrix(degree)?;
        for (i, row) in matrix.iter().enumerate().take(degree + 1) {
            let value = row
                .iter()
                .zip(&values)
                .fold(F128::default(), |sum, (&m, &x)| sum + from_limbs(m) * x);
            assert_eq!(
                value,
                expected.coefficients().get(i).copied().unwrap_or_default()
            );
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "test-utils", feature = "cuda"))]
mod tests;
