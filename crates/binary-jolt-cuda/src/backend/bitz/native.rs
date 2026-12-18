#[cfg(feature = "cuda")]
mod execution;

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
mod messages;
#[cfg(all(test, feature = "test-utils"))]
pub(in crate::backend) mod oracle;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(in crate::backend) mod writer;
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use std::sync::Arc;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use writer::Layout as WriterLayout;
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use writer::{ArithmeticWriter, Scatter};

#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use super::shared::Shared;
use crate::backend::CudaSession;
use crate::bitz::aux_reduce::records_projection::PlacedRows;
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use crate::bitz::aux_reduce::records_projection::ScatterRows;
use crate::bitz::aux_reduce::records_projection::{folded_view, split_catalogue};
use crate::bitz::compact::folded::{PayloadWriter, RecordMetadata, RecordTables, ScatterReceipt};
use crate::bitz::compact::{CompactSource, RecordError};
use crate::bitz::launch::BitzBitViewArgs;
use crate::device::DeviceTable;
use binary_jolt_integer::Modulus;
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use binary_jolt_prover::bitz::front::IntegerRun;
use binary_jolt_prover::bitz::front::PlacedGeometry;
use binary_jolt_prover::error::BinaryJoltProverError;
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::leaves::PieceClass;
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::{BitzPlan, PrimeSource};
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use binary_jolt_verifier::grinding::VectorProver;
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use std::sync::atomic::{AtomicU64, Ordering};

use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use jolt_field::F128;
#[cfg(all(test, feature = "test-utils"))]
use std::error::Error;

use crate::bitz::aux_reduce::FoldedReduction;
use crate::bitz::tree::folded::{PlacedBanks, PlacedForestLayout};
use crate::device::replay::m_records::{MScatterPlan, M_STATUS_WORDS};
use crate::device::replay::x_ingress::{XIngressPlan, X_EVENT_WORDS, X_PORT_SIDE_WORDS};
use crate::device::whir::{AuxiliaryRows, AuxiliaryWhir, GRIND_FIELDS};
use crate::device::{ProofContext, Shape, TableId, BITZ_FRONT, OUTER};

use super::partials::PartialLayout;
use super::piop::BitzPiopLayout;
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use super::piop::PrimeParameters;
use super::tree::TreeLayout;
use super::{device_error, BitzError};
#[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
use crate::backend::outer::sparse::JointOuter;
use crate::backend::outer::sparse::{SparseLayout, SparseReplay};

#[derive(Debug, thiserror::Error)]
#[error("resident BitZ requires the placed arithmetic binding for this proof")]
pub(super) struct MissingPlacement;

#[derive(Debug, Clone, Copy)]
pub(in crate::backend) struct ResidentMPackScratch {
    pub class_table: TableId<u8>,
    pub max_bytecode_rows: usize,
    pub tiles: TableId<u64>,
    pub tile_words: usize,
    pub status: TableId<u64>,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::backend) struct ResidentXPackScratch {
    pub events: TableId<u64>,
    pub events_words: usize,
    pub port_side: TableId<u64>,
    pub port_side_words: usize,
    pub tile_counts: TableId<u32>,
    pub tile_words: usize,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::backend) struct ResidentPackScratch {
    pub m: Option<ResidentMPackScratch>,
    pub x: Option<ResidentXPackScratch>,
}

#[derive(Debug)]
pub(crate) struct BitzLayouts {
    integer: IntegerLayout,
    plan: BitzPlan,
    pub(in crate::backend) sparse: Vec<SparseLayout>,
    piop: BitzPiopLayout,
    partials: PartialLayout,
    tree: Forests,
    auxiliary: Option<Auxiliary>,
    guard: TableId<F128>,
    #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
    writer: Option<WriterLayout>,
    catalogue: Option<(TableId<F128>, Vec<[u64; 10]>)>,
    fault_slot: Option<TableId<F128>>,
    staged_primary: Option<TableId<F128>>,
    staged_secondary: Option<TableId<F128>>,
    pack_scratch: Option<ResidentPackScratch>,
}

#[derive(Debug)]
struct Auxiliary {
    source: AuxSource,
    reduction: FoldedReduction,
    whir: AuxiliaryWhir,
}

#[derive(Debug)]
enum Forests {
    Control(#[cfg(feature = "cuda")] Box<TreeLayout>),
    Placed(Box<PlacedForestLayout>),
}

impl From<RecordError> for BitzError {
    fn from(error: RecordError) -> Self {
        device_error(error)
    }
}

pub(in crate::backend) struct ArithmeticWorkspace<'a> {
    pub ticket: u64,
    pub scatter: ScatterReceipt,
    pub fq: DeviceTable<F128>,
    pub grind: DeviceTable<F128>,
    pub recipe: (&'a DeviceTable<F128>, usize),
    pub partials: [DeviceTable<F128>; 3],
    pub split: [DeviceTable<F128>; 4],
    pub catalogue: DeviceTable<F128>,
    pub auxiliary: Option<(&'a AuxSource, &'a FoldedReduction, AuxiliaryRows)>,
}

// Scatter and template installation precede the device prime draw.
pub(in crate::backend) trait ArithmeticReplay<R> {
    fn scatter(
        &mut self,
        payloads: (PayloadWriter<'_>, Option<PayloadWriter<'_>>),
        templates: &[Vec<F128>; 5],
        catalogue: (PayloadWriter<'_>, &[[u64; 10]]),
        jobs: usize,
    ) -> Result<(), BitzError>;

    fn bind(
        &mut self,
        plan: &BitzPlan,
        records: (RecordTables<'_>, BitzBitViewArgs),
        native: Option<&PlacedRows>,
        banks: &PlacedBanks,
        workspace: ArithmeticWorkspace<'_>,
    ) -> Result<R, BitzError>;
}

pub(in crate::backend) struct BorrowedArithmetic<'a, R> {
    pub(in crate::backend) source: CompactSource,
    pub(in crate::backend) native: Option<(&'a CudaSession<'a>, SparseReplay<'a>)>,
    pub(in crate::backend) writer: &'a mut dyn ArithmeticReplay<R>,
}

impl BitzLayouts {
    pub(in crate::backend) fn is_placed(&self) -> bool {
        matches!(self.tree, Forests::Placed(_))
    }

    pub(in crate::backend) fn admits_placed(&self, geometry: &PlacedGeometry<'_>) -> bool {
        self.is_placed()
            && &self.integer == geometry.layout
            && &self.plan == geometry.plan
            && self.auxiliary.as_ref().map(|a| &a.source) == geometry.auxiliary
            && self
                .sparse
                .iter()
                .map(|l| &l.member)
                .eq(geometry.sparse.members().iter())
    }

    pub(in crate::backend) fn placed_payload_capacities(
        &self,
        trace_rows: u64,
    ) -> Result<(usize, usize, Option<usize>), BitzError> {
        let advice = if self.integer.has_m_blocks() {
            self.piop
                .records
                .placed_advice(trace_rows)
                .map_err(device_error)?
        } else {
            0
        };
        let (primary, secondary) = self.piop.records.placed_capacities()?;
        Ok((advice, primary, secondary))
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend) fn auxiliary_reduction(&self) -> Option<&FoldedReduction> {
        self.auxiliary.as_ref().map(|a| &a.reduction)
    }

    pub(crate) fn auxiliary_whir(&self) -> Option<&AuxiliaryWhir> {
        self.auxiliary.as_ref().map(|a| &a.whir)
    }

    #[cfg(all(not(feature = "cuda"), test, feature = "test-utils"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors submit::Input fields for host-backed tests"
    )]
    pub(in crate::backend) fn submit_placed_host<'a>(
        &self,
        ctx: &ProofContext,
        source: CompactSource,
        native: Option<(&'a CudaSession<'a>, ScatterRows<'a>, PlacedGeometry<'a>)>,
        transcript: &'a mut BinaryJoltTranscript,
        scatter: &'a mut Scatter<'a>,
        keccak: Option<Shared<'a, '_>>,
        vectors: Option<&'a mut VectorProver>,
        wire: &'a mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let error = |e| BinaryJoltProverError::Device(Box::new(e));
        if native
            .as_ref()
            .is_some_and(|(_, _, p)| !self.admits_placed(p))
        {
            return Err(error(BitzError::Shape));
        }
        let joint = (!self.sparse.is_empty()).then(|| Arc::new(JointOuter::default()));
        let native = native.map(|(session, rows, _)| {
            (
                session,
                SparseReplay {
                    rows,
                    writer: joint.clone(),
                },
            )
        });
        let mut pending = crate::backend::memory::replay_verifier(transcript);
        let mut writer = ArithmeticWriter {
            layouts: self,
            ctx,
            source,
            transcript: &mut pending,
            wire,
            scatter,
            keccak,
            vectors,
        };
        let run = self
            .produce(
                ctx,
                BorrowedArithmetic {
                    source,
                    native,
                    writer: &mut writer,
                },
            )
            .map_err(error)?;
        transcript.duplex_sponge_state = pending.duplex_sponge_state;
        Ok(run)
    }

    #[cfg(not(feature = "cuda"))]
    pub(in crate::backend) fn submit_placed<R>(
        &self,
        ctx: &ProofContext,
        input: Option<BorrowedArithmetic<'_, R>>,
    ) -> Result<R, BinaryJoltProverError> {
        let Some(input) = input else {
            crate::device::telemetry::decline("bitz.missing_placement", true);
            return Err(BinaryJoltProverError::Device(Box::new(MissingPlacement)));
        };
        self.produce(ctx, input)
            .map_err(|error| BinaryJoltProverError::Device(Box::new(error)))
    }

    fn produce<R>(
        &self,
        ctx: &ProofContext,
        input: BorrowedArithmetic<'_, R>,
    ) -> Result<R, BitzError> {
        let BorrowedArithmetic {
            source,
            native,
            writer,
        } = input;
        if !self.sparse.is_empty()
            && native
                .as_ref()
                .is_none_or(|(_, replay)| replay.writer.is_none())
        {
            return Err(device_error(MissingPlacement));
        }
        if self.integer.has_m_blocks() != native.is_some()
            || native.as_ref().is_some_and(|(session, replay)| {
                !ctx.same_context(session.context()) || source != replay.rows.source
            })
        {
            return Err(BitzError::Shape);
        }
        self.staged(ctx, source, writer, |writer, records, banks, workspace| {
            let submit = |placed: Option<&PlacedRows>| {
                let (view, _leases) = folded_view(
                    records,
                    placed.map(|rows| &rows.slab),
                    self.integer.has_m_blocks(),
                    self.piop.compact().rectangles.len(),
                )
                .map_err(device_error)?;
                if !workspace.scatter.matches(workspace.ticket, view.p) {
                    return Err(BitzError::ScheduleReceipt);
                }
                writer.bind(&self.plan, (records, view), placed, banks, workspace)
            };
            match native {
                Some((session, replay)) => session.install_placed_sparse(
                    replay,
                    &self.piop.records,
                    records.primary()[0],
                    |rows| submit(Some(rows)),
                ),
                None => submit(None),
            }
        })
    }

    fn staged<R, W: ArithmeticReplay<R> + ?Sized>(
        &self,
        ctx: &ProofContext,
        source: CompactSource,
        writer: &mut W,
        finish: impl FnOnce(
            &mut W,
            RecordTables<'_>,
            &PlacedBanks,
            ArithmeticWorkspace<'_>,
        ) -> Result<R, BitzError>,
    ) -> Result<R, BitzError> {
        let Forests::Placed(forests) = &self.tree else {
            return Err(BitzError::Shape);
        };
        let (slot, windows) = self.catalogue.as_ref().ok_or(BitzError::Shape)?;
        let mut catalogue = ctx.reserve(*slot, windows.len() * 5)?;
        let banks = forests.bind(ctx).map_err(BitzError::Device)?;
        if banks.forests.len() != forests.forest_count()
            || banks.descriptors.len() != banks.forests.len()
            || banks.leases.len() != banks.forests.len()
            || !(1..=4096).contains(&banks.max_blocks)
            || banks
                .batch
                .iter()
                .chain(banks.forests.iter().flatten())
                .any(DeviceTable::is_empty)
        {
            return Err(BitzError::Shape);
        }
        let fq = self.piop.bind(ctx).map_err(device_error)?;
        let grind = ctx.reserve(self.guard, GRIND_FIELDS)?;
        let partials = self.partials.bind(ctx)?;
        let split = self.piop.records.bind_split(ctx)?;
        let auxiliary = self
            .auxiliary
            .as_ref()
            .map(|aux| {
                aux.whir
                    .reserve(ctx)
                    .map(|rows| (&aux.source, &aux.reduction, rows))
            })
            .transpose()
            .map_err(device_error)?;
        if auxiliary.is_some() != (self.plan.schedule.levels.len() > 1) {
            return Err(BitzError::Shape);
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let ticket = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| BitzError::ScheduleReceipt)?;
        let (bound, recipe, jobs, scatter) = self.piop.records.prepare_placed(
            ctx,
            source,
            ticket,
            |primary, secondary, templates, jobs| {
                writer.scatter(
                    (primary, secondary),
                    templates,
                    (PayloadWriter::new(&mut catalogue, source), windows),
                    jobs,
                )
            },
        )?;
        let records = bound.tables(source).map_err(device_error)?;
        let workspace = ArithmeticWorkspace {
            ticket,
            scatter,
            fq,
            grind,
            recipe: (&recipe, jobs),
            partials,
            split,
            catalogue: catalogue.into_read_only(),
            auxiliary,
        };
        if workspace.recipe.1 == 0
            || workspace.catalogue.is_empty()
            || workspace.auxiliary.is_some() != self.plan.schedule.aux.is_some()
            || workspace
                .partials
                .iter()
                .chain(&workspace.split)
                .chain([&workspace.fq, &workspace.grind])
                .any(DeviceTable::is_empty)
        {
            return Err(BitzError::Shape);
        }
        finish(writer, records, &banks, workspace)
    }

    pub(crate) fn declare(
        shape: &mut Shape,
        prepared: &PreparedInteger,
        resident: bool,
    ) -> Result<Option<Self>, BitzError> {
        let (Some(integer), Some(plan)) = (prepared.layout(), prepared.plan()) else {
            return Ok(None);
        };
        let placed = prepared.version().includes_xbigint() || integer.is_bigint();
        if placed && !resident {
            return Err(device_error(MissingPlacement));
        }
        let mut layouts = Self::arithmetic(
            shape,
            integer,
            plan,
            prepared.auxiliary(),
            Vec::new(),
            placed,
        )?;
        layouts.sparse = SparseLayout::declare(
            shape,
            prepared,
            resident,
            layouts
                .catalogue
                .as_ref()
                .map(|(_, windows)| windows.as_slice()),
        )?;
        Ok(Some(layouts))
    }

    pub(crate) fn declare_placed_arithmetic(
        shape: &mut Shape,
        geometry: &PlacedGeometry<'_>,
        classes: &[PieceClass],
        bytecode_rows: usize,
        placed: bool,
    ) -> Result<Self, BitzError> {
        let mut layouts = Self::arithmetic(
            shape,
            geometry.layout,
            geometry.plan,
            geometry.auxiliary,
            Vec::new(),
            placed,
        )?;
        let windows = layouts
            .catalogue
            .as_ref()
            .map(|(_, windows)| windows.as_slice())
            .ok_or(BitzError::Shape)?;
        layouts.sparse = SparseLayout::placed(shape, geometry, classes, windows)?;
        if placed || geometry.layout.has_m_blocks() {
            layouts.fault_slot = Some(shape.table(1, BITZ_FRONT..=OUTER)?);
        }
        if placed {
            let (primary_cap, secondary_cap) = layouts.piop.records.placed_capacities()?;
            layouts.staged_primary =
                Some(shape.table(primary_cap.max(1), BITZ_FRONT..=BITZ_FRONT)?);
            layouts.staged_secondary = secondary_cap
                .map(|cap| shape.table(cap.max(1), BITZ_FRONT..=BITZ_FRONT))
                .transpose()?;
            let m = if geometry.layout.has_m_blocks() && bytecode_rows > 0 {
                let trace_rows = 1usize.checked_shl(shape.log_t()).ok_or(BitzError::Shape)?;
                let tile_words =
                    MScatterPlan::required_tile_words(trace_rows).ok_or(BitzError::Shape)?;
                Some(ResidentMPackScratch {
                    class_table: shape.table(bytecode_rows, BITZ_FRONT..=BITZ_FRONT)?,
                    max_bytecode_rows: bytecode_rows,
                    tiles: shape.table(tile_words.max(1), BITZ_FRONT..=BITZ_FRONT)?,
                    tile_words,
                    status: shape.table(M_STATUS_WORDS, BITZ_FRONT..=BITZ_FRONT)?,
                })
            } else {
                None
            };
            let x_live: u64 = geometry
                .layout
                .bigint_blocks()
                .try_fold(0u64, |acc, (_, b)| acc.checked_add(b.records))
                .ok_or(BitzError::Shape)?;
            let x = if x_live > 0 {
                let live_usize = usize::try_from(x_live).map_err(|_| BitzError::Shape)?;
                let events_words = live_usize
                    .checked_mul(X_EVENT_WORDS)
                    .ok_or(BitzError::Shape)?;
                let port_side_words = live_usize
                    .checked_mul(X_PORT_SIDE_WORDS)
                    .ok_or(BitzError::Shape)?;
                let tile_words =
                    XIngressPlan::required_tile_words(x_live).map_err(|_| BitzError::Shape)?;
                Some(ResidentXPackScratch {
                    events: shape.table(events_words.max(1), BITZ_FRONT..=BITZ_FRONT)?,
                    events_words,
                    port_side: shape.table(port_side_words.max(1), BITZ_FRONT..=BITZ_FRONT)?,
                    port_side_words,
                    tile_counts: shape.table(tile_words.max(1), BITZ_FRONT..=BITZ_FRONT)?,
                    tile_words,
                })
            } else {
                None
            };
            layouts.pack_scratch = Some(ResidentPackScratch { m, x });
        }
        Ok(layouts)
    }

    pub(in crate::backend) fn fault_slot(&self) -> Option<TableId<F128>> {
        self.fault_slot
    }

    pub(in crate::backend) fn staged_payload_slots(
        &self,
    ) -> (Option<TableId<F128>>, Option<TableId<F128>>) {
        (self.staged_primary, self.staged_secondary)
    }

    pub(in crate::backend) fn resident_pack_scratch(&self) -> Option<&ResidentPackScratch> {
        self.pack_scratch.as_ref()
    }

    pub(in crate::backend) fn arithmetic(
        shape: &mut Shape,
        integer: &IntegerLayout,
        plan: &BitzPlan,
        source: Option<&AuxSource>,
        sparse: Vec<SparseLayout>,
        placed: bool,
    ) -> Result<Self, BitzError> {
        let levels = &plan.schedule.levels;
        let (catalogue, split_pieces) = if placed {
            let (windows, pieces) = split_catalogue(integer, plan).map_err(device_error)?;
            if pieces == 0
                || windows.is_empty()
                || plan.guards != (integer.equation_slots() > 1)
                || plan.schedule.sites.joint != integer.outer_draw_loss() as u64
            {
                return Err(BitzError::Shape);
            }
            (
                Some((
                    shape.table(
                        windows.len().checked_mul(5).ok_or(BitzError::Shape)?,
                        BITZ_FRONT..=BITZ_FRONT,
                    )?,
                    windows,
                )),
                pieces,
            )
        } else {
            (None, 0)
        };
        let piop = if placed {
            // RecordMetadata builds symbolic coefficient jobs. Only shape and recipe
            // words enter the layout. The device transcript supplies the actual q.
            let sizing_q = match plan.schedule.prime {
                PrimeSource::Fixed { q0, .. } => q0,
                PrimeSource::Sampled { low, .. } => low | 1,
            };
            Modulus::new(sizing_q)
                .map_err(device_error)?
                .with_proof_prime(|fq| {
                    let metadata = RecordMetadata::new(&fq, integer).map_err(device_error)?;
                    BitzPiopLayout::declare_placed(shape, &metadata, split_pieces)
                        .map_err(device_error)
                })?
        } else {
            BitzPiopLayout::declare(shape, integer).map_err(device_error)?
        };
        let partials = PartialLayout::declare(shape, levels)?;
        let tree = if placed {
            Forests::Placed(Box::new(
                PlacedForestLayout::declare(shape, integer, levels, BITZ_FRONT)
                    .map_err(BitzError::Device)?,
            ))
        } else {
            let control = TreeLayout::declare(shape, levels)?;
            #[cfg(not(feature = "cuda"))]
            drop(control);
            Forests::Control(
                #[cfg(feature = "cuda")]
                Box::new(control),
            )
        };
        let guard = shape.table(GRIND_FIELDS, 0..=u32::MAX)?;
        let auxiliary = source
            .map(|source| {
                let reduction = if placed {
                    FoldedReduction::declare_resident(shape, source, levels)
                } else {
                    FoldedReduction::declare(shape, source, levels)
                }
                .map_err(device_error)?;
                let whir = shape.declare_auxiliary_whir(source).map_err(device_error)?;
                Ok::<_, BitzError>(Auxiliary {
                    source: source.clone(),
                    reduction,
                    whir,
                })
            })
            .transpose()?;
        Ok(Self {
            integer: integer.clone(),
            plan: plan.clone(),
            sparse,
            piop,
            partials,
            tree,
            auxiliary,
            guard,
            #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
            writer: placed
                .then(|| WriterLayout::declare(shape, integer, plan, split_pieces))
                .transpose()?,
            catalogue,
            fault_slot: None,
            staged_primary: None,
            staged_secondary: None,
            pack_scratch: None,
        })
    }
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
mod tests {
    use super::*;
    use crate::bitz::compact::folded::tests::{layout_for, B, SOURCE};
    use binary_jolt_verifier::bitz::piop::RecordCounts;
    use binary_jolt_verifier::bitz::plan::plan_bigint_records;

    struct Oracle {
        primary: u64,
        proof: Option<ProofContext>,
        completed: Option<(ProofContext, CompactSource)>,
        templates: [Vec<u64>; 5],
    }

    impl ArithmeticReplay<()> for Oracle {
        fn scatter(
            &mut self,
            payloads: (PayloadWriter<'_>, Option<PayloadWriter<'_>>),
            templates: &[Vec<F128>; 5],
            _catalogue: (PayloadWriter<'_>, &[[u64; 10]]),
            jobs: usize,
        ) -> Result<(), BitzError> {
            if payloads.1.is_some() {
                return Err(BitzError::ScheduleReceipt);
            }
            self.primary = payloads.0.address();
            for (src, words) in templates.iter().zip(&mut self.templates) {
                words.extend(
                    src.iter()
                        .flat_map(|v| [v.to_raw() as u64, (v.to_raw() >> 64) as u64]),
                );
            }
            assert_eq!(
                writer_fixture(Some((&mut self.templates, jobs)))?,
                [3, 0, 0, 0]
            );
            let fields = vec![F128::default(); payloads.0.capacity()];
            payloads.0.write_payload(
                self.proof.as_ref().ok_or(BitzError::ScheduleReceipt)?,
                SOURCE,
                &fields,
            )?;
            Ok(())
        }

        fn bind(
            &mut self,
            _plan: &BitzPlan,
            (records, view): (RecordTables<'_>, BitzBitViewArgs),
            native: Option<&PlacedRows>,
            _banks: &PlacedBanks,
            workspace: ArithmeticWorkspace<'_>,
        ) -> Result<(), BitzError> {
            assert!(native.is_none());
            let jobs = workspace.recipe.1;
            let [_, equations, terms, _, recipe] = &self.templates;
            let digits = &recipe[4 * jobs..];
            Modulus::new((1u128 << 107) - 1)
                .map_err(device_error)?
                .with_proof_prime(|fq| {
                    for job in recipe[..4 * jobs].as_chunks::<4>().0 {
                        let mut expected = fq.zero();
                        for pair in digits[job[2] as usize..]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .take(job[3] as usize)
                        {
                            let mut term =
                                fq.reduce_u128(u128::from((pair[0] as i64).unsigned_abs()));
                            for _ in 0..pair[1] {
                                term = fq.add(term, term);
                            }
                            expected = if (pair[0] as i64) < 0 {
                                fq.sub(expected, term)
                            } else {
                                fq.add(expected, term)
                            };
                        }
                        let table = if job[1] & 1 == 1 { equations } else { terms };
                        let index = job[0] as usize;
                        let value = u128::from(table[index]) | (u128::from(table[index + 1]) << 64);
                        if job[1] & 2 != 0 {
                            expected = fq.mul(expected, fq.radix());
                        }
                        assert_eq!(value, fq.to_canonical(fq.mul(expected, fq.radix())));
                    }
                });
            assert_eq!(view.p[0], self.primary);
            assert_eq!(view.p[3], 0);
            assert_eq!(records.primary()[0].device().addr() as u64, self.primary);

            let (proof, source) = self.completed.take().ok_or(BitzError::ScheduleReceipt)?;
            if !proof.same_context(&workspace.fq.ctx) || source != SOURCE {
                return Err(BitzError::ScheduleReceipt);
            }
            Ok(())
        }
    }

    // keep: (e) only this proof’s completed X scatter may publish arithmetic results.
    #[test]
    fn borrowed_x_only_dispatch_requires_current_scatter() -> Result<(), Box<dyn Error>> {
        let plan =
            plan_bigint_records(&RecordCounts::default(), &B, 16)?.ok_or(BitzError::Shape)?;
        let integer = layout_for(&B, 0);
        let aux = AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref())?;
        let mut shape = Shape::new(16, 1, Vec::new());
        let layout =
            BitzLayouts::arithmetic(&mut shape, &integer, &plan, aux.as_ref(), Vec::new(), true)?;
        let ctx = ProofContext::backed(&shape)?;
        let run = |source, proof: Option<&ProofContext>, completed| {
            layout.submit_placed(
                &ctx,
                Some(BorrowedArithmetic {
                    source,
                    native: None,
                    writer: &mut Oracle {
                        primary: 0,
                        templates: Default::default(),
                        proof: proof.cloned(),
                        completed,
                    },
                }),
            )
        };
        let stale = CompactSource {
            epoch: SOURCE.epoch + 1,
            ..SOURCE
        };
        let other = ProofContext::unsubmitted(&shape)?;
        let completed = || Some((ctx.clone(), SOURCE));
        assert!(run(stale, Some(&ctx), Some((ctx.clone(), stale))).is_err());
        assert!(run(SOURCE, None, completed()).is_err());
        assert!(run(SOURCE, Some(&other), completed()).is_err());
        assert!(run(SOURCE, Some(&ctx), Some((other, SOURCE))).is_err());
        assert!(run(SOURCE, Some(&ctx), None).is_err());
        assert!(run(SOURCE, Some(&ctx), Some((ctx.clone(), stale))).is_err());
        run(SOURCE, Some(&ctx), completed())?;
        Ok(())
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    unsafe_code,
    reason = "the synchronous writer oracle runs the X1 and X2 device helpers on host storage"
)]
fn writer_fixture(descriptors: Option<(&mut [Vec<u64>; 5], usize)>) -> Result<[u64; 4], BitzError> {
    use super::ResidentFault;
    use binary_jolt_verifier::bitz::plan::FqSites;
    use binary_jolt_verifier::grinding::GrindBits;
    unsafe extern "C" {
        fn binary_jolt_bitz_writer_host(
            equations: *mut u64,
            terms: *mut u64,
            recipe: *const u64,
            lengths: *const [u64; 4],
            output: *mut [u64; 7],
        ) -> u32;
    }
    let mut output = [0u64; 7];
    let mut lengths = [0u64; 4];
    let (eq, terms, recipe, extent) = if let Some(([_, e, t, _, r], jobs)) = descriptors {
        lengths.copy_from_slice(&[e.len() as u64, t.len() as u64, r.len() as u64, jobs as u64]);
        (
            e.as_mut_ptr(),
            t.as_mut_ptr(),
            r.as_ptr(),
            &raw const lengths,
        )
    } else {
        (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    // SAFETY: distinct vectors supply all three exact word lengths. Null selects the
    // built-in recipe. The call writes two partials, two grind counters and the latched refusal.
    let status =
        unsafe { binary_jolt_bitz_writer_host(eq, terms, recipe, extent, &raw mut output) };
    let q = (1u128 << 107) - 1;
    let prime = PrimeSource::Sampled {
        r_max: 21,
        eighths: 4,
        low: 1 << 106,
        high: 1 << 107,
        projection_grind: 1,
    };
    let expected = prime
        .fq_grind(FqSites::for_geometry(1, 9, true), q)
        .map_err(device_error)?;
    let end = GrindBits::new(u32::from(expected.joint))
        .ok_or(BitzError::Shape)?
        .nonce_bound();
    if status != 0 || output[..6] != [3, 0, 0, 0, u64::from(expected.joint), end] {
        return Err(BitzError::ScheduleReceipt);
    }
    assert!(matches!(
        super::resident_fault(output[6] as u32),
        BitzError::Resident(ResidentFault::BadPlan)
    ));
    Ok([output[0], output[1], output[2], output[3]])
}

// keep: (d) Actual producer partials must preserve WHIR root, reduction and opening bytes at each transcript boundary.
#[cfg(all(test, feature = "test-utils"))]
#[cfg_attr(
    feature = "cuda",
    ignore = "device suite: run the resident WHIR check on sm_120"
)]
#[test]
fn resident_partial_whir_bytes() -> Result<(), Box<dyn Error>> {
    use binary_jolt_arith::LOG_SHEET_COLUMNS;
    use binary_jolt_prover::bitz::auxiliary;
    use binary_jolt_prover::stages::hosted::prove_standalone;
    use binary_jolt_verifier::bitz::exponent::claims::TensorTerm;
    use binary_jolt_verifier::bitz::leaves::AuxiliaryEndpoint;
    use binary_jolt_verifier::bitz::plan::{AuxRoot, Levels};
    use binary_jolt_verifier::stages::{
        hosted::HostSchedule, reduce::cycles::columns::ColumnsClaim,
    };
    use binary_jolt_verifier::transcript::recorded_fixture;
    use std::sync::Arc;

    let levels = Levels::try_from((9, vec![8, 8]))?;
    let root = AuxRoot::at_rate(&levels, 3)?;
    let source = AuxSource::new(&levels, root.as_ref())?.ok_or(BitzError::Shape)?;
    let mut expected = vec![[0; 4]; 1 << source.geometry().log_rows];
    expected[0][0] = 3;
    let partial = writer_fixture(None)?;
    assert_eq!(partial, expected[0]);
    #[cfg(not(feature = "cuda"))]
    let rows: Arc<[[u64; 4]]> = {
        let mut rows = vec![[0; 4]; expected.len()];
        rows[0] = partial;
        rows.into()
    };
    let term = TensorTerm {
        table: 1,
        rows: (0..128).map(|i| F128::from_raw(i + 5)).collect(),
        columns: vec![F128::from_raw(11)],
    };
    let claims = [AuxiliaryEndpoint {
        value: (term.rows[0] + term.rows[1]) * F128::from_raw(10),
        terms: vec![term],
    }];
    let mut cpu = recorded_fixture(b"x2-auxiliary");
    let mut resident = recorded_fixture(b"x2-auxiliary");
    let (expected_root, committed) =
        auxiliary::commit(source.clone(), Arc::from(expected), &mut cpu)?;
    #[cfg(not(feature = "cuda"))]
    let (actual_root, state) = {
        use binary_jolt_pcs::commit::commit_with_parameters;
        use binary_jolt_verifier::commitment::BitsWire;
        let (root, state) = commit_with_parameters(
            source.geometry(),
            source.parameters(),
            AuxSource::OPENING,
            &rows,
            &mut resident,
        )?;
        let mut wire = Vec::new();
        root.write(&mut wire);
        (wire, state)
    };
    #[cfg(feature = "cuda")]
    let (actual_root, state, reduction, ctx) = {
        use crate::device::Device;
        use binary_jolt_verifier::bitz::exponent::PublicInput;
        use binary_jolt_verifier::bitz::tensor::CoefficientTensor;
        let mut shape = Shape::new(16, 1, vec![]);
        let slot = shape.declare_auxiliary_whir(&source)?;
        let reduction = FoldedReduction::declare(&mut shape, &source, &levels)?;
        let partials = PartialLayout::declare(&mut shape, &levels)?;
        let payload = shape.table(1, BITZ_FRONT..=BITZ_FRONT)?;
        let class = shape.table(5, BITZ_FRONT..=BITZ_FRONT)?;
        let rectangle = shape.table(3, BITZ_FRONT..=BITZ_FRONT)?;
        let device = Device::new(0, &shape)?;
        let ctx = device.begin()?;
        let rows = slot.reserve(&ctx)?;
        ctx.write_host(rows.table(), &vec![[u64::MAX; 4]; rows.table().len()])?;
        // One wide 64-bit record with just bit 1 set, weighted by 3.
        let slab = DeviceTable::from_host(&ctx, payload, &[F128::from_raw(2)])?;
        let classes = DeviceTable::from_host(&ctx, class, &[0, 1, 64, 0, 0].map(F128::from_raw))?;
        let runs =
            DeviceTable::from_host(&ctx, rectangle, &[0, 6 | (6 << 64), 0].map(F128::from_raw))?;
        let inputs = [&slab, &classes, &runs];
        let [bits, descriptors, rectangles] = inputs.map(|t| t.device().addr() as u64);
        let view = BitzBitViewArgs {
            p: [bits, descriptors, rectangles, 0],
            rectangles: 1,
            bit_offset: 0,
            compact: 1,
        };
        let terminal = Modulus::new((1u128 << 107) - 1)?.with_proof_prime(|prime| {
            let mut factors = vec![[prime.one(), prime.zero()]; 9];
            let target = prime.from_u64(3);
            factors[0] = [prime.sub(prime.one(), target), target];
            let input = PublicInput {
                prime,
                tensor: &CoefficientTensor::new(factors),
                target,
                levels: &levels,
            };
            partials.compute(&ctx, &input, view, &inputs, Some((&source, &rows)))
        })?;
        assert_eq!(terminal, [3]);
        let (root, state) = execution::commit(&source, rows, &mut resident, None)?;
        (root, state, reduction, ctx)
    };
    assert_eq!(actual_root, expected_root);
    assert_eq!(cpu.events(), resident.events());
    let reference = committed.member(&claims, &mut cpu)?;
    #[cfg(not(feature = "cuda"))]
    let member = auxiliary::member_for_rows(&source, rows, &claims, &mut resident)?;
    #[cfg(feature = "cuda")]
    let member = {
        use jolt_transcript::FieldTranscript;
        let original = state.oracle.rows();
        let (values, prepared) =
            reduction.evaluate_splits(&ctx, original, &source, &[&claims[0].terms[0]])?;
        assert_eq!(values, [claims[0].value]);
        let gamma: Vec<F128> = resident.challenge_vector(1)?;
        reduction.member(
            original,
            &source,
            &claims,
            &gamma,
            gamma[0] * claims[0].value,
            Some(prepared),
        )?
    };
    let schedule = HostSchedule::standalone(&[reference.degrees()])?;
    let (left, mut lo) = prove_standalone(vec![reference], schedule.into_schedule(), &mut cpu)?;
    let schedule = HostSchedule::standalone(&[member.degrees()])?;
    let (right, mut ro) = prove_standalone(vec![member], schedule.into_schedule(), &mut resident)?;
    assert_eq!(left.proof, right.proof);
    let a = lo.pop().ok_or(BitzError::Shape)?;
    let b = ro.pop().ok_or(BitzError::Shape)?;
    assert_eq!(a.point, b.point);
    assert_eq!(a.output_claims, b.output_claims);
    assert_eq!(cpu.events(), resident.events());
    let (column, row) = a.point.split_at(LOG_SHEET_COLUMNS);
    let claim = ColumnsClaim::new(
        column.to_vec(),
        row.to_vec(),
        a.output_claims.try_into().map_err(|_| BitzError::Shape)?,
    );
    let expected = auxiliary::open(committed.into_pending(claim.clone()), &mut cpu)?;
    let actual = auxiliary::open_with(&mut resident, |t| {
        #[cfg(not(feature = "cuda"))]
        {
            binary_jolt_pcs::open::open(state, &claim.opening(), t)
        }
        #[cfg(feature = "cuda")]
        {
            state.oracle.open(&claim.opening(), t)
        }
    })?;
    assert_ne!(actual, [] as [u8; 0]);
    assert_eq!(actual, expected);
    assert_eq!(cpu.events(), resident.events());
    Ok(())
}
