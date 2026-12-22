//! Routers adapters for the packed RV64I kernels.

mod advice;
pub(crate) mod attached;
mod cycle;
pub(crate) mod links;
use attached::{AttachedReads, RegisterCycleTerms};
mod exit;
mod fold;
mod lane;
mod shapes;

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::Layout;
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::router::claims::claims_pass;
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_kernels::router::cycle::RouterCycleRecipe;
use binary_jolt_kernels::router::cycle::RoutersCycleCore;
use binary_jolt_kernels::router::cycle::{CycleSupport, RouterCycleMember};
use binary_jolt_kernels::router::lift::RetainedWordLifts;
use binary_jolt_kernels::router::shape::{BitEntry, RouterError, RouterShape, WordSource};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::source::ValidatedTrace;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::ids::RouterCycleDerived;
use binary_jolt_verifier::ids::{DerivedId, Router};
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::public::routes::{
    source_list, variant_count_weights, Factor, SourceWord,
};
use binary_jolt_verifier::stages::router::cycles::{
    RouterCycleBranch, RouterCycleBranchOutputClaims, RouterCycleCompare,
    RouterCycleCompareOutputClaims, RouterCycleMemory, RouterCycleMemoryOutputClaims,
    RouterCycleShift, RouterCycleShiftOutputClaims, RouterCycleVariant,
    RouterCycleVariantInputClaims, RouterCycleVariantOutputClaims,
};
pub use cycle::{
    RouterCycleBranchPrepare, RouterCycleComparePrepare, RouterCycleMemoryPrepare,
    RouterCycleShiftPrepare, RouterCycleVariantPrepare,
};
pub(crate) use exit::add_exit_fold;
use exit::exit_flags;
use jolt_field::{Zero, F128};
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_kernels::{
    BoxedSumcheckGroup, KernelError, LifecycleViolation, PrepareKernelWithPlane, ProverInputs,
    SumcheckGroup, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_protocol_traits::claims::NoChallenges;
use jolt_sumcheck::{
    GroupMemberInput, GroupedRounds, ProveRounds, RoundGroupKey, RoundGroupMember, SumcheckError,
};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
pub use lane::RouterShortLanePrepare;
pub use shapes::router_shapes;
use shapes::word_slot;
use std::iter::Zip;
use std::marker::PhantomData;
use std::slice::Iter;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

/// The first selected adapter's preparation builds the group; the first take
/// hook moves its owner into the batch, after which the state holds nothing
/// and a further preparation is a lifecycle error rather than a rebuild.
#[derive(Default)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(crate) enum CycleState<D: DigitWord> {
    #[default]
    Unprepared,
    Registered(#[cfg_attr(feature = "allocative", allocative(skip))] Box<RegisterCycleTerms>),
    Prepared(Box<PreparedCycle<D>>),
    Taken,
}

/// The built group and the member descriptors its adapters have not taken.
/// `r_1` and the group's source point key every later preparation.
#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
pub(crate) struct PreparedCycle<D: DigitWord> {
    group: RouterRoundGroup<D>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    members: Vec<Option<RouterCycleMember>>,
    r_1: Vec<F128>,
}

/// The selected cycle adapters' round-group owner: the core, the extraction
/// its finish runs, and the completion the adapters read. The first take hook
/// transfers it out of the session; its retirement publishes the residue.
#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
struct RouterRoundGroup<D: DigitWord> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    core: CycleCore<D>,
    /// The source point of the lifts.
    x: Vec<F128>,
    /// The cycle challenges the owner has bound; the finish moves them, with
    /// the last, into the point of the row weights.
    cycle_point: Vec<F128>,
    /// The `ADVICE` rows, whose row weights at the cycle point sum to `Advice(r_3)`.
    advice_rows: Vec<usize>,
    straddle: StraddleCounts,
    extraction: RouterExtraction,
    terminal: Arc<OnceLock<RouterFinished>>,
}

/// The group's sums and extraction: the CPU core over the CPU lift, or, on the
/// router route, the device member under the weighted group engine.
enum CycleCore<D: DigitWord> {
    Host(Box<HostCycle<D>>),
}

/// The CPU core and the inputs its finish's extraction consumes.
struct HostCycle<D: DigitWord> {
    core: RoutersCycleCore,
    lifts: Option<HostLifts<D>>,
}

/// What the CPU extraction reads: the retained word lifts, over the trace and
/// its scatter plan.
struct HostLifts<D: DigitWord> {
    trace: Arc<ValidatedTrace<TraceView<D>>>,
    lifts: RetainedWordLifts,
    plan: Arc<ScatterPlan<TraceView<D>>>,
    attached: Option<AttachedReads>,
    straddle_load: bool,
}

/// The trace words whose claims the finish extracts before the optional Inc.
const EXTRACTED_WORDS: [usize; 5] = [
    TraceLayout::rs1_value(),
    TraceLayout::rs2_value(),
    TraceLayout::rd_pre_value(),
    TraceLayout::ram_read_value(),
    TraceLayout::next_pc(),
];

fn host_extracted_words(straddle_load: bool) -> Vec<usize> {
    EXTRACTED_WORDS
        .into_iter()
        .chain(straddle_load.then_some(TraceLayout::inc_word()))
        .collect()
}

/// A failed finish leaves `Failed`, which also holds the place of the inputs
/// while the finish consumes them.
#[cfg_attr(feature = "allocative", derive(Allocative))]
enum RouterExtraction {
    Active(VariantTerms),
    Finished { residue: RouterResidue },
    Failed,
}

/// An extraction's claims and tables at the bound cycle point: the
/// [`EXTRACTED_WORDS`] claims, every bytecode word's claim and where the Inc
/// lift and the row weights are.
struct Extracted {
    trace_words: Vec<(usize, F128)>,
    bytecode_words: Vec<F128>,
    tables: ExtractedTables,
}

/// The Inc lift and the row weights: read on the host, or retained by the
/// device member for its bridges.
enum ExtractedTables {
    Host {
        inc: Vec<F128>,
        row_weights: Vec<F128>,
    },
}

/// The extraction completion: word claims at the cycle point and the variant
/// metadata. Source and selector claims come from each adapter's descriptor.
#[cfg_attr(feature = "allocative", derive(Allocative))]
struct RouterFinished {
    trace_words: Vec<(usize, F128)>,
    bytecode_words: Vec<F128>,
    advice: F128,
    straddle_counts: [Option<F128>; 2],
    variant_terms: VariantTerms,
}

/// What the group's retirement installs in the proof state: the host tables,
/// or the points of the device member's retained ones, which resolve only
/// once the stage commits the member.
#[cfg_attr(feature = "allocative", derive(Allocative))]
enum RouterResidue {
    Host {
        r_bit: Vec<F128>,
        inc: Vec<F128>,
        cycle_point: Vec<F128>,
        router_weights: Vec<F128>,
    },
}

/// Prover-local faults of the router extraction and its adapters.
#[derive(Debug, Error)]
enum RouterAdapterError {
    #[error("router extraction has not completed")]
    Unfinished,
    #[error("router extraction lost the Inc lift")]
    MissingIncLift,
    #[error("router source point has {actual} coordinates, fewer than the bit point")]
    BitPointLength { actual: usize },
    #[error("router word claim {word:?} is absent")]
    MissingWord { word: SourceWord },
    #[error("router trace word claim {word} is absent")]
    MissingTraceWord { word: usize },
    #[error("router has {actual} factor claims, expected {expected}")]
    FactorCount { expected: usize, actual: usize },
    #[error("router factor claim {factor:?} is absent")]
    MissingFactor { factor: Factor },
}

impl From<RouterAdapterError> for SumcheckError<F128> {
    fn from(error: RouterAdapterError) -> Self {
        Self::backend(error)
    }
}

impl From<RouterAdapterError> for SumcheckKernelError<F128> {
    fn from(error: RouterAdapterError) -> Self {
        Self::backend(error)
    }
}

fn check_inc_lift(lifts: &RetainedWordLifts) -> Result<(), KernelError<F128>> {
    if !lifts.word_indices().contains(&TraceLayout::inc_word()) {
        return Err(KernelError::InvariantViolation {
            reason: "router lifts do not retain Inc",
        });
    }
    Ok(())
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct VariantWordTerm {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    word: SourceWord,
    slot: usize,
    coefficient: F128,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct VariantTerms {
    words: Vec<VariantWordTerm>,
    one: F128,
    count_weights: [F128; 2],
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct StraddleCounts {
    columns: Arc<[CycleSupport; 2]>,
    present: [bool; 2],
}

impl StraddleCounts {
    fn at(&self, point: &[F128]) -> Result<[Option<F128>; 2], SumcheckError<F128>> {
        let domain = 1 << point.len();
        let evaluate = |column: &CycleSupport, present: bool| -> Result<_, SumcheckError<F128>> {
            present
                .then(|| {
                    column
                        .entries_in(0..domain)
                        .try_fold(F128::zero(), |sum, (cycle, count)| {
                            Ok(sum
                                + eq_index(point, cycle).map_err(SumcheckError::backend)? * count)
                        })
                })
                .transpose()
        };
        let [load, store] = self.columns.as_ref();
        let [has_load, has_store] = self.present;
        Ok([evaluate(load, has_load)?, evaluate(store, has_store)?])
    }
}
impl VariantTerms {
    fn new(shape: &RouterShape, layout: &Layout, x: &[F128]) -> Result<Self, KernelError<F128>> {
        if x.len() != shape.slots() {
            return Err(BinaryJoltKernelError::from(RouterError::PointLength {
                expected: shape.slots(),
                actual: x.len(),
            })
            .into());
        }
        let word_point: Vec<_> = shape.word_slots().iter().map(|&slot| x[slot]).collect();
        let word_weights = eq_table(&word_point, None);
        let bit_weights = eq_table(&x[..u64::BITS.ilog2() as usize], None);
        let list = source_list(Router::Variant, layout, false);
        let words = list
            .words
            .iter()
            // `Inc` is committed: its slot stays inside the `VariantBits` opening.
            .filter(|word| **word != SourceWord::Inc)
            .map(|&word| {
                let slot = list.word_index(word);
                let coefficient = slot.and_then(|slot| word_weights.get(slot));
                match (slot, coefficient) {
                    (Some(slot), Some(&coefficient)) => Ok(VariantWordTerm {
                        word,
                        slot,
                        coefficient,
                    }),
                    _ => Err(KernelError::InvariantViolation {
                        reason: "Variant source word outside the word table",
                    }),
                }
            })
            .collect::<Result<_, _>>()?;
        let mut one = F128::from_raw(0);
        for (slot, word) in shape.sources().iter().enumerate() {
            if let WordSource::Bits(entries) = word {
                for (bit, entry) in entries.iter().enumerate() {
                    if *entry == BitEntry::One {
                        one += word_weights[slot] * bit_weights[bit];
                    }
                }
            }
        }
        let count_weights = variant_count_weights(x).map_err(KernelError::backend)?;
        Ok(Self {
            words,
            one,
            count_weights,
        })
    }
}

type FactorValues<'a> = Zip<Iter<'static, Factor>, Iter<'a, F128>>;

impl<D: DigitWord> PreparedCycle<D> {
    fn new(
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        r_1: &[F128],
        x: &[F128],
        terms: Option<RegisterCycleTerms>,
    ) -> Result<Self, KernelError<F128>> {
        let layout = witness.layout;
        let shapes = session.router_shapes();
        let variant_shape =
            shapes
                .get(Router::Variant.index())
                .ok_or(KernelError::InvariantViolation {
                    reason: "Variant shape is absent",
                })?;
        let trace = session.prepare_source()?;
        let plan = session.source.plan()?;
        let variant_terms = VariantTerms::new(variant_shape, layout, x)?;
        let links = session.links.attached.take();
        let lifted = attached::lift(terms, links, &trace, (&shapes, x), r_1.len())?;
        check_inc_lift(&lifted.words)?;
        let straddle = StraddleCounts {
            columns: Arc::clone(&session.straddle_counts),
            present: session.straddle_present,
        };
        let source = lifted
            .source
            .with_sparse_sources(
                Router::Variant.index(),
                Arc::clone(&straddle.columns),
                variant_terms.count_weights,
            )
            .map_err(BinaryJoltKernelError::from)?;
        let core = RoutersCycleCore::new_deferred(
            session.source.take_selector_group()?,
            &shapes,
            r_1,
            x,
            source,
        )
        .map_err(BinaryJoltKernelError::from)?;
        let core = match lifted.terms {
            Some(terms) => core
                .with_attachments(terms)
                .map_err(BinaryJoltKernelError::from)?,
            None => core,
        };
        // The Branch selector with expansion rows, `Branch·ShouldBranch + Exit`, adds the
        // fetched row's `Exit` flag to the Branch factor product.
        let core = if layout.configuration().ap() {
            core.with_additive(Router::Branch.index(), exit_flags(session, witness)?)
                .map_err(BinaryJoltKernelError::from)?
        } else {
            core
        };
        let lifts = HostLifts {
            trace,
            lifts: lifted.words,
            plan,
            attached: lifted.reads,
            straddle_load: straddle.present[0],
        };
        Ok(Self::assemble(
            CycleCore::Host(Box::new(HostCycle {
                core,
                lifts: Some(lifts),
            })),
            variant_terms,
            straddle,
            witness,
            r_1,
            x,
        ))
    }

    fn assemble(
        core: CycleCore<D>,
        variant_terms: VariantTerms,
        straddle: StraddleCounts,
        witness: BinaryWitnessView<'_>,
        r_1: &[F128],
        x: &[F128],
    ) -> Self {
        let advice_rows = advice::advice_rows(witness);
        Self {
            members: core.members().into_iter().map(Some).collect(),
            group: RouterRoundGroup {
                core,
                x: x.to_vec(),
                cycle_point: Vec::with_capacity(r_1.len()),
                advice_rows,
                straddle,
                extraction: RouterExtraction::Active(variant_terms),
                terminal: Arc::new(OnceLock::new()),
            },
            r_1: r_1.to_vec(),
        }
    }

    fn take(
        &mut self,
        router: Router,
        r_1: &[F128],
        x: &[F128],
    ) -> Result<(RouterCycleMember, Arc<OnceLock<RouterFinished>>), KernelError<F128>> {
        if self.r_1 != r_1 || self.group.x != x {
            return Err(KernelError::Lifecycle {
                resource: "router cycle group",
                violation: LifecycleViolation::PointMismatch,
            });
        }
        let member = self
            .members
            .get_mut(router.index())
            .ok_or(KernelError::InvariantViolation {
                reason: "router member slot is absent",
            })?
            .take()
            .ok_or(KernelError::Lifecycle {
                resource: "router member",
                violation: LifecycleViolation::AlreadyTaken,
            })?;
        Ok((member, Arc::clone(&self.group.terminal)))
    }
}

#[cfg(all(test, feature = "test-utils"))]
impl<D: DigitWord> PreparedCycle<D> {
    /// Configures the prepared group in place, as the batch configures the
    /// group it takes, and returns the recipe the core selected.
    pub(crate) fn configure(
        &mut self,
        members: &[GroupMemberInput<F128>],
    ) -> Result<RouterCycleRecipe, SumcheckError<F128>> {
        self.group.configure(members)?;
        let error = match &self.group.core {
            CycleCore::Host(host) => match host.core.configured_recipe() {
                Ok(recipe) => return Ok(recipe),
                Err(error) => error,
            },
        };
        Err(BinaryJoltKernelError::from(error).into())
    }
}

impl<D: DigitWord> BinaryProofState<D> {
    /// Takes `router`'s descriptor and a handle on the extraction completion,
    /// building the group on the proof's first preparation; this lazy build is
    /// canonical. A taken group is never rebuilt.
    fn take_cycle_member(
        &mut self,
        witness: BinaryWitnessView<'_>,
        router: Router,
        r_1: &[F128],
        x: &[F128],
    ) -> Result<(RouterCycleMember, Arc<OnceLock<RouterFinished>>), KernelError<F128>> {
        let mut prepared = match std::mem::take(&mut self.cycle) {
            CycleState::Prepared(prepared) => prepared,
            CycleState::Taken => {
                self.cycle = CycleState::Taken;
                return Err(KernelError::Lifecycle {
                    resource: "router cycle group",
                    violation: LifecycleViolation::AlreadyTaken,
                });
            }
            CycleState::Unprepared => Box::new(PreparedCycle::new(self, witness, r_1, x, None)?),
            CycleState::Registered(terms) => {
                Box::new(PreparedCycle::new(self, witness, r_1, x, Some(*terms))?)
            }
        };
        let taken = prepared.take(router, r_1, x);
        self.cycle = CycleState::Prepared(prepared);
        taken
    }

    /// Moves the prepared group out as the batch's round group. A taken state
    /// means a sibling's hook already transferred it; an unprepared state stays
    /// unprepared.
    pub(crate) fn take_cycle_group(
        &mut self,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        match std::mem::replace(&mut self.cycle, CycleState::Taken) {
            CycleState::Prepared(prepared) => Ok(Some(Box::new(prepared.group))),
            CycleState::Taken => Ok(None),
            state => {
                self.cycle = state;
                Err(KernelError::Lifecycle {
                    resource: "router cycle group",
                    violation: LifecycleViolation::Unwritten,
                })
            }
        }
    }
}

impl<D: DigitWord> CycleCore<D> {
    fn members(&self) -> Vec<RouterCycleMember> {
        match self {
            Self::Host(host) => host.core.members(),
        }
    }

    fn key(&self) -> &RoundGroupKey {
        match self {
            Self::Host(host) => host.core.key(),
        }
    }

    fn configure(&mut self, members: &[GroupMemberInput<F128>]) -> Result<(), SumcheckError<F128>> {
        match self {
            Self::Host(host) => host.core.configure(members),
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match self {
            Self::Host(host) => host.core.prove_round(bind, round, previous_claim),
        }
    }

    /// Binds the last challenge; a refusal leaves the extraction's inputs held.
    fn finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match self {
            Self::Host(host) => host.core.finish_rounds(bind),
        }
    }

    /// The finished group's claims and tables at `cycle_point`, taken once.
    fn extract(&mut self, cycle_point: &[F128]) -> Result<Extracted, SumcheckError<F128>> {
        match self {
            Self::Host(host) => host
                .lifts
                .take()
                .ok_or(RouterAdapterError::Unfinished)?
                .extract(cycle_point),
        }
    }

    fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        match self {
            Self::Host(host) => host.core.final_native_claim(slot),
        }
    }
}

impl Extracted {
    /// The completion and the residue at the cycle point; the Inc lift's bit
    /// point is the source point's first six coordinates.
    fn publish(
        self,
        x: &[F128],
        cycle_point: Vec<F128>,
        advice: F128,
        straddle_counts: [Option<F128>; 2],
        variant_terms: VariantTerms,
    ) -> Result<(RouterFinished, RouterResidue), SumcheckError<F128>> {
        let r_bit = x
            .get(..u64::BITS.ilog2() as usize)
            .ok_or(RouterAdapterError::BitPointLength { actual: x.len() })?
            .to_vec();
        let residue = match self.tables {
            ExtractedTables::Host { inc, row_weights } => RouterResidue::Host {
                r_bit,
                inc,
                cycle_point,
                router_weights: row_weights,
            },
        };
        Ok((
            RouterFinished {
                advice,
                straddle_counts,
                trace_words: self.trace_words,
                bytecode_words: self.bytecode_words,
                variant_terms,
            },
            residue,
        ))
    }
}

impl RouterFinished {
    fn word(&self, word: SourceWord) -> Result<F128, RouterAdapterError> {
        match word_slot(word) {
            WordSource::Trace(index) => self
                .trace_words
                .iter()
                .find(|(word, _)| *word == index)
                .map(|&(_, value)| value),
            WordSource::Bytecode(index) => self.bytecode_words.get(index).copied(),
            WordSource::Bits(_) | WordSource::Zero => None,
        }
        .ok_or(RouterAdapterError::MissingWord { word })
    }
}

#[cfg_attr(feature = "allocative", derive(Allocative), allocative(bound = ""))]
struct CycleKernel<R, D: DigitWord> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    member: RouterCycleMember,
    terminal: Arc<OnceLock<RouterFinished>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    factors: &'static [Factor],
    /// Whether the relation sends `Advice(r_3)`.
    advice: bool,
    /// Whether the relation sends `Inc(r_bit, r_3)`.
    inc: bool,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    relation: PhantomData<(R, D)>,
}

impl<R, D: DigitWord> ProveRounds<F128> for CycleKernel<R, D> {
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.member.round_group()
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.member.accept_group_round(bind, round)
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.terminal.get().is_none() {
            return Err(RouterAdapterError::Unfinished.into());
        }
        self.member.accept_group_finish(bind)
    }
    fn num_rounds(&self) -> usize {
        self.member.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.member.prove_round(bind, round, previous_claim)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.member.finish_rounds(bind)
    }
}

impl<R, D: DigitWord> CycleKernel<R, D> {
    fn finished(&self) -> Result<&RouterFinished, RouterAdapterError> {
        self.terminal.get().ok_or(RouterAdapterError::Unfinished)
    }

    fn factors(&self) -> Result<(F128, Vec<F128>), SumcheckKernelError<F128>> {
        let (source, values) = self
            .member
            .final_values()
            .map_err(BinaryJoltKernelError::from)?;
        // An additive selector term follows the factors.
        if !(self.factors.len()..=self.factors.len() + 1).contains(&values.len()) {
            return Err(RouterAdapterError::FactorCount {
                expected: self.factors.len(),
                actual: values.len(),
            }
            .into());
        }
        Ok((source, values))
    }
}

fn factor_value(values: &FactorValues<'_>, factor: Factor) -> Result<F128, RouterAdapterError> {
    values
        .clone()
        .find(|(name, _)| **name == factor)
        .map(|(_, value)| *value)
        .ok_or(RouterAdapterError::MissingFactor { factor })
}

trait CycleAdapter: Send + Sync + 'static {
    type Relation: ConcreteSumcheck<F128>;
    const ROUTER: Router;
    const VALIDATES_DERIVED: bool = false;

    fn points(relation: &Self::Relation) -> (&[F128], &[F128]);
    /// Whether the relation sends `Advice(r_3)`, which its output then carries.
    fn sends_advice(_relation: &Self::Relation) -> bool {
        false
    }
    /// Whether the relation sends `Inc(r_bit, r_3)`, which its output then carries.
    fn sends_inc(_relation: &Self::Relation) -> bool {
        false
    }
    fn output(
        finished: &RouterFinished,
        source: F128,
        factors: &FactorValues<'_>,
        additive: Option<F128>,
        advice: Option<F128>,
        inc: bool,
    ) -> Result<SumcheckOutputClaims<F128, Self::Relation>, SumcheckKernelError<F128>>;
    fn validate(
        _finished: &RouterFinished,
        _relation: &Self::Relation,
        _input_points: &SumcheckInputPoints<F128, Self::Relation>,
        _output_points: &SumcheckOutputPoints<F128, Self::Relation>,
        _challenges: &ConcreteSumcheckChallenges<F128, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        Ok(())
    }
}

#[expect(
    clippy::type_complexity,
    reason = "the boxed kernel type names the binary proof state"
)]
fn prepare_cycle<A: CycleAdapter, D: DigitWord>(
    session: &mut BinaryProofState<D>,
    witness: BinaryWitnessView<'_>,
    inputs: ProverInputs<'_, F128, A::Relation>,
) -> Result<
    Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = A::Relation>>,
    KernelError<F128>,
> {
    let (r_1, x) = A::points(inputs.relation);
    let (member, terminal) = session.take_cycle_member(witness, A::ROUTER, r_1, x)?;
    Ok(Box::new(CycleKernel::<A, D> {
        member,
        terminal,
        factors: source_list(A::ROUTER, witness.layout, false).factors,
        advice: A::sends_advice(inputs.relation),
        inc: A::sends_inc(inputs.relation),
        relation: PhantomData,
    }))
}

impl<A: CycleAdapter, D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>>
    for CycleKernel<A, D>
{
    type Relation = A::Relation;

    fn output_claims(
        &mut self,
        _: &SumcheckInputClaims<F128, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F128, Self::Relation>, SumcheckKernelError<F128>> {
        let finished = self.finished()?;
        let (source, values) = self.factors()?;
        A::output(
            finished,
            source,
            &self.factors.iter().zip(&values),
            values.get(self.factors.len()).copied(),
            self.advice.then_some(finished.advice),
            self.inc,
        )
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F128, Self::Relation>,
        output_points: &SumcheckOutputPoints<F128, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F128, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F128>> {
        if !A::VALIDATES_DERIVED {
            return Ok(());
        }
        A::validate(
            self.finished()?,
            relation,
            input_points,
            output_points,
            challenges,
        )
    }

    fn take_round_group(
        &mut self,
        session: &mut BinaryProofState<D>,
    ) -> Result<Option<BoxedSumcheckGroup<F128, BinaryProofState<D>>>, KernelError<F128>> {
        session.take_cycle_group()
    }
}

impl<D: DigitWord> GroupedRounds<F128> for RouterRoundGroup<D> {
    fn key(&self) -> &RoundGroupKey {
        self.core.key()
    }

    fn configure(&mut self, members: &[GroupMemberInput<F128>]) -> Result<(), SumcheckError<F128>> {
        self.core.configure(members)
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let message = self.core.prove_round(bind, round, previous_claim)?;
        self.cycle_point.extend(bind);
        Ok(message)
    }

    /// Takes the active extraction, finishes the core, extracts the word
    /// claims, the Inc lift and the row weights, and publishes the completion.
    /// A finish after the extraction finished or failed is out of sequence. A
    /// finish the core refuses leaves the group as it was; a failed extraction
    /// leaves `Failed` and publishes nothing, so no member accepts the finish.
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let variant_terms = match std::mem::replace(&mut self.extraction, RouterExtraction::Failed)
        {
            RouterExtraction::Active(variant_terms) => variant_terms,
            ended => {
                self.extraction = ended;
                return Err(BinaryJoltKernelError::from(RouterError::GroupFinalTransition).into());
            }
        };
        if let Err(error) = self.core.finish(bind) {
            self.extraction = RouterExtraction::Active(variant_terms);
            return Err(error);
        }
        let mut cycle_point = std::mem::take(&mut self.cycle_point);
        cycle_point.push(bind);
        let extracted = self.core.extract(&cycle_point)?;
        let advice = self.core.advice(&extracted, &self.advice_rows)?;
        let straddle_counts = self.straddle.at(&cycle_point)?;
        let (finished, residue) =
            extracted.publish(&self.x, cycle_point, advice, straddle_counts, variant_terms)?;
        // The owner is the completion's one writer and leaves `Active` once,
        // so the cell is empty here and `set` cannot fail.
        let _ = self.terminal.set(finished);
        self.extraction = RouterExtraction::Finished { residue };
        Ok(())
    }

    fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        self.core.final_native_claim(slot)
    }
}

impl<D: DigitWord> SumcheckGroup<F128, BinaryProofState<D>> for RouterRoundGroup<D> {
    /// Returns the original device allocations or host tables to the proof state.
    fn park_residue(mut self: Box<Self>, session: &mut BinaryProofState<D>) {
        let residue = match std::mem::replace(&mut self.extraction, RouterExtraction::Failed) {
            RouterExtraction::Finished { residue } => Some(residue),
            RouterExtraction::Active(_) | RouterExtraction::Failed => None,
        };
        match (residue, &mut self.core) {
            (
                Some(RouterResidue::Host {
                    r_bit,
                    inc,
                    cycle_point,
                    router_weights,
                }),
                _,
            ) => {
                session.slots.inc.publish(r_bit, Arc::new(inc));
                session
                    .slots
                    .router_weights
                    .publish(cycle_point, Arc::new(router_weights));
            }
            (None, _) => {}
        }
        match self.core {
            CycleCore::Host(_) => drop_in_background_thread(self),
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "malformed geometry must fail the test")]
mod tests {
    use super::check_inc_lift;
    use binary_jolt_kernels::router::lift::source_lift_deferred;
    use binary_jolt_kernels::router::shape::{
        RouterShape, RouterShapeRequest, SelectorFactor, WordSource,
    };
    use binary_jolt_kernels::source::ValidatedTrace;
    use binary_jolt_kernels::synth::{SynthProfile, SyntheticTrace};
    use jolt_field::F128;
    use jolt_kernels::KernelError;
    use std::sync::Arc;

    #[test]
    fn router_preparation_rejects_lifts_without_inc() {
        let trace = ValidatedTrace::new(Arc::new(
            SyntheticTrace::new(SynthProfile::AllRows, 1, 1, 123).unwrap(),
        ))
        .unwrap();
        let shape = RouterShape::new(RouterShapeRequest {
            slots: 6,
            sources: vec![WordSource::Trace(0)],
            factors: vec![SelectorFactor {
                column: 17,
                slots: vec![],
            }],
            word_slots: vec![],
            log_outputs: 1,
            route: vec![],
        })
        .unwrap();
        let (_, lifts) =
            source_lift_deferred(&trace, &[shape], &[F128::from_raw(2); 6], |_| true).unwrap();
        assert!(matches!(
            check_inc_lift(&lifts),
            Err(KernelError::InvariantViolation {
                reason: "router lifts do not retain Inc"
            })
        ));
    }
}
