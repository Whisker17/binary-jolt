//! Equality-weighted cycle products computed by one owned round group.

mod accumulate;
mod aos;
mod attached;
mod dense;
mod early;
mod plan;
mod sources;
pub use dense::{DenseRoundPlan, SourceLayout};
pub use plan::{AdditiveColumn, RouterAdditive, RouterRoundPlan, WeightedTerminal};
mod sparse;
mod tables;
#[cfg(any(test, feature = "test-utils"))]
pub use attached::CycleSourceColumn;
pub use attached::{
    AttachmentEndpoint, AttachmentGroup, AttachmentTerm, CycleAttachmentChannel,
    CycleAttachmentError, CycleAttachments,
};
pub use sparse::{dense_above, CycleColumnStorage, SparseCycleColumn, SparseCycleError};
mod support;
pub(crate) use support::Cursor as SupportCursor;
pub use support::{CycleSupport, Gathered, Pushes};
mod weighted;
use aos::{
    additive_tail_start, selector_tail_start, AdditiveStorage, ConstantTail, SelectorColumns,
};
use sources::CycleSources;
use weighted::WeightedRecipe;
pub use weighted::{WeightedMiss, WeightedRoles};

use super::shape::{RouterError, RouterShape, SelectorFactor};
use crate::error::BinaryJoltKernelError;
use crate::par::CycleChunks;
use crate::round::eq::{bind_eq, eq_round, eq_table, split_eq};
use crate::round::{bind_pair, coefficients_from_nodes, quadratic, quadratic_at_nodes};
use crate::router::lift::DeferredExtras;
use crate::source::OptionalGroup;
use jolt_field::{Accumulator, F128Accumulator, Field, Zero, F128};
use jolt_kernel_algorithms::lazy_ra::{ChunkIndexSource, LazyFoldedRa, LazyRaError};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{
    GroupMemberInput, GroupedRounds, ProveRounds, RoundGroupKey, RoundGroupMember, SumcheckError,
};
use jolt_utils::unsafe_allocate_zero_vec;
use std::alloc::Layout;
use std::ops::Add;
use std::sync::{Arc, OnceLock};
#[cfg(feature = "test-utils")]
use std::time::{Duration, Instant};

const ZERO: F128 = F128::from_raw(0);

#[repr(transparent)]
#[derive(Clone, Copy, Default)]
struct Partial(F128Accumulator);
impl Add for Partial {
    type Output = Self;
    fn add(mut self, other: Self) -> Self {
        self.0.merge(other.0);
        self
    }
}
impl Zero for Partial {
    fn zero() -> Self {
        Self::default()
    }
    fn is_zero(&self) -> bool {
        self.0.reduce() == ZERO
    }
}

struct Single {
    shape: usize,
    column: usize,
}
struct Double {
    shape: usize,
    columns: [usize; 2],
}
struct Triple {
    shape: usize,
    column: usize,
}
struct TripleGroup {
    columns: [usize; 2],
    members: Vec<Triple>,
}
const SHAPES_PER_BATCH: usize = 8;

#[derive(Default)]
struct BatchRecipe {
    singles: Vec<Single>,
    doubles: Vec<Double>,
    triples: Vec<TripleGroup>,
    degrees: Vec<usize>,
}
struct Recipe {
    columns: Vec<Vec<usize>>,
    degrees: Vec<usize>,
    batches: Vec<BatchRecipe>,
}
impl Recipe {
    /// Groups each shape's dense factor positions by arity, batching eight shapes.
    fn new(shape_columns: Vec<Vec<usize>>) -> Result<Self, RouterError> {
        let mut recipe = Recipe {
            columns: Vec::new(),
            degrees: Vec::new(),
            batches: Vec::new(),
        };
        for (shape, columns) in shape_columns.into_iter().enumerate() {
            if shape.is_multiple_of(SHAPES_PER_BATCH) {
                recipe.batches.push(BatchRecipe::default());
            }
            let batch = &mut recipe.batches[shape / SHAPES_PER_BATCH];
            let local_shape = shape % SHAPES_PER_BATCH;
            match *columns.as_slice() {
                [column] => batch.singles.push(Single {
                    shape: local_shape,
                    column,
                }),
                [a, b] => batch.doubles.push(Double {
                    shape: local_shape,
                    columns: [a, b],
                }),
                [a, b, c] => {
                    let group = batch
                        .triples
                        .iter()
                        .position(|group| group.columns == [a, b])
                        .unwrap_or_else(|| {
                            batch.triples.push(TripleGroup {
                                columns: [a, b],
                                members: Vec::new(),
                            });
                            batch.triples.len() - 1
                        });
                    batch.triples[group].members.push(Triple {
                        shape: local_shape,
                        column: c,
                    });
                }
                _ => {
                    return Err(RouterError::Factors {
                        count: columns.len(),
                    })
                }
            }
            let degree = columns.len() + 1;
            batch.degrees.push(degree);
            recipe.degrees.push(degree);
            recipe.columns.push(columns);
        }
        Ok(recipe)
    }
}

/// Each factor's equality table over its slots of `x`, indexed by digit.
fn factor_tables(factors: &[&SelectorFactor], x: &[F128]) -> Vec<Vec<F128>> {
    factors
        .iter()
        .map(|factor| {
            eq_table(
                &factor.slots.iter().map(|&slot| x[slot]).collect::<Vec<_>>(),
                None,
            )
        })
        .collect()
}

/// Checks that `shapes` is nonempty and `x` has every shape's slot count.
fn check_point(shapes: &[RouterShape], x: &[F128]) -> Result<(), RouterError> {
    if shapes.is_empty() {
        return Err(RouterError::EmptyShapes);
    }
    for shape in shapes {
        if x.len() != shape.slots() {
            return Err(RouterError::PointLength {
                expected: shape.slots(),
                actual: x.len(),
            });
        }
    }
    Ok(())
}

/// Checks that `members` is nonempty and selects distinct slots below `shapes`.
fn check_members(members: &[GroupMemberInput<F128>], shapes: usize) -> Result<(), RouterError> {
    if members.is_empty() {
        return Err(RouterError::EmptyGroup);
    }
    for (index, member) in members.iter().enumerate() {
        if member.slot >= shapes {
            return Err(RouterError::GroupSlot {
                slot: member.slot,
                slots: shapes,
            });
        }
        if members[..index]
            .iter()
            .any(|other| other.slot == member.slot)
        {
            return Err(RouterError::DuplicateGroupSlot { slot: member.slot });
        }
    }
    Ok(())
}

struct Job<'a> {
    chunk: usize,
    shape: usize,
    values: &'a mut [F128],
}

#[derive(Clone, Copy)]
struct RoundSums {
    nodes: [F128; 4],
    endpoint: Option<F128>,
}

impl RoundSums {
    /// The native message of one shape or of the weighted group from its
    /// accumulated nodes and running claim.
    fn message(
        self,
        eq: &GruenSplitEqPolynomial<F128>,
        degree: usize,
        claim: F128,
        round: usize,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let endpoint = if eq_round(eq)?.linear_evals().1 == ZERO {
            self.endpoint
                .ok_or_else(|| missing("router singular endpoint"))?
        } else {
            ZERO
        };
        let at_one = eq_round(eq)?
            .recover_q_one(self.nodes[0], claim, || endpoint)
            .map_err(|actual| SumcheckError::RoundCheckFailed {
                round,
                expected: claim,
                actual,
            })?;
        let coefficients = coefficients_from_nodes(
            degree,
            self.nodes[0],
            self.nodes[1],
            at_one,
            &self.nodes[2..degree],
        )
        .map_err(BinaryJoltKernelError::from)?;
        Ok(eq_round(eq)?.gruen_mul(&coefficients))
    }
}

/// The recipe the registered group selected: the canonical five through the
/// weighted pass, any other valid selection through per-member messages.
enum GroupConfiguration {
    Weighted(WeightedRecipe),
    General(Vec<GeneralMember>),
}

/// One selected member of a general configuration and its running message:
/// the constant input claim before round 0, then its last native message.
struct GeneralMember {
    slot: usize,
    coefficient: F128,
    running: UnivariatePoly<F128>,
}

impl GroupConfiguration {
    fn weighted(&self) -> Option<&WeightedRecipe> {
        match self {
            Self::Weighted(recipe) => Some(recipe),
            Self::General(_) => None,
        }
    }

    fn selects(&self, slot: usize) -> bool {
        match self {
            // Weighted eligibility requires all five shapes to be selected.
            Self::Weighted(_) => true,
            Self::General(members) => members.iter().any(|member| member.slot == slot),
        }
    }
}

impl GeneralMember {
    /// This member's own-degree message. Its native claim is the running
    /// message at the arriving challenge; round 0 brings none, and the
    /// constant input claim has that value at every point.
    fn message(
        &mut self,
        sums: RoundSums,
        degree: usize,
        eq: &GruenSplitEqPolynomial<F128>,
        bind: Option<F128>,
        round: usize,
    ) -> Result<&UnivariatePoly<F128>, SumcheckError<F128>> {
        let claim = self.running.evaluate(bind.unwrap_or(ZERO));
        self.running = sums.message(eq, degree, claim, round)?;
        Ok(&self.running)
    }
}

/// One selected member's terminal values: unweighted source and selectors at
/// the cycle point, and their product with the bound equality.
struct RouterCycleOutput {
    source: F128,
    selectors: Vec<F128>,
    native_claim: F128,
}

/// The owner's completion, published once by its finish. `bind` is the final
/// challenge a member's acknowledgement must carry; unselected slots are absent.
struct RouterCycleFinished {
    bind: F128,
    members: Vec<Option<RouterCycleOutput>>,
}

/// The recipe a configured router cycle group executes.
#[cfg(feature = "test-utils")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterCycleRecipe {
    Weighted,
    General,
}

/// Degree `2 + factors` cycle kernels for checked router shapes.
/// Source tables must be `Source_ρ(x|src, ·)`: this is required of the caller,
/// not checked. Detection rests on the verifier's final evaluation check against
/// the committed source, with the sum-check's soundness error.
/// Points and table indices have their low variable first.
///
/// The core is the round-group owner of its members and the only authority
/// over its arithmetic: a batch registers it, every member descriptor
/// advertises its key, and its finish publishes the members' terminal values.
pub struct RoutersCycleCore {
    tables: CycleTables,
    configuration: Option<GroupConfiguration>,
    progress: CycleProgress,
    key: RoundGroupKey,
    terminal: Arc<OnceLock<RouterCycleFinished>>,
}

/// The pass state that does not depend on the configuration: the tables,
/// the recipe of the shapes and the scratch.
struct CycleTables {
    sources: CycleSources,
    deferred_extras: Option<DeferredExtras>,
    attachments: Option<CycleAttachments>,
    source_layout: SourceLayout,
    columns: SelectorColumns,
    eq: GruenSplitEqPolynomial<F128>,
    recipe: Recipe,
    log_t: usize,
    sums: Vec<RoundSums>,
    partials: Vec<Partial>,
    additive: Option<Additive>,
    selector_tail: usize,
    additive_tail: usize,
    const_tail: Option<ConstantTail>,
    #[cfg(feature = "test-utils")]
    times: [Duration; 2],
    #[cfg(feature = "test-utils")]
    round_times: Vec<[Duration; 2]>,
}

/// One shape's additive Boolean selector term: its selector is the product of
/// its factors plus this column. The weighted recipe scales the column by the
/// shape's coefficient, which `inverse` undoes; `active` is false when that
/// coefficient is zero or the shape is unselected, and the term is then skipped.
struct Additive {
    shape: usize,
    column: AdditiveStorage,
    inverse: F128,
    active: bool,
}

/// One flag per cycle; a set flag is the additive column's single digit.
struct AdditiveBits(Vec<bool>);

impl ChunkIndexSource for AdditiveBits {
    fn num_columns(&self) -> usize {
        1
    }
    fn cycles(&self) -> usize {
        self.0.len()
    }
    #[inline]
    fn index(&self, _column: usize, cycle: usize) -> Option<usize> {
        self.0[cycle].then_some(0)
    }
    fn index_bound(&self, _column: usize) -> Option<usize> {
        Some(1)
    }
}

/// `source·additive` for a shape message of `degree`, in its node layout:
/// `[q(0), leading, nodes…, q(1)]`. The degree-two term has no leading
/// coefficient above degree two.
#[inline]
fn additive_terms<const SINGULAR: bool>(
    source: [F128; 2],
    (lo, hi): (F128, F128),
    degree: usize,
) -> [F128; 5] {
    let product = quadratic(source, [lo, lo + hi]);
    let nodes = quadratic_at_nodes(product);
    let mut terms = [ZERO; 5];
    terms[0] = product[0];
    if degree == 2 {
        terms[1] = product[2];
    }
    for (term, node) in terms
        .iter_mut()
        .skip(2)
        .zip(nodes)
        .take(degree.saturating_sub(2))
    {
        *term = node;
    }
    if SINGULAR {
        terms[4] = (source[0] + source[1]) * hi;
    }
    terms
}

/// The owner's place in its rounds. A finished owner stays at `Round(log_t)`;
/// its published terminal values mark the finish.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CycleProgress {
    /// The next round to compute; `log_t` once every round is computed.
    Round(usize),
    /// An error after a transition began mutating state.
    Failed,
}

impl RoutersCycleCore {
    /// Columns of distinct `(column, slots)` factors, in first-occurrence order.
    /// A source column can appear more than once when its factors occupy
    /// different slots. Prepare this list as one optional group for `new`.
    pub fn columns(shapes: &[RouterShape]) -> Vec<usize> {
        Self::factors(shapes)
            .0
            .iter()
            .map(|factor| factor.column)
            .collect()
    }

    fn factors(shapes: &[RouterShape]) -> (Vec<&SelectorFactor>, Vec<Vec<usize>>) {
        let mut factors = Vec::new();
        let columns = shapes
            .iter()
            .map(|shape| {
                shape
                    .factors()
                    .iter()
                    .map(|factor| {
                        factors
                            .iter()
                            .position(|other| *other == factor)
                            .unwrap_or_else(|| {
                                factors.push(factor);
                                factors.len() - 1
                            })
                    })
                    .collect()
            })
            .collect();
        (factors, columns)
    }

    /// Takes one prepared optional group and one `T`-element source table per
    /// shape. Checks the group's column order, widths against factor slots,
    /// points and table lengths. The group's byte buffer moves into the lazy
    /// family without copying digits or reading the source.
    pub fn new(
        group: OptionalGroup,
        shapes: &[RouterShape],
        r_cycle: &[F128],
        x: &[F128],
        source_tables: Vec<Vec<F128>>,
    ) -> Result<Self, RouterError> {
        Self::new_with_sources(
            group,
            shapes,
            r_cycle,
            x,
            CycleSources::Dense(source_tables),
        )
    }

    fn new_with_sources(
        group: OptionalGroup,
        shapes: &[RouterShape],
        r_cycle: &[F128],
        x: &[F128],
        sources: CycleSources,
    ) -> Result<Self, RouterError> {
        let cycles = group.cycles();
        let log_t = cycles.ilog2() as usize;
        if r_cycle.len() != log_t {
            return Err(RouterError::PointLength {
                expected: log_t,
                actual: r_cycle.len(),
            });
        }
        check_point(shapes, x)?;
        sources.validate(shapes.len(), cycles)?;
        let (factors, shape_columns) = Self::factors(shapes);
        let expected: Vec<_> = factors.iter().map(|factor| factor.column).collect();
        if group.columns() != expected {
            return Err(RouterError::GroupColumns {
                expected,
                actual: group.columns().to_vec(),
            });
        }
        for (factor, &width) in factors.iter().zip(group.widths()) {
            if width != factor.slots.len() {
                return Err(RouterError::GroupWidth {
                    column: factor.column,
                    expected: factor.slots.len(),
                    actual: width,
                });
            }
        }
        let eq = split_eq(r_cycle, None)?;
        let recipe = Recipe::new(shape_columns)?;
        let tables = factor_tables(&factors, x);
        let selector_tail = selector_tail_start(&group);
        let columns = SelectorColumns::new(LazyFoldedRa::try_new(tables, group)?);
        let pairs_geometry = CycleChunks::new(log_t, 1)?;
        let partial_len = checked_len::<Partial>(
            (pairs_geometry.len() / pairs_geometry.chunk_len())
                .checked_mul(shapes.len())
                .and_then(|n| n.checked_mul(8)),
            log_t,
        )?;
        Ok(Self {
            tables: CycleTables {
                sources,
                deferred_extras: None,
                attachments: None,
                source_layout: SourceLayout::Strided {
                    stride: 2 * pairs_geometry.chunk_len(),
                    prefix: 2 * pairs_geometry.chunk_len(),
                },
                columns,
                eq,
                recipe,
                log_t,
                sums: vec![
                    RoundSums {
                        nodes: [ZERO; 4],
                        endpoint: None
                    };
                    shapes.len()
                ],
                partials: unsafe_allocate_zero_vec(partial_len),
                additive: None,
                selector_tail,
                additive_tail: 0,
                const_tail: None,
                #[cfg(feature = "test-utils")]
                times: [Duration::ZERO; 2],
                #[cfg(feature = "test-utils")]
                round_times: vec![[Duration::ZERO; 2]; log_t + 1],
            },
            configuration: None,
            progress: CycleProgress::Round(0),
            key: RoundGroupKey::default(),
            terminal: Arc::new(OnceLock::new()),
        })
    }

    fn shapes(&self) -> usize {
        self.tables.recipe.columns.len()
    }

    /// Adds `flags`, one per cycle, to `shape`'s selector, so that shape sums
    /// `eq·source·(Π factors + flags)`. Its member's terminal selectors then end
    /// with the bound flag column. Allowed once, before configuration.
    pub fn with_additive(mut self, shape: usize, flags: Vec<bool>) -> Result<Self, RouterError> {
        let shapes = self.shapes();
        if shape >= shapes {
            return Err(RouterError::GroupSlot {
                slot: shape,
                slots: shapes,
            });
        }
        if self.configuration.is_some() || self.tables.additive.is_some() {
            return Err(RouterError::GroupAlreadyConfigured);
        }
        let cycles = 1 << self.tables.log_t;
        if flags.len() != cycles {
            return Err(RouterError::TableLength {
                table: "router additive selector",
                expected: cycles,
                actual: flags.len(),
            });
        }
        let additive_tail = additive_tail_start(&flags);
        self.tables.additive_tail = additive_tail;
        self.tables.additive = Some(Additive {
            shape,
            column: AdditiveStorage::new(LazyFoldedRa::try_new(
                vec![vec![F128::from_raw(1)]],
                AdditiveBits(flags),
            )?),
            inverse: F128::from_raw(1),
            active: false,
        });
        Ok(self)
    }

    /// Per-round `[products and messages, selector binds]`, followed by finish.
    /// Uses whole-pass clocks only, with the same boundaries as `phase_times`.
    #[cfg(feature = "test-utils")]
    pub fn round_times(&self) -> Vec<[Duration; 2]> {
        self.tables.round_times.clone()
    }

    /// One descriptor per shape, in shape order, each advertising this core's
    /// round group. A descriptor computes nothing: the registered core computes
    /// every round of the members a batch selects, and each selected descriptor
    /// acknowledges those rounds and the finish. A selected member's terminal
    /// values do not depend on which other members are selected; descriptors
    /// of unselected shapes may be dropped or kept undriven.
    pub fn members(&self) -> Vec<RouterCycleMember> {
        (0..self.shapes())
            .map(|shape| RouterCycleMember {
                key: self.key.clone(),
                shape,
                log_t: self.tables.log_t,
                next: 0,
                finished: false,
                terminal: Arc::clone(&self.terminal),
            })
            .collect()
    }

    /// Accumulated whole-pass time `[products and messages, selector binds]`.
    /// Available only for the benchmark fixture feature; neither clock is read
    /// in a cycle or pair loop.
    #[cfg(feature = "test-utils")]
    pub fn phase_times(&self) -> [Duration; 2] {
        self.tables.times
    }

    /// The recipe the group configuration selected; an error before configuration.
    #[cfg(feature = "test-utils")]
    pub fn configured_recipe(&self) -> Result<RouterCycleRecipe, RouterError> {
        match self.configuration {
            None => Err(RouterError::GroupNotConfigured),
            Some(GroupConfiguration::Weighted(_)) => Ok(RouterCycleRecipe::Weighted),
            Some(GroupConfiguration::General(_)) => Ok(RouterCycleRecipe::General),
        }
    }
}

/// One equality-weighted shape member of an owned router cycle group.
/// Honest input claims are required of the caller, not checked by division
/// recovery. Detection rests on the verifier's final evaluation check against
/// the committed source, with the sum-check's soundness error.
pub struct RouterCycleMember {
    key: RoundGroupKey,
    shape: usize,
    log_t: usize,
    /// The next round to acknowledge; `log_t` once every round is acknowledged.
    next: usize,
    finished: bool,
    terminal: Arc<OnceLock<RouterCycleFinished>>,
}
impl RouterCycleMember {
    /// Returns source and factors at the cycle challenge point, in factor order.
    /// This member must have acknowledged its group's finish; earlier reads
    /// return `RouterError::Unfinished`.
    pub fn final_values(&self) -> Result<(F128, Vec<F128>), RouterError> {
        let output = self
            .finished
            .then(|| self.terminal.get())
            .flatten()
            .and_then(|finished| finished.members.get(self.shape)?.as_ref())
            .ok_or(RouterError::Unfinished)?;
        Ok((output.source, output.selectors.clone()))
    }
}

fn checked_len<T>(len: Option<usize>, variables: usize) -> Result<usize, RouterError> {
    let len = len.ok_or(RouterError::Dimension { variables })?;
    let _layout = Layout::array::<T>(len).map_err(|_| RouterError::Dimension { variables })?;
    Ok(len)
}
fn missing(kind: &'static str) -> SumcheckError<F128> {
    SumcheckError::MissingEvaluationSource { kind }
}
fn router_error(error: RouterError) -> SumcheckError<F128> {
    BinaryJoltKernelError::from(error).into()
}

fn router_table_error(error: LazyRaError) -> SumcheckError<F128> {
    router_error(error.into())
}

impl ProveRounds<F128> for RouterCycleMember {
    fn round_group(&self) -> Option<RoundGroupMember> {
        Some(RoundGroupMember {
            key: self.key.clone(),
            slot: self.shape,
        })
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        if self.finished
            || self.next != round
            || round >= self.log_t
            || (round == 0) != bind.is_none()
        {
            return Err(router_error(RouterError::GroupTransition { round }));
        }
        self.next += 1;
        Ok(())
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let completed = self.terminal.get().is_some_and(|finished| {
            finished.bind == bind
                && finished
                    .members
                    .get(self.shape)
                    .is_some_and(Option::is_some)
        });
        if self.finished || self.next != self.log_t || !completed {
            return Err(router_error(RouterError::GroupFinalTransition));
        }
        self.finished = true;
        Ok(())
    }
    fn num_rounds(&self) -> usize {
        self.log_t
    }
    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        _claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(router_error(RouterError::GroupExecutionRequired))
    }
    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Err(router_error(RouterError::GroupExecutionRequired))
    }
}

impl GroupedRounds<F128> for RoutersCycleCore {
    fn key(&self) -> &RoundGroupKey {
        &self.key
    }
    fn configure(&mut self, members: &[GroupMemberInput<F128>]) -> Result<(), SumcheckError<F128>> {
        check_members(members, self.shapes()).map_err(router_error)?;
        if self.configuration.is_some() {
            return Err(router_error(RouterError::GroupAlreadyConfigured));
        }
        let tables = &mut self.tables;
        if tables.sources.deferred_extras() != 0 && tables.attachments.is_none() {
            return Err(SumcheckError::backend(CycleAttachmentError::MissingSources));
        }
        let coefficient = |slot| {
            members
                .iter()
                .find(|member| member.slot == slot)
                .map(|member| member.coefficient)
        };
        let configuration = if let Ok(recipe) = WeightedRecipe::new(&tables.recipe, members) {
            if let Some(additive) = &mut tables.additive {
                // The weighted pass folds each member's coefficient into one
                // factor; the additive column carries its shape's own.
                if let Some(scale) = coefficient(additive.shape) {
                    if let Some(inverse) = scale.inverse() {
                        let scaled = additive
                            .column
                            .try_scale_initial_polynomials(&[(0, scale)])
                            .map_err(router_table_error)?;
                        debug_assert!(scaled, "the additive column is unbound and unscaled");
                        additive.inverse = inverse;
                        additive.active = true;
                    }
                }
            }
            let scaled = tables
                .columns
                .try_scale_initial_polynomials(&recipe.scales)
                .map_err(router_table_error)?;
            debug_assert!(
                scaled,
                "unreachable by construction: `LazyFoldedRa::try_new` builds lazy \
                         width-1 columns, `transition` and `finish` bind them only once \
                         configured, and a second `configure` returns \
                         `GroupAlreadyConfigured`; `WeightedRecipe::new` rejects repeated \
                         columns, and recipe columns are positions in \
                         `RoutersCycleCore::factors`, one column per factor, so they are in range"
            );
            GroupConfiguration::Weighted(recipe)
        } else {
            if let Some(additive) = &mut tables.additive {
                additive.active = coefficient(additive.shape).is_some();
            }
            GroupConfiguration::General(
                members
                    .iter()
                    .map(|member| GeneralMember {
                        slot: member.slot,
                        coefficient: member.coefficient,
                        running: UnivariatePoly::new(vec![member.input_claim]),
                    })
                    .collect(),
            )
        };
        let cycles = 1_usize << tables.log_t;
        let cols = tables.columns.num_polys();
        if cols <= 8 && cycles >= 128 {
            let (src_start, src_vals) = tables.sources.tail_info();
            let add_start = if tables.additive.is_some() {
                tables.additive_tail
            } else {
                0
            };
            let start = src_start.max(tables.selector_tail).max(add_start);
            if cycles.saturating_sub(start) >= 64 {
                if let Some(sources) = src_vals {
                    let last = cycles - 1;
                    let mut selectors = [ZERO; 8];
                    let mut ok = true;
                    for (c, slot) in selectors[..cols].iter_mut().enumerate() {
                        if let Ok(val) = tables.columns.value(c, last) {
                            *slot = val;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    let additive = match &tables.additive {
                        Some(add) => {
                            if let Ok(val) = add.column.value(last) {
                                Some(val)
                            } else {
                                ok = false;
                                None
                            }
                        }
                        None => None,
                    };
                    if ok {
                        tables.const_tail = Some(ConstantTail {
                            start,
                            sources,
                            selectors,
                            selector_count: cols,
                            additive,
                        });
                    }
                }
            }
        }
        self.configuration = Some(configuration);
        Ok(())
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let Some(configuration) = &mut self.configuration else {
            return Err(router_error(RouterError::GroupNotConfigured));
        };
        let next = match self.progress {
            CycleProgress::Round(next) => next,
            CycleProgress::Failed => {
                return Err(router_error(RouterError::GroupTransition { round }))
            }
        };
        if round != next || round >= self.tables.log_t {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: next,
                got: round,
            });
        }
        if (round == 0) != bind.is_none() {
            return Err(router_error(RouterError::GroupTransition { round }));
        }
        let message = self.tables.transition(configuration, bind, round, claim);
        self.progress = match message {
            Ok(_) => CycleProgress::Round(next + 1),
            Err(_) => CycleProgress::Failed,
        };
        message
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let Some(configuration) = &self.configuration else {
            return Err(router_error(RouterError::GroupNotConfigured));
        };
        if self.progress != CycleProgress::Round(self.tables.log_t) || self.terminal.get().is_some()
        {
            return Err(router_error(RouterError::GroupFinalTransition));
        }
        let finished = self.tables.finish(configuration, bind)?;
        // The owner is the terminal's one writer, and the check above admits
        // one finish, so the cell is empty here and `set` cannot fail.
        let _ = self.terminal.set(finished);
        Ok(())
    }
    fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        let finished = self
            .terminal
            .get()
            .ok_or_else(|| router_error(RouterError::Unfinished))?;
        finished
            .members
            .get(slot)
            .ok_or_else(|| {
                router_error(RouterError::GroupSlot {
                    slot,
                    slots: self.shapes(),
                })
            })?
            .as_ref()
            .map(|output| output.native_claim)
            .ok_or_else(|| router_error(RouterError::UnselectedGroupSlot { slot }))
    }
}
