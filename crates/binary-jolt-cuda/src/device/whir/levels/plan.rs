//! Admission places the selected opening in fold-relative coordinates.
//! Execution only translates these offsets to the reserved region.

use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_pcs::levels::JoinedLevels;
use binary_jolt_pcs::query::LevelZeroQueryCapacity;
use binary_jolt_verifier::whir::join_schedule::Selection;
use binary_jolt_verifier::whir::params::{Level, OracleContext, Schedule};

use super::{induction_parts, sample_entries, sample_parts, Bump, KeptLevels};
use crate::device::launch::blocks_for;
use crate::device::plan::{align_up, WhirReadbackOracle};
use crate::device::whir::launch::{RECORD_BYTES, SCALAR_RECORD_BYTES};
use crate::device::whir::layout::{AffineTiling, OracleLayout};
use crate::device::whir::{FoldedWhirError, Span, WhirArena, DIGEST_BYTES, OOD_SAMPLES};

/// Objects placed in a span with their live steps.
struct Placer {
    span: Span,
    placed: Vec<((u32, u32), Span)>,
}

impl Placer {
    fn pin(&mut self, live: (u32, u32), offset: u64, bytes: u64) {
        self.placed.push((live, Span { offset, bytes }));
    }

    /// The lowest aligned offset whose range meets no object live at an
    /// overlapping step.
    fn place(&mut self, live: (u32, u32), bytes: u64) -> Option<u64> {
        let busy: Vec<Span> = self
            .placed
            .iter()
            .filter(|((start, end), _)| *start <= live.1 && live.0 <= *end)
            .map(|&(_, span)| span)
            .collect();
        let candidates =
            std::iter::once(self.span.offset).chain(busy.iter().map(|span| span.end()));
        let offset = candidates
            .filter_map(align_up)
            .filter(|&at| self.span.holds(at, bytes))
            .filter(|&at| {
                busy.iter()
                    .all(|span| at + bytes <= span.offset || span.end() <= at)
            })
            .min()?;
        self.pin(live, offset, bytes);
        Some(offset)
    }
}

/// One kept level's shape and places.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LevelPlace {
    pub(super) c: u32,
    pub(super) d: u32,
    pub(super) rounds: usize,
    pub(super) capacity: LevelZeroQueryCapacity,
    pub(super) message: u64,
    pub(super) weight: u64,
    pub(super) codeword: u64,
    pub(super) tree: u64,
    /// The induction domain of `2^domain_log` entries.
    pub(super) domain: u64,
    pub(super) domain_log: u32,
    pub(super) targets: [(u64, u64); 2],
}

impl LevelPlace {
    pub(super) fn lanes(&self) -> u64 {
        1 << self.rounds
    }

    pub(super) fn leaf_words(&self) -> u64 {
        2 * self.lanes()
    }

    pub(super) fn leaves(&self) -> u64 {
        1 << self.d
    }

    pub(super) fn message_len(&self) -> u64 {
        1 << (self.c as usize + self.rounds)
    }
}

/// Where the joined level's sources are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct JoinPlace {
    /// The joined level's chain level.
    pub(super) level: usize,
    /// The trace entrance's held message and weight of `2^held_log` values.
    pub(super) held: (u64, u64),
    pub(super) held_log: u32,
    pub(super) trace_domain: u32,
    pub(super) static_log: u32,
    pub(super) static_induction: (u32, u64),
}

/// The plan between levels: the placed levels, the held message and weight
/// of `2^log_len` values, and the query bound and code log of the level the
/// next induction reads.
struct Chain {
    placer: Placer,
    places: Vec<LevelPlace>,
    held: (u64, u64),
    log_len: u32,
    previous: (u64, u32),
    needs: Needs,
}

fn element(log: u32) -> Option<u64> {
    1_u64.checked_shl(log)?.checked_mul(16)
}

impl Chain {
    /// The chain after level 0's fold of `first`, whose targets live through
    /// level 1's folds.
    fn start(shape: &CheckedCommitShape) -> Option<Self> {
        let first = shape.plan().schedule().levels().first()?;
        let capacity = shape.query_capacity();
        let targets = zero_targets(shape)?;
        let held = targets[first.k.saturating_sub(1) % 2];
        let mut needs = Needs::default();
        needs.gather(first, capacity)?;
        let log_len = u32::try_from(first.c).ok()?;
        let mut placer = Placer {
            span: UNBOUNDED,
            placed: Vec::new(),
        };
        if first.k != 0 {
            placer.pin((0, 7), held.0, element(log_len)?);
            placer.pin((0, 7), held.1, element(log_len)?);
        } else if shape.plan().schedule().levels().len() != 1 {
            return None;
        }
        Some(Self {
            placer,
            places: Vec::new(),
            held,
            log_len,
            previous: (capacity.queries() as u64, u32::try_from(first.d).ok()?),
            needs,
        })
    }

    /// The first step of the next level.
    fn step(&self) -> Option<u32> {
        u32::try_from(4 * (self.places.len() + 1)).ok()
    }

    /// Places the next level's codeword and tree, before its other objects
    /// so that the largest takes the lowest free range.
    fn oracle(&mut self, level: &Level) -> Option<(u64, u64)> {
        let step = self.step()?;
        let d = u32::try_from(level.d).ok()?;
        let oracle = (step, step + 5);
        Some((
            self.placer.place(oracle, element(d + level.k as u32)?)?,
            self.placer.place(oracle, ((2 << d) - 1) * DIGEST_BYTES)?,
        ))
    }

    /// Places the next level's induction domain and fold targets after its
    /// oracle, message and weight; `last` levels free their targets after
    /// their folds.
    fn push(
        &mut self,
        level: &Level,
        capacity: LevelZeroQueryCapacity,
        [message, weight, codeword, tree]: [u64; 4],
        last: bool,
    ) -> Option<()> {
        let step = self.step()?;
        let (c, d) = (u32::try_from(level.c).ok()?, u32::try_from(level.d).ok()?);
        let placer = &mut self.placer;
        let domain = placer.place((step + 2, step + 2), element(self.previous.1)?)?;
        let half = element(c + level.k as u32 - 1)?;
        let held = (level.k - 1) % 2;
        let kept = if last { step + 3 } else { step + 7 };
        let mut targets = [(0, 0); 2];
        targets[held] = (
            placer.place((step + 3, kept), half)?,
            placer.place((step + 3, kept), half)?,
        );
        targets[1 - held] = if level.k > 1 {
            (
                placer.place((step + 3, step + 3), half)?,
                placer.place((step + 3, step + 3), half)?,
            )
        } else {
            targets[held]
        };
        self.places.push(LevelPlace {
            c,
            d,
            rounds: level.k,
            capacity,
            message,
            weight,
            codeword,
            tree,
            domain,
            domain_log: self.previous.1,
            targets,
        });
        self.held = targets[held];
        self.previous = (capacity.queries() as u64, d);
        self.log_len = c;
        Some(())
    }

    fn prepare(
        &mut self,
        level: &Level,
        capacity: LevelZeroQueryCapacity,
        log_len: u32,
    ) -> Option<Bump> {
        let (c, d) = (u32::try_from(level.c).ok()?, u32::try_from(level.d).ok()?);
        if !shaped(level, (c, d), log_len, (self.previous.1, self.log_len)) {
            return None;
        }
        self.needs.gather(level, capacity)?;
        let lanes = 1 << level.k;
        let affine = AffineTiling::new(lanes, c, 2).blocks() * RECORD_BYTES;
        let scalar = u64::from(blocks_for(1 << (log_len - 1)).ok()?) * SCALAR_RECORD_BYTES;
        self.needs.partials = self.needs.partials.max(affine).max(scalar);
        self.needs.lanes = self.needs.lanes.max(lanes);
        let ([_, _, answers], _) = sample_parts(UNBOUNDED, 1 << log_len).ok()?;
        self.needs.tables = self
            .needs
            .tables
            .max(OracleLayout::basis_offset(d, c) * 16)
            .max(answers + OOD_SAMPLES as u64 * 16);
        let mut tables = Bump::new(UNBOUNDED);
        let _ = induction_parts(
            &mut tables,
            self.previous.0,
            OracleLayout::basis_offset(self.previous.1, self.log_len),
            OOD_SAMPLES as u64 * sample_entries(log_len),
        )
        .ok()?;
        self.needs.tables = self.needs.tables.max(tables.at);
        Some(tables)
    }

    /// Places a [`shaped`] level whose message is the held one.
    fn push_held(
        &mut self,
        level: &Level,
        capacity: LevelZeroQueryCapacity,
        last: bool,
    ) -> Option<()> {
        let _ = self.prepare(level, capacity, self.log_len)?;
        let (codeword, tree) = self.oracle(level)?;
        let (message, weight) = self.held;
        self.push(level, capacity, [message, weight, codeword, tree], last)
    }

    fn finish(mut self, needs: &mut Needs) -> Vec<LevelPlace> {
        self.needs.fold = self
            .placer
            .placed
            .iter()
            .map(|(_, span)| span.end())
            .max()
            .unwrap_or(0);
        needs.include(&self.needs);
        self.places
    }

    /// Adds the joined level after the trace entrance, whose message and
    /// weight it interleaves with the static entrance's `2^static_log`.
    fn push_join(
        &mut self,
        level: &Level,
        levels: &JoinedLevels<'_>,
        last: bool,
    ) -> Option<JoinPlace> {
        let step = self.step()?;
        let c = u32::try_from(level.c).ok()?;
        let log_len = c.checked_add(u32::try_from(level.k).ok()?)?;
        let capacity = LevelZeroQueryCapacity::new(level).ok()?;
        let static_log = u32::try_from(levels.static_log()).ok()?;
        let (static_domain, queries) = levels.static_induction();
        let static_domain = u32::try_from(static_domain).ok()?;
        if self.log_len >= log_len
            || static_log >= log_len
            || static_log == 0
            || static_domain <= static_log
        {
            return None;
        }
        let mut tables = self.prepare(level, capacity, log_len)?;
        let _ = induction_parts(
            &mut tables,
            queries as u64,
            OracleLayout::basis_offset(static_domain, static_log),
            0,
        )
        .ok()?;
        self.needs.tables = self.needs.tables.max(tables.at);
        let (held, held_log) = (self.held, self.log_len);
        let (codeword, tree) = self.oracle(level)?;
        let placer = &mut self.placer;
        let message = placer.place((step, step + 3), element(log_len)?)?;
        let trace_domain = self.previous.1;
        self.previous.1 = trace_domain.max(static_domain);
        let weight = placer.place((step + 2, step + 3), element(log_len)?)?;
        self.push(level, capacity, [message, weight, codeword, tree], last)?;
        Some(JoinPlace {
            level: self.places.len(),
            held,
            held_log,
            trace_domain,
            static_log,
            static_induction: (static_domain, queries as u64),
        })
    }
}

/// Whether a later level has a layout: its lanes fold away, its
/// leaves are its lanes and its message has `2^log_len` values, whose weight
/// an induction adds to from `2^previous_d` entries into `2^induced_log`
/// values.
fn shaped(
    level: &Level,
    (c, d): (u32, u32),
    log_len: u32,
    (previous_d, induced_log): (u32, u32),
) -> bool {
    let lanes = 1_u64 << level.k.min(63);
    (1..=5).contains(&level.k)
        && level.lanes().ok() == Some(lanes as usize)
        && level.leaf_bytes as u64 == 16 * lanes
        && c + level.k as u32 == log_len
        && (1..32).contains(&c)
        && d > c
        && d < 40
        && previous_d > induced_log
        && induced_log <= log_len
}

const UNBOUNDED: Span = Span {
    offset: 0,
    bytes: u64::MAX,
};

/// Queries reuse the device buffers, but all replies stay live until materialization.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::device::whir) struct Needs {
    pub(in crate::device::whir) indices: u64,
    pub(in crate::device::whir) digests: u64,
    pub(in crate::device::whir) groups: u64,
    pub(in crate::device::whir) replies: u64,
    pub(in crate::device::whir) tables: u64,
    pub(in crate::device::whir) fold: u64,
    pub(in crate::device::whir) partials: u64,
    pub(in crate::device::whir) lanes: u64,
}

impl Needs {
    fn gather(&mut self, level: &Level, capacity: LevelZeroQueryCapacity) -> Option<()> {
        let queries = capacity.queries() as u64;
        let siblings = capacity.siblings() as u64;
        self.indices = self.indices.max((queries + siblings) * 8);
        self.digests = self.digests.max(siblings * DIGEST_BYTES);
        self.groups = self
            .groups
            .max(queries.checked_mul(level.leaf_bytes as u64)?);
        self.replies = self.replies.checked_add(capacity.output_bytes().ok()?)?;
        Some(())
    }

    fn include(&mut self, other: &Self) {
        self.indices = self.indices.max(other.indices);
        self.digests = self.digests.max(other.digests);
        self.groups = self.groups.max(other.groups);
        self.replies = self.replies.max(other.replies);
        self.tables = self.tables.max(other.tables);
        self.fold = self.fold.max(other.fold);
        self.partials = self.partials.max(other.partials);
        self.lanes = self.lanes.max(other.lanes);
    }
}

fn zero_targets(shape: &CheckedCommitShape) -> Option<[(u64, u64); 2]> {
    let half = element(u32::try_from(shape.plan().geometry().log_rows).ok()?)?;
    Some([(2 * half, 3 * half), (0, half)])
}

#[derive(Debug, PartialEq, Eq)]
struct Joined {
    places: Vec<LevelPlace>,
    join: JoinPlace,
    entrance: LevelZeroQueryCapacity,
    tail: Schedule,
}

/// The placement is immutable. Each opening gets new bindings and cursors.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::device) struct OpeningPlan {
    context: OracleContext,
    capacity: LevelZeroQueryCapacity,
    regular: Vec<LevelPlace>,
    joined: Option<Joined>,
    pub(in crate::device::whir) needs: Needs,
    pub(in crate::device::whir) targets: [(u64, u64); 2],
}

impl OpeningPlan {
    pub(in crate::device) fn new(shape: &CheckedCommitShape) -> Result<Self, FoldedWhirError> {
        Self::checked(shape).ok_or(FoldedWhirError::Geometry)
    }

    fn checked(shape: &CheckedCommitShape) -> Option<Self> {
        let plan = shape.plan();
        let mut needs = Needs::default();
        let mut chain = Chain::start(shape)?;
        let levels = plan.schedule().levels();
        for (index, level) in levels.iter().enumerate().skip(1) {
            let mut capacity = LevelZeroQueryCapacity::new(level).ok()?;
            // The static entrance may be any prefix. Its level-zero bound also
            // covers the common positions of every admitted join for this cut.
            if matches!(plan.context(), OracleContext::Geometry(_)) {
                let queries = capacity.queries().max(shape.query_capacity().queries());
                capacity = LevelZeroQueryCapacity::selected(level, queries).ok()?;
            }
            chain.push_held(level, capacity, index + 1 == levels.len())?;
        }
        let regular = chain.finish(&mut needs);
        let mut joined = None;
        if let Some(statics) = plan.static_geometry() {
            let parameters = plan.trace_parameter_set()?;
            let selected = match Selection::new(plan.geometry(), statics, parameters).ok()? {
                Selection::Join(join) => Some(join),
                #[cfg(test)]
                Selection::TwoRecursions => {
                    Selection::force_join(plan.geometry(), statics, parameters).ok()?
                }
                #[cfg(not(test))]
                Selection::TwoRecursions => None,
            };
            if let Some(join) = selected {
                let schedule = Schedule::static_opening(statics).ok()?;
                let request = JoinedLevels::new_resident(
                    &join.trace,
                    join.trace_count.checked_sub(1)?,
                    join.query_count,
                    schedule.levels().get(join.static_count.checked_sub(1)?)?,
                    &join.tail,
                )
                .ok()??;
                joined = Some(Joined::new(shape, &request, &mut needs)?);
            }
        }
        Some(Self {
            context: plan.context().clone(),
            capacity: shape.query_capacity(),
            regular,
            joined,
            needs,
            targets: zero_targets(shape)?,
        })
    }

    pub(in crate::device) fn static_shape(
        &self,
        trace: &CheckedCommitShape,
    ) -> Result<Option<CheckedCommitShape>, FoldedWhirError> {
        let plan = trace.plan();
        let Some(geometry) = plan.static_geometry() else {
            return Ok(None);
        };
        let queries = self
            .joined
            .as_ref()
            .map_or(0, |joined| joined.join.static_induction.1 as usize);
        let shape = CheckedCommitShape::static_oracle(geometry, queries)
            .map_err(|_| FoldedWhirError::Geometry)?;
        Ok(Some(shape.with_hash_suite(plan.hash_suite())))
    }

    pub(in crate::device) fn matches(&self, shape: &CheckedCommitShape) -> bool {
        &self.context == shape.plan().context() && self.capacity == shape.query_capacity()
    }

    pub(in crate::device) fn groups(&self) -> u64 {
        self.needs.groups
    }

    pub(in crate::device) fn replies(&self) -> u64 {
        self.needs.replies
    }
}

impl Joined {
    fn new(
        shape: &CheckedCommitShape,
        levels: &JoinedLevels<'_>,
        needs: &mut Needs,
    ) -> Option<Self> {
        let trace = levels.trace().levels();
        let entrance = levels.entrance();
        let entered = levels.entrance_capacity();
        let mut chain = Chain::start(shape)?;
        if entrance == 0 && entered.queries() > shape.query_capacity().queries() {
            return None;
        }
        for (index, level) in trace.iter().enumerate().take(entrance + 1).skip(1) {
            let capacity = if index == entrance {
                entered
            } else {
                LevelZeroQueryCapacity::new(level).ok()?
            };
            chain.push_held(level, capacity, false)?;
        }
        let tail = levels.tail().levels();
        let join = chain.push_join(tail.first()?, levels, tail.len() == 1)?;
        for (index, level) in tail.iter().enumerate().skip(1) {
            let capacity = LevelZeroQueryCapacity::new(level).ok()?;
            chain.push_held(level, capacity, index + 1 == tail.len())?;
        }
        Some(Self {
            places: chain.finish(needs),
            join,
            entrance: entered,
            tail: levels.tail().clone(),
        })
    }
}

impl KeptLevels {
    fn relocated(arena: &WhirArena, places: &[LevelPlace], mut join: Option<JoinPlace>) -> Self {
        let base = arena.banks.fold.offset;
        let mut places = places.to_vec();
        for place in &mut places {
            place.message += base;
            place.weight += base;
            place.codeword += base;
            place.tree += base;
            place.domain += base;
            for (message, weight) in &mut place.targets {
                *message += base;
                *weight += base;
            }
        }
        if let Some(join) = &mut join {
            join.held.0 += base;
            join.held.1 += base;
        }
        Self {
            oracles: vec![None; places.len()],
            places,
            first: 0,
            join,
            entrance: None,
            level: 0,
        }
    }

    pub(in crate::device::whir) fn plan_join(
        arena: &WhirArena,
        levels: &JoinedLevels<'_>,
    ) -> Option<Self> {
        let plan = &arena.opening;
        let joined = plan.joined.as_ref()?;
        let join = &joined.join;
        let (domain, queries) = levels.static_induction();
        if plan.context.schedule().levels() != levels.trace().levels()
            || join.level != levels.entrance() + 1
            || joined.entrance != levels.entrance_capacity()
            || join.static_log as usize != levels.static_log()
            || join.static_induction != (domain as u32, queries as u64)
            || joined.tail.levels() != levels.tail().levels()
        {
            return None;
        }
        Some(Self::relocated(arena, &joined.places, Some(join.clone())))
    }

    pub(in crate::device::whir) fn plan(arena: &WhirArena, schedule: &Schedule) -> Option<Self> {
        let plan = &arena.opening;
        (plan.context.schedule().levels() == schedule.levels())
            .then(|| Self::relocated(arena, &plan.regular, None))
    }

    pub(in crate::device::whir) fn plan_prefix(
        arena: &WhirArena,
        schedule: &Schedule,
        export_level: usize,
        entrance_queries: usize,
    ) -> Option<Self> {
        let plan = &arena.opening;
        let levels = schedule.levels().get(..=export_level)?;
        if plan.context.schedule().levels().get(..=export_level)? != levels {
            return None;
        }
        let entrance = levels.last()?;
        let capacity = LevelZeroQueryCapacity::selected(entrance, entrance_queries).ok()?;
        let places = if let Some(joined) = plan
            .joined
            .as_ref()
            .filter(|j| j.join.level == export_level + 1)
        {
            &joined.places
        } else {
            &plan.regular
        };
        let kept = places.get(..export_level)?;
        let bound = kept.last().map_or(plan.capacity, |last| last.capacity);
        if capacity.queries() > bound.queries() || capacity.siblings() > bound.siblings() {
            return None;
        }
        let mut result = Self::relocated(arena, kept, None);
        if arena.readback_oracle == Some(WhirReadbackOracle::Static) {
            let targets = result.places.last().map_or_else(
                || arena.banks.level_zero(arena.rows.offset).targets,
                |last| last.targets,
            );
            let (message, weight) = targets[entrance.k.checked_sub(1)? % 2];
            let bytes = element(entrance.c.try_into().ok()?)?;
            result.entrance = Some([message, weight].map(|offset| Span { offset, bytes }));
        }
        Some(result)
    }
}
