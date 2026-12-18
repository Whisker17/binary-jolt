//! BitZ level geometry: the one owner of the partial width, the
//! implementation limits, the P5 level transition, the product-tree layer shape and the
//! auxiliary layout. The planner prices these shapes and the exponent prover and verifier
//! iterate them, so neither restates a size.
//!
//! Candidate sizing and execution levels use the same checked P5 transition.

use serde::{Deserialize, Serialize};

use super::{BitzVersion, PlanError};
use crate::bitz::exponent::batch::Batch;
#[cfg(test)]
use crate::bitz::exponent::batch::BatchGeometry;

/// Row exponent of a nonterminal level's partial table: a partial is a 128-bit integer, so its
/// bit table has seven bit-position coordinates below its column coordinates.
pub const PARTIAL_ROW_LOG: u8 = 7;
/// Record-round bound used by the sparse proof codec and prover.
pub const LOG_N_LIMIT: u8 = 32;
/// Largest logical-bit exponent in a P1 layout and the keyed P5 frontier.
pub(super) const P1_LOG_N_LIMIT: u8 = 36;
/// Implementation maximum of the row exponent: the Proth prime table has one row per value. A
/// version's `r_log_cap` lies in `1..=R_LOG_LIMIT` and is what caps a schedule.
pub const R_LOG_LIMIT: u8 = 12;
/// A nonterminal level must shrink the next table, `n - r + 7 < n` (P5).
const NONTERMINAL_R_MIN: u8 = PARTIAL_ROW_LOG + 1;
/// Each nonterminal level decreases the starting exponent by at least one.
pub(super) const fn max_levels(n: u8) -> usize {
    n.saturating_sub(NONTERMINAL_R_MIN) as usize + 1
}
/// The shared root value a nonterminal level sends before its forests.
const ROOT_VALUES: u64 = 1;

/// One BitZ level over `2^n` bits with `2^r` rows and `C = 2^(n-r)` columns. A terminal level
/// discloses its C column partials; a nonterminal level commits them as the next level's input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Level {
    n: u8,
    r: u8,
    terminal: bool,
}

impl Level {
    /// A level of the planner's search, with `1 <= r <= n`; a nonterminal one has a
    /// [`Self::continuation`].
    pub(super) const fn new(n: u8, r: u8, terminal: bool) -> Self {
        Self { n, r, terminal }
    }

    /// P5: the next level's `n`, `n - r + 7`, when a level of `2^n` bits and `2^r` rows may be
    /// nonterminal (`r >= 8` and `n > r`).
    pub(super) const fn continuation(n: u8, r: u8) -> Option<u8> {
        if r >= NONTERMINAL_R_MIN && n > r {
            Some(n - r + PARTIAL_ROW_LOG)
        } else {
            None
        }
    }

    /// P5 and the version's row cap.
    const fn admitted(self, r_cap: u8) -> bool {
        self.r >= 1
            && self.r <= r_cap
            && self.r <= self.n
            && (self.terminal || Self::continuation(self.n, self.r).is_some())
    }

    pub const fn n(self) -> u8 {
        self.n
    }

    pub const fn r(self) -> u8 {
        self.r
    }

    pub const fn is_terminal(self) -> bool {
        self.terminal
    }

    pub const fn column_log(self) -> u8 {
        self.n - self.r
    }

    pub const fn rows(self) -> usize {
        1 << self.r
    }

    pub const fn columns(self) -> usize {
        1 << self.column_log()
    }

    /// The forest over `L(i,j) = 1 + (beta_i + 1) x_ij`.
    pub const fn left(self) -> TreeShape {
        TreeShape::quaternary(self.r, self.column_log())
    }

    /// The forest over the partial bits `t_kj`, absent at the terminal level.
    pub const fn right(self) -> Option<TreeShape> {
        if self.terminal {
            None
        } else {
            Some(TreeShape::quaternary(PARTIAL_ROW_LOG, self.column_log()))
        }
    }

    /// `log2` of the partial table a nonterminal level commits, which is the next level's `n`.
    pub const fn partial_log(self) -> Option<u8> {
        if self.terminal {
            None
        } else {
            Self::continuation(self.n, self.r)
        }
    }

    /// H values for this level with isolated forests, excluding terminal partials.
    pub fn sent_values(self) -> u64 {
        self.left().sent_values()
            + self
                .right()
                .map_or(0, |right| right.sent_values() + ROOT_VALUES)
    }
}

/// One product layer: `arity_log` child bits under `parent_vars` sumcheck variables, the column
/// variables first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    arity_log: u8,
    parent_vars: u8,
}

impl Layer {
    pub const fn arity_log(self) -> u32 {
        self.arity_log as u32
    }

    pub const fn arity(self) -> usize {
        1 << self.arity_log
    }

    pub const fn parent_vars(self) -> usize {
        self.parent_vars as usize
    }

    /// The normalized round cofactor's degree: `arity` linear factors.
    pub const fn quotient_degree(self) -> usize {
        self.arity()
    }

    /// `A` values per round and the `A` child values.
    pub const fn sent_values(self) -> u64 {
        let arity = 1u64 << self.arity_log;
        arity * self.parent_vars as u64 + arity
    }
}

/// A forest of `2^column_log` product trees with `2^row_log` leaves each: arity-four layers, and
/// a binary top layer when `row_log` is odd.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "every field is a base-two logarithm, so every name ends in `_log`"
)]
pub struct TreeShape {
    row_log: u8,
    column_log: u8,
    /// 2 for every schedule; 1 only in the all-binary shape of the arity comparison.
    max_arity_log: u8,
}

impl TreeShape {
    const fn quaternary(row_log: u8, column_log: u8) -> Self {
        Self {
            row_log,
            column_log,
            max_arity_log: 2,
        }
    }

    /// The all-binary forest, the baseline of the arity comparison. No schedule uses it.
    #[cfg(any(test, feature = "test-utils"))]
    pub const fn binary(row_log: u8, column_log: u8) -> Self {
        Self {
            row_log,
            column_log,
            max_arity_log: 1,
        }
    }

    pub const fn row_log(self) -> u8 {
        self.row_log
    }

    pub const fn column_log(self) -> u8 {
        self.column_log
    }

    /// Layers from the root down; the leaf point has `row_log + column_log` coordinates.
    pub fn layers_top_down(self) -> impl Iterator<Item = Layer> {
        let top = self.row_log % self.max_arity_log;
        let arity_logs =
            std::iter::repeat_n(top, usize::from(top != 0)).chain(std::iter::repeat_n(
                self.max_arity_log,
                usize::from(self.row_log / self.max_arity_log),
            ));
        arity_logs.scan(self.column_log, |parent_vars, arity_log| {
            let layer = Layer {
                arity_log,
                parent_vars: *parent_vars,
            };
            *parent_vars += arity_log;
            Some(layer)
        })
    }

    /// Child-bit counts from the leaves up, as the witness is built.
    pub fn arity_logs_bottom_up(self) -> Vec<u32> {
        let mut arity_logs = self
            .layers_top_down()
            .map(Layer::arity_log)
            .collect::<Vec<_>>();
        arity_logs.reverse();
        arity_logs
    }

    /// The forest's compressed round and child values.
    pub fn sent_values(self) -> u64 {
        self.layers_top_down().map(Layer::sent_values).sum()
    }

    /// GKR rounds: one per parent variable of every layer.
    pub fn rounds(self) -> u64 {
        self.layers_top_down()
            .map(|layer| u64::from(layer.parent_vars))
            .sum()
    }

    /// GKR layers, `ceil(row_log / 2)` at arity four.
    pub fn layer_count(self) -> u64 {
        u64::from(self.row_log.div_ceil(self.max_arity_log))
    }
}

/// A level chain that P5 admitted under a version: each nonterminal level's partial table is
/// the next level's input, and only the last level is terminal. The empty chain is an absent
/// integer family, which skips the whole prelude.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "(u8, Vec<u8>)", into = "(u8, Vec<u8>)")]
pub struct Levels {
    levels: Vec<Level>,
}

impl From<Levels> for (u8, Vec<u8>) {
    fn from(levels: Levels) -> Self {
        let n = levels.first().map_or(0, |level| level.n());
        let rows = levels.levels.into_iter().map(|level| level.r()).collect();
        (n, rows)
    }
}

impl TryFrom<(u8, Vec<u8>)> for Levels {
    type Error = PlanError;

    fn try_from((n, rows): (u8, Vec<u8>)) -> Result<Self, Self::Error> {
        if rows.is_empty() {
            return if n == 0 {
                Ok(Self::absent())
            } else {
                Err(PlanError::NoSchedule)
            };
        }
        Self::chain(n, &rows, &BitzVersion::DEFAULT)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests use fixed registered geometry")]
mod serialization_tests {
    use super::{Level, Levels};

    // keep: (e) Registered level encodings reject invalid chains
    #[test]
    fn registered_levels_preserve_chain_admission() {
        let levels: Levels = serde_json::from_str("[9,[8,8]]").unwrap();
        assert_eq!(
            levels.as_slice(),
            &[Level::new(9, 8, false), Level::new(8, 8, true)]
        );
        assert_eq!(serde_json::to_string(&levels).unwrap(), "[9,[8,8]]");
        for invalid in ["[9,[7,8]]", "[37,[12]]", "[9,[0]]", "[1,[]]"] {
            assert!(serde_json::from_str::<Levels>(invalid).is_err());
        }
        assert!(serde_json::from_str::<Levels>("[0,[]]").unwrap().is_empty());
    }
}

impl Levels {
    /// The chain from a first level of `2^n` bits with the row exponents `rows`, or
    /// [`PlanError::NoSchedule`] when a level breaks P5 or the version's row cap, and
    /// [`PlanError::LayoutTooLarge`] when `n` exceeds the version's `log_n_max`.
    pub(super) fn chain(n: u8, rows: &[u8], version: &BitzVersion) -> Result<Self, PlanError> {
        let levels = checked_levels(n, rows.iter().copied(), version)?.collect::<Result<_, _>>()?;
        Ok(Self { levels })
    }

    /// A chain for tests and benchmarks that need a given schedule rather than the planner's
    /// choice, under the same admission as the planner's output.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn checked(n: u8, rows: &[u8], version: &BitzVersion) -> Result<Self, PlanError> {
        version.check()?;
        Self::chain(n, rows, version)
    }

    /// The absent integer family.
    pub const fn absent() -> Self {
        Self { levels: Vec::new() }
    }

    pub fn as_slice(&self) -> &[Level] {
        &self.levels
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    pub fn first(&self) -> Option<Level> {
        self.levels.first().copied()
    }

    pub fn terminal(&self) -> Option<Level> {
        self.levels.last().copied()
    }

    /// Whether every level's partials fit 128 bits: `q < 2^(128 - r_max)` (5), so
    /// `R lift(a) < 2^128` for every row.
    pub fn admits_modulus(&self, q: u128) -> bool {
        let r_max = self.levels.iter().map(|level| level.r).max();
        r_max.is_none_or(|r| q >> (128 - u32::from(r)) == 0)
    }

    /// H values of the whole exponent proof, excluding nonces and disclosed partials.
    pub fn sent_values(&self) -> u64 {
        Batch::new(self).sent_values()
    }

    /// The auxiliary payload: nonterminal partial tables in level order, each `2^(c+7)`
    /// bits with the bit position as its low seven coordinates, in one power-of-two capacity
    /// (P6).
    pub fn aux_layout(&self) -> AuxLayout {
        let mut offset = 0u64;
        let tables = self
            .levels
            .iter()
            .filter_map(|level| level.partial_log())
            .map(|log_bits| {
                let table = AuxTable { offset, log_bits };
                offset += 1 << log_bits;
                table
            })
            .collect::<Vec<_>>();
        let capacity_log = tables
            .first()
            .map(|first| aux_log_capacity(first.log_bits, tables.len() > 1));
        AuxLayout {
            tables,
            capacity_log,
        }
    }
}

fn checked_levels(
    n: u8,
    rows: impl ExactSizeIterator<Item = u8>,
    version: &BitzVersion,
) -> Result<impl Iterator<Item = Result<Level, PlanError>>, PlanError> {
    if n > version.log_n_max {
        return Err(PlanError::LayoutTooLarge {
            needed: n,
            limit: version.log_n_max,
        });
    }
    let len = rows.len();
    if len > max_levels(n) {
        return Err(PlanError::NoSchedule);
    }
    let r_cap = version.r_log_cap;
    Ok(rows.enumerate().scan(n, move |next, (index, r)| {
        let level = Level::new(*next, r, index + 1 == len);
        if !level.admitted(r_cap) {
            return Some(Err(PlanError::NoSchedule));
        }
        *next = level.partial_log().unwrap_or(*next);
        Some(Ok(level))
    }))
}

/// Auxiliary capacity key for a candidate's strictly decreasing partial tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct AuxTables {
    pub first: u8,
    pub multi: bool,
}

impl AuxTables {
    pub(super) const fn log_capacity(self) -> u8 {
        aux_log_capacity(self.first, self.multi)
    }
}

/// P5 geometry for the exhaustive schedule test.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CandidateGeometry {
    pub max_r: u8,
    pub aux: Option<AuxTables>,
    pub live_bits: u64,
}

#[cfg(test)]
impl CandidateGeometry {
    pub(super) fn new(
        n: u8,
        rows: impl ExactSizeIterator<Item = u8>,
        version: &BitzVersion,
    ) -> Result<Self, PlanError> {
        let levels = u8::try_from(rows.len()).map_err(|_| PlanError::Overflow)?;
        if levels == 0 {
            return Err(PlanError::NoSchedule);
        }
        let mut geometry = Self {
            max_r: 0,
            aux: None,
            live_bits: 0,
        };
        let mut max_columns = 0;
        for level in checked_levels(n, rows, version)? {
            let level = level?;
            let columns = level.column_log();
            geometry.max_r = geometry.max_r.max(level.r());
            max_columns = max_columns.max(columns);
            if let Some(partial) = level.partial_log() {
                let tables = geometry.aux.get_or_insert(AuxTables {
                    first: partial,
                    multi: false,
                });
                tables.multi |= partial != tables.first;
                let bits = 1u64
                    .checked_shl(u32::from(partial))
                    .ok_or(PlanError::Overflow)?;
                geometry.live_bits = geometry
                    .live_bits
                    .checked_add(bits)
                    .ok_or(PlanError::Overflow)?;
            }
        }
        let batch = BatchGeometry::new(geometry.max_r, max_columns, usize::from(levels));
        if batch.variables() >= u64::BITS as usize {
            return Err(PlanError::Overflow);
        }
        Ok(geometry)
    }
}

/// P6's capacity of the auxiliary root: the partial tables strictly decrease, so the first
/// table's `2^first` bits fill it alone, and more than one table fits in `2^(first+1)`.
pub(super) const fn aux_log_capacity(first: u8, more: bool) -> u8 {
    if more {
        first + 1
    } else {
        first
    }
}

/// One nonterminal level's partial bits inside the auxiliary payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxTable {
    offset: u64,
    log_bits: u8,
}

impl AuxTable {
    /// Bit offset in the payload.
    pub const fn offset(self) -> u64 {
        self.offset
    }

    pub const fn log_bits(self) -> u8 {
        self.log_bits
    }
}

/// Bit offsets of every nonterminal table and the payload capacity; no capacity when every
/// partial is disclosed and nothing is committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxLayout {
    tables: Vec<AuxTable>,
    capacity_log: Option<u8>,
}

impl AuxLayout {
    pub fn tables(&self) -> &[AuxTable] {
        &self.tables
    }

    pub const fn capacity_log(&self) -> Option<u8> {
        self.capacity_log
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "literal schedules")]
mod tests {
    use super::{AuxTable, Levels, TreeShape, P1_LOG_N_LIMIT};
    use crate::bitz::plan::{BitzVersion, PlanError};

    fn chain(n: u8, rows: &[u8]) -> Result<Levels, PlanError> {
        Levels::checked(n, rows, &BitzVersion::DEFAULT)
    }

    // keep: (e) P5 rejects invalid level chains and exponents
    #[test]
    fn chains_follow_rule_p5_and_the_version_caps() {
        let levels = chain(20, &[10, 9]).unwrap();
        let ns = levels.as_slice().iter().map(|l| l.n()).collect::<Vec<_>>();
        assert_eq!(ns, [20, 17]);
        assert!(levels.terminal().unwrap().is_terminal());
        assert!(!levels.first().unwrap().is_terminal());
        // A nonterminal level must shrink the next table.
        assert_eq!(chain(20, &[7, 10]), Err(PlanError::NoSchedule));
        // r above the version cap, and above the implementation maximum.
        let capped = BitzVersion {
            r_log_cap: 10,
            ..BitzVersion::DEFAULT
        };
        assert_eq!(
            Levels::checked(20, &[11], &capped),
            Err(PlanError::NoSchedule)
        );
        assert!(Levels::checked(20, &[10], &capped).is_ok());
        assert_eq!(chain(20, &[13]), Err(PlanError::NoSchedule));
        // n above the version's (and the implementation's) maximum.
        assert_eq!(
            chain(37, &[12]),
            Err(PlanError::LayoutTooLarge {
                needed: 37,
                limit: 36
            })
        );
        assert!(matches!(
            Levels::checked(
                P1_LOG_N_LIMIT + 1,
                &[12],
                &BitzVersion {
                    log_n_max: P1_LOG_N_LIMIT + 1,
                    ..BitzVersion::DEFAULT
                }
            ),
            Err(PlanError::InvalidVersion(_))
        ));
        assert!(chain(20, &[]).unwrap().is_empty());
    }

    // keep: (d) Auxiliary table offsets follow exponent-level order
    #[test]
    fn aux_layout_concatenates_nonterminal_tables() {
        let layout = chain(24, &[10, 10, 9]).unwrap().aux_layout();
        assert_eq!(
            layout.tables(),
            [
                AuxTable {
                    offset: 0,
                    log_bits: 21
                },
                AuxTable {
                    offset: 1 << 21,
                    log_bits: 18
                }
            ]
        );
        assert_eq!(layout.capacity_log(), Some(22));
        assert_eq!(chain(16, &[8]).unwrap().aux_layout().capacity_log(), None);
        assert_eq!(
            chain(16, &[8, 9]).unwrap().aux_layout().capacity_log(),
            Some(15)
        );
    }

    // keep: (e) The largest row exponent bounds the admissible modulus
    #[test]
    fn modulus_bound_follows_the_largest_row_exponent() {
        let levels = chain(24, &[10, 12]).unwrap();
        assert!(levels.admits_modulus((1 << 116) - 1));
        assert!(!levels.admits_modulus(1 << 116));
    }

    // keep: (c) Binary trees have one layer per row bit and one round per parent variable
    #[test]
    fn binary_tree_layers_and_rounds_match_the_geometry() {
        let shape = TreeShape::binary(5, 8);
        assert_eq!(
            (shape.layer_count(), shape.rounds()),
            (5, (8..13).sum::<u64>())
        );
    }
}
