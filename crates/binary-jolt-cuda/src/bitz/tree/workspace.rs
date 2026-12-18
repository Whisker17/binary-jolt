use super::{blocks_for, pattern_rounds, BitzTreeError, Layer, MAX_BLOCKS, TABLE_LOG};

/// Sizes are in F128 elements until admission.
#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) level: u32,
    pub(super) layer: Layer,
}

pub(super) enum RoundGrid {
    Pairs { blocks: u32 },
    BucketTiles(u64),
}

impl RoundGrid {
    pub(super) fn blocks(&self) -> u64 {
        match *self {
            Self::Pairs { blocks } => u64::from(blocks),
            Self::BucketTiles(tiles) => tiles.min(MAX_BLOCKS),
        }
    }
}

pub(super) enum BindKind {
    Pattern,
    Materialize,
    Dense,
}

pub(super) struct BindTransition {
    pub(super) kind: BindKind,
    pub(super) output: usize,
    pub(super) patterns: Option<usize>,
}

/// One u64 per four adjacent children across sixteen columns.
pub(super) struct LeafStripes {
    pub(super) words: u64,
}

impl LeafStripes {
    pub(super) const VIEW: u64 = 2;
    pub(super) const COLUMN_LOG: u64 = 4;

    pub(super) fn new(rows: u64, columns: u64) -> Option<Self> {
        let bits = rows.checked_mul(columns)?;
        // A shuffle tile spans sixteen groups. For small layers the four
        // consumers save too little traffic to justify a separate launch.
        (rows.is_power_of_two()
            && rows >= 64
            && columns.is_power_of_two()
            && pattern_rounds(0, columns.trailing_zeros()) == Self::COLUMN_LOG as usize
            && bits >= 1 << 24)
            .then_some(Self { words: bits / 64 })
    }

    pub(super) fn fields(&self) -> u64 {
        self.words.div_ceil(2)
    }
}

impl Geometry {
    pub(super) fn new(
        row_log: u32,
        column_log: u32,
        level: u32,
        layer: Layer,
    ) -> Result<Self, BitzTreeError> {
        let vars = row_log
            .checked_sub(
                level
                    .checked_add(layer.arity_log())
                    .ok_or(BitzTreeError::Geometry)?,
            )
            .and_then(|log| log.checked_add(column_log))
            .ok_or(BitzTreeError::Geometry)?;
        let rows = 1usize.checked_shl(row_log).ok_or(BitzTreeError::Geometry)?;
        let columns = 1usize
            .checked_shl(column_log)
            .ok_or(BitzTreeError::Geometry)?;
        if vars as usize != layer.parent_vars()
            || rows.checked_mul(columns).is_none()
            || rows.checked_mul(32).is_none()
        {
            return Err(BitzTreeError::Geometry);
        }
        Ok(Self {
            rows,
            columns,
            level,
            layer,
        })
    }

    pub(super) fn subset(self) -> (usize, usize, usize) {
        let width = 1usize << self.level.min(TABLE_LOG);
        let blocks = self.rows / width;
        (width, blocks, blocks * (1 << width))
    }

    pub(super) fn dense(self) -> usize {
        (self.rows >> self.level) * self.columns
    }

    pub(super) fn round(
        self,
        bound: usize,
        packed: bool,
    ) -> Result<(usize, RoundGrid), BitzTreeError> {
        let vars = self.layer.parent_vars();
        let (inner, _) = equality_split(vars, bound).ok_or(BitzTreeError::Bound)?;
        let remaining = vars - bound - 1;
        let arity = self.layer.arity();
        let buckets = packed
            && self.level == 0
            && bound == 0
            && inner.min(self.columns / 2) >= (1 << (2 * arity)) / 4;
        let grid = if buckets {
            RoundGrid::BucketTiles(bucket_units(
                (self.rows / arity) as u64,
                (self.columns / 2) as u64,
                inner as u64,
            ))
        } else {
            RoundGrid::Pairs {
                blocks: blocks_for(1u64 << remaining)?,
            }
        };
        Ok((inner, grid))
    }

    pub(super) fn packed_rounds(self) -> Option<usize> {
        let rounds = pattern_rounds(self.level, self.columns.trailing_zeros());
        (rounds != 0).then_some(rounds)
    }

    pub(super) fn stripes(self, patterns: Option<usize>) -> Option<LeafStripes> {
        if self.level != 0 || self.layer.arity() != 4 || patterns.is_none() {
            return None;
        }
        LeafStripes::new(self.rows as u64, self.columns as u64)
    }

    pub(super) fn bind_transition(
        self,
        bound: usize,
        current: usize,
        patterns: Option<usize>,
    ) -> Result<BindTransition, BitzTreeError> {
        if bound >= self.layer.parent_vars() {
            return Err(BitzTreeError::Bound);
        }

        let (kind, output, patterns) = match patterns {
            Some(rounds) if bound + 1 < rounds => {
                let entries = 1 << ((1usize << self.level) << bound);
                let output = current
                    .checked_mul(entries)
                    .ok_or(BitzTreeError::Geometry)?;
                (BindKind::Pattern, output, patterns)
            }
            Some(_) => (BindKind::Materialize, self.dense() >> (bound + 1), None),
            None => (BindKind::Dense, current / 2, None),
        };
        Ok(BindTransition {
            kind,
            output,
            patterns,
        })
    }

    /// Packed transitions alternate banks. The first dense bind of shared
    /// root columns creates an exclusive table, and subsequent binds reuse it.
    pub(super) fn resident(
        self,
        initial: usize,
        mut patterns: Option<usize>,
        owned: bool,
    ) -> Result<Resident, BitzTreeError> {
        let vars = self.layer.parent_vars();
        let stripes = self.stripes(patterns);
        let mut banks = [0; 2];
        let mut current = initial;
        for bound in 0..vars.saturating_sub(1) {
            let transition = self.bind_transition(bound, current, patterns)?;
            if !matches!(transition.kind, BindKind::Dense) || (!owned && bound == 0) {
                banks[bound % 2] = banks[bound % 2].max(transition.output);
            }
            current = transition.output;
            patterns = transition.patterns;
        }
        let reuse = owned && banks[1] != 0 && banks[1] <= initial;
        if reuse {
            banks[1] = 0;
        }
        Ok(Resident {
            equality: equality_offset(vars, vars).ok_or(BitzTreeError::Geometry)?,
            banks,
            reuse,
            stripes,
        })
    }
}

pub(super) struct Resident {
    pub(super) equality: usize,
    pub(super) banks: [usize; 2],
    pub(super) reuse: bool,
    pub(super) stripes: Option<LeafStripes>,
}

fn equality_halves(variables: usize) -> Option<(usize, usize)> {
    let table = |log: usize| 1usize.checked_shl(u32::try_from(log).ok()?);
    Some((table(variables.div_ceil(2))?, table(variables / 2)?))
}

/// Split a root table only when the two halves need fewer fields.
pub(super) fn root_equality_split(columns: u64) -> Option<(u64, u64)> {
    if columns <= 4 || !columns.is_power_of_two() {
        return None;
    }
    let (inner, outer) = equality_halves(columns.ilog2() as usize)?;
    Some((inner as u64, outer as u64))
}

/// Round `bound` weights its pairs by an inner table over the low half of
/// the remaining coordinates and an outer table over the rest.
pub(super) fn equality_split(vars: usize, bound: usize) -> Option<(usize, usize)> {
    equality_halves(vars.checked_sub(bound.checked_add(1)?)?)
}

/// Tile up to four adjacent groups and split their columns where a group's
/// outer equality weight changes. All three counts are positive powers of two.
pub(super) fn bucket_units(groups: u64, pairs: u64, inner: u64) -> u64 {
    groups.div_ceil(4) * (pairs / inner.min(pairs))
}

/// The start of round `bound`'s tables when every round's tables are laid
/// out in round order; `bound = vars` gives the total.
pub(super) fn equality_offset(vars: usize, bound: usize) -> Option<usize> {
    (0..bound).try_fold(0usize, |offset, round| {
        let (inner, outer) = equality_split(vars, round)?;
        offset.checked_add(inner)?.checked_add(outer)
    })
}
