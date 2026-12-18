//! The compact shared record table: a live prefix, a periodic tail, and the
//! folds every consumer shares.

use super::prefix::{fold_pair, SharedPrefix};
use super::{RecordKernelError, SERIAL_ROWS, ZERO};
use jolt_field::F128;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

/// One compact table shared by all record members. The finite live prefix is
/// followed by a power-of-two periodic tail; neither excluded coordinates nor
/// repeated padding rows occupy storage. Consumers share active folds; retained
/// challenges also permit independent endpoint inspection in member order.
#[derive(Clone)]
pub struct SharedRecordTable(Arc<Mutex<SharedTableState>>);

struct SharedTableState {
    variables: usize,
    initial: Option<Arc<SharedLevel>>,
    head: Arc<SharedLevel>,
    levels: Vec<Weak<SharedLevel>>,
    challenges: Vec<F128>,
    tensor: Option<(SharedRecordTable, SharedRecordTable, usize)>,
}
impl SharedTableState {
    /// Checks that `current` is this table's level at `coordinate` and that
    /// `challenge` agrees with any earlier bind there, then returns the live
    /// next level if a consumer already folded it.
    fn next(
        &self,
        coordinate: usize,
        challenge: F128,
        current: &SharedLevel,
    ) -> Result<Option<Arc<SharedLevel>>, RecordKernelError> {
        if let Some(&previous) = self.challenges.get(coordinate) {
            if previous != challenge {
                return Err(RecordKernelError::SharedChallenge { coordinate });
            }
        }
        if coordinate > self.challenges.len()
            || coordinate >= self.variables
            || current.size != 1usize << (self.variables - coordinate)
        {
            return Err(RecordKernelError::SharedState);
        }
        Ok(self.levels.get(coordinate + 1).and_then(Weak::upgrade))
    }
}
type CachedSums = BTreeMap<(usize, usize), Arc<Vec<F128>>>;
pub(super) struct SharedLevel {
    pub(super) size: usize,
    pub(super) prefix: SharedPrefix,
    pub(super) period: Vec<F128>,
    sums: Mutex<CachedSums>,
    zero: OnceLock<bool>,
    pub(super) tensor: Option<(Arc<SharedLevel>, Arc<SharedLevel>)>,
}
/// An immutable level of a shared record table.
#[derive(Clone, Copy)]
pub struct SharedLevelView<'a>(&'a SharedLevel);

/// The retained representation of the level. Indexed prefixes decode through
/// their lookup. Tensor levels fold their two factors independently, low first.
pub enum SharedLevelStorage<'a> {
    Dense(&'a [F128]),
    Indexed {
        indices: &'a [u8],
        lookup: &'a [F128],
    },
    Tensor {
        low: SharedLevelView<'a>,
        high: SharedLevelView<'a>,
    },
}

impl<'a> SharedLevelView<'a> {
    pub(super) fn new(level: &'a SharedLevel) -> Self {
        Self(level)
    }

    /// Equal for consumers of the same level, including factors of tensor
    /// tables. Use only while the level is retained.
    pub fn identity(self) -> usize {
        std::ptr::from_ref(self.0).addr()
    }

    pub fn row_count(self) -> usize {
        self.0.size
    }

    /// The tail after a dense or indexed prefix. Its period divides the domain.
    pub fn period(self) -> &'a [F128] {
        &self.0.period
    }

    pub fn storage(self) -> SharedLevelStorage<'a> {
        if let Some((low, high)) = &self.0.tensor {
            return SharedLevelStorage::Tensor {
                low: Self(low),
                high: Self(high),
            };
        }
        match &self.0.prefix {
            SharedPrefix::Dense(values) => SharedLevelStorage::Dense(values),
            SharedPrefix::Indexed { indices, lookup } => {
                SharedLevelStorage::Indexed { indices, lookup }
            }
        }
    }
}

impl SharedLevel {
    #[inline]
    pub(super) fn at(&self, index: usize) -> F128 {
        if let Some((low, high)) = &self.tensor {
            return low.at(index & (low.size - 1)) * high.at(index / low.size);
        }
        self.prefix
            .get(index)
            .unwrap_or_else(|| self.period[index & (self.period.len() - 1)])
    }
    pub(super) fn is_zero(&self) -> bool {
        *self.zero.get_or_init(|| {
            if let Some((low, high)) = &self.tensor {
                return low.is_zero() || high.is_zero();
            }
            let suffix = self.size - self.prefix.len();
            self.prefix.is_zero()
                && self.period[self.period.len().saturating_sub(suffix)..]
                    .iter()
                    .all(|&value| value == ZERO)
        })
    }
    fn fold(&self, challenge: F128) -> Self {
        if self.zero.get() == Some(&true) {
            return Self {
                size: self.size / 2,
                prefix: SharedPrefix::Dense(Vec::new()),
                period: vec![ZERO],
                sums: Mutex::new(BTreeMap::new()),
                zero: OnceLock::from(true),
                tensor: None,
            };
        }
        let period = if self.period.len() == 1 {
            self.period.clone()
        } else {
            let (pairs, _) = self.period.as_chunks::<2>();
            pairs
                .iter()
                .map(|pair| fold_pair(*pair, challenge))
                .collect()
        };
        Self {
            size: self.size / 2,
            prefix: self.prefix.fold(challenge, &self.period),
            period,
            sums: Mutex::new(BTreeMap::new()),
            zero: OnceLock::new(),
            tensor: None,
        }
    }
    /// `Σ_{row ≥ start, row ≡ lane mod lanes} self[row]` for each lane, cached
    /// per level. The scan runs outside the cache lock, so a worker that steals
    /// another consumer's job during it never waits on this level.
    pub(super) fn sums(
        &self,
        start: usize,
        lanes: usize,
    ) -> Result<Arc<Vec<F128>>, RecordKernelError> {
        if let Some(sums) = self.cache()?.get(&(start, lanes)) {
            return Ok(Arc::clone(sums));
        }
        let sums = Arc::new(self.scan(start, lanes)?);
        Ok(Arc::clone(
            self.cache()?.entry((start, lanes)).or_insert(sums),
        ))
    }
    fn cache(&self) -> Result<MutexGuard<'_, CachedSums>, RecordKernelError> {
        self.sums.lock().map_err(|_| RecordKernelError::SharedState)
    }
    fn scan(&self, start: usize, lanes: usize) -> Result<Vec<F128>, RecordKernelError> {
        let mut sums = vec![ZERO; lanes];
        if let Some((low, high)) = self
            .tensor
            .as_ref()
            .filter(|(low, _)| start.is_multiple_of(low.size))
        {
            if lanes <= low.size {
                let high_sum = high.sums(start / low.size, 1)?[0];
                for row in 0..low.size {
                    sums[row & (lanes - 1)] += low.at(row) * high_sum;
                }
            } else {
                let high_sums = high.sums(start / low.size, lanes / low.size)?;
                for (lane, &weight) in high_sums.iter().enumerate() {
                    for row in 0..low.size {
                        sums[lane * low.size + row] = weight * low.at(row);
                    }
                }
            }
        } else if self.size - start.min(self.size) < SERIAL_ROWS {
            for row in start..self.size {
                sums[row & (lanes - 1)] += self.at(row);
            }
        } else {
            let blocks = (self.size - start).div_ceil(lanes);
            sums = (0..blocks)
                .into_par_iter()
                .with_min_len(SERIAL_ROWS.div_ceil(lanes))
                .fold(
                    || vec![ZERO; lanes],
                    |mut sums, block| {
                        let first = start + block * lanes;
                        for row in first..(first + lanes).min(self.size) {
                            sums[row & (lanes - 1)] += self.at(row);
                        }
                        sums
                    },
                )
                .reduce(
                    || vec![ZERO; lanes],
                    |mut left, right| {
                        for (left, right) in left.iter_mut().zip(right) {
                            *left += right;
                        }
                        left
                    },
                );
        }
        Ok(sums)
    }
}
/// A shared-table bind that a consumer's next round performs: `table` at
/// `coordinate` from its level `current`.
pub(super) struct SharedBind {
    table: SharedRecordTable,
    coordinate: usize,
    current: Arc<SharedLevel>,
}
/// A table bind before tensor decomposition. A tensor's low factor owns the
/// bind while the coordinate is in its low variables.
pub struct SharedBindView<'a> {
    pub table: usize,
    pub coordinate: usize,
    pub current: SharedLevelView<'a>,
}

/// Levels folded ahead of their consumers. A table holds the levels below its
/// head weakly, so the caller keeps these until every consumer has bound.
pub struct SharedFolds {
    levels: Vec<Arc<SharedLevel>>,
}
impl SharedFolds {
    /// The distinct factor levels produced by the bind.
    pub fn levels(&self) -> impl ExactSizeIterator<Item = SharedLevelView<'_>> {
        self.levels.iter().map(|level| SharedLevelView(level))
    }
}

impl SharedBind {
    pub(super) fn new(
        table: SharedRecordTable,
        coordinate: usize,
        current: Arc<SharedLevel>,
    ) -> Self {
        Self {
            table,
            coordinate,
            current,
        }
    }
    pub(super) fn device_view(&self) -> SharedBindView<'_> {
        SharedBindView {
            table: Arc::as_ptr(&self.table.0).addr(),
            coordinate: self.coordinate,
            current: SharedLevelView(&self.current),
        }
    }

    /// The factor bind that does the folding: a tensor level's own bind only
    /// pairs its factors' levels.
    fn leaf(mut self) -> Result<Self, RecordKernelError> {
        loop {
            let tensor = self.table.lock()?.tensor.clone();
            let Some((low, high, split)) = tensor else {
                return Ok(self);
            };
            let (low_current, high_current) =
                (self.current.tensor.as_ref()).ok_or(RecordKernelError::SharedState)?;
            self = if self.coordinate < split {
                Self::new(low, self.coordinate, Arc::clone(low_current))
            } else {
                Self::new(high, self.coordinate - split, Arc::clone(high_current))
            };
        }
    }
    fn key(&self) -> (usize, usize, usize) {
        (
            Arc::as_ptr(&self.table.0).addr(),
            self.coordinate,
            Arc::as_ptr(&self.current).addr(),
        )
    }
    /// Folds each distinct factor bind once, in parallel, so consumers that
    /// then bind concurrently find every level already installed.
    pub(super) fn fold_distinct(
        binds: Vec<Self>,
        challenge: F128,
    ) -> Result<SharedFolds, RecordKernelError> {
        let mut leaves = (binds.into_iter())
            .map(Self::leaf)
            .collect::<Result<Vec<_>, _>>()?;
        leaves.sort_unstable_by_key(Self::key);
        leaves.dedup_by_key(|bind| bind.key());
        let levels = (leaves.par_iter())
            .map(|bind| bind.table.bind(bind.coordinate, challenge, &bind.current))
            .collect::<Result<_, _>>()?;
        Ok(SharedFolds { levels })
    }
}
impl SharedRecordTable {
    /// A low-coordinate factor times a high-coordinate factor. Their own
    /// shared folds remain reusable by members with a shorter tail window.
    pub fn tensor(low: Self, high: Self) -> Result<Self, RecordKernelError> {
        if Arc::ptr_eq(&low.0, &high.0) {
            return Err(RecordKernelError::SharedState);
        }
        let low_variables = low.variables()?;
        let variables = low_variables + high.variables()?;
        if variables >= usize::BITS as usize {
            return Err(RecordKernelError::Rounds { rounds: variables });
        }
        let level = Arc::new(SharedLevel {
            size: 1usize << variables,
            prefix: SharedPrefix::Dense(Vec::new()),
            period: vec![ZERO],
            sums: Mutex::new(BTreeMap::new()),
            zero: OnceLock::new(),
            tensor: Some((low.level(0)?, high.level(0)?)),
        });
        Ok(Self::from_level(
            variables,
            level,
            Some((low, high, low_variables)),
        ))
    }
    /// Permit the initial table to expire after every existing consumer advances.
    /// Construct all members before calling this method: later [`super::RecordKernel::from_shared`]
    /// calls can fail once no consumer retains the initial level. Tensor factors
    /// receive the same permission. Fold challenges remain checked after expiry.
    pub fn release_initial(&self) -> Result<(), RecordKernelError> {
        let factors = {
            let mut state = self.lock()?;
            drop(state.initial.take());
            state
                .tensor
                .as_ref()
                .map(|(low, high, _)| (low.clone(), high.clone()))
        };
        if let Some((low, high)) = factors {
            low.release_initial()?;
            high.release_initial()?;
        }
        Ok(())
    }
    fn lock(&self) -> Result<MutexGuard<'_, SharedTableState>, RecordKernelError> {
        self.0.lock().map_err(|_| RecordKernelError::SharedState)
    }
    pub(super) fn variables(&self) -> Result<usize, RecordKernelError> {
        Ok(self.lock()?.variables)
    }
    pub(super) fn level(&self, bound: usize) -> Result<Arc<SharedLevel>, RecordKernelError> {
        let state = self.lock()?;
        if bound == state.challenges.len() {
            return Ok(Arc::clone(&state.head));
        }
        state
            .levels
            .get(bound)
            .and_then(Weak::upgrade)
            .ok_or(RecordKernelError::SharedState)
    }
    /// The level after binding `coordinate` to `challenge`, shared with every
    /// consumer that binds the same coordinate. The fold runs outside the
    /// table lock, so a worker that steals a sibling consumer's bind during it
    /// never waits on this table; a concurrent duplicate fold loses the race
    /// and is dropped.
    pub(super) fn bind(
        &self,
        coordinate: usize,
        challenge: F128,
        current: &Arc<SharedLevel>,
    ) -> Result<Arc<SharedLevel>, RecordKernelError> {
        let (variables, tensor) = {
            let state = self.lock()?;
            if let Some(next) = state.next(coordinate, challenge, current)? {
                return Ok(next);
            }
            (state.variables, state.tensor.clone())
        };
        let next = if let Some((low, high, split)) = tensor {
            let (low_current, high_current) = current
                .tensor
                .as_ref()
                .ok_or(RecordKernelError::SharedState)?;
            let factors = if coordinate < split {
                (
                    low.bind(coordinate, challenge, low_current)?,
                    Arc::clone(high_current),
                )
            } else {
                (
                    Arc::clone(low_current),
                    high.bind(coordinate - split, challenge, high_current)?,
                )
            };
            SharedLevel {
                size: 1usize << (variables - coordinate - 1),
                prefix: SharedPrefix::Dense(Vec::new()),
                period: vec![ZERO],
                sums: Mutex::new(BTreeMap::new()),
                zero: OnceLock::new(),
                tensor: Some(factors),
            }
        } else {
            current.fold(challenge)
        };
        let mut state = self.lock()?;
        if let Some(next) = state.next(coordinate, challenge, current)? {
            return Ok(next);
        }
        let next = Arc::new(next);
        if coordinate == state.challenges.len() {
            state.levels.push(Arc::downgrade(&next));
            state.challenges.push(challenge);
            state.head = Arc::clone(&next);
        } else {
            state.levels[coordinate + 1] = Arc::downgrade(&next);
        }
        Ok(next)
    }
    pub fn new(
        variables: usize,
        prefix: Vec<F128>,
        period: Vec<F128>,
    ) -> Result<Self, RecordKernelError> {
        Self::from_prefix(variables, SharedPrefix::Dense(prefix), period)
    }
    /// A finite prefix of lookup indices, followed by a periodic field tail.
    /// The lookup must contain 1..=256 values and every index must refer to it.
    pub fn indexed(
        variables: usize,
        indices: Vec<u8>,
        lookup: Vec<F128>,
        period: Vec<F128>,
    ) -> Result<Self, RecordKernelError> {
        if lookup.is_empty() || lookup.len() > 256 {
            return Err(RecordKernelError::PrefixLookup {
                actual: lookup.len(),
            });
        }
        if let Some((row, &index)) = indices
            .iter()
            .enumerate()
            .find(|(_, index)| usize::from(**index) >= lookup.len())
        {
            return Err(RecordKernelError::PrefixIndex {
                row,
                index,
                values: lookup.len(),
            });
        }
        Self::from_prefix(variables, SharedPrefix::Indexed { indices, lookup }, period)
    }
    fn from_prefix(
        variables: usize,
        prefix: SharedPrefix,
        period: Vec<F128>,
    ) -> Result<Self, RecordKernelError> {
        let size = 1usize
            .checked_shl(variables as u32)
            .filter(|_| variables < usize::BITS as usize)
            .ok_or(RecordKernelError::Rounds { rounds: variables })?;
        if prefix.len() > size || !period.len().is_power_of_two() || period.len() > size {
            return Err(RecordKernelError::Table {
                column: 0,
                expected: size,
                actual: prefix.len().max(period.len()),
            });
        }
        let level = Arc::new(SharedLevel {
            size,
            prefix,
            period,
            sums: Mutex::new(BTreeMap::new()),
            zero: OnceLock::new(),
            tensor: None,
        });
        Ok(Self::from_level(variables, level, None))
    }
    fn from_level(
        variables: usize,
        level: Arc<SharedLevel>,
        tensor: Option<(Self, Self, usize)>,
    ) -> Self {
        Self(Arc::new(Mutex::new(SharedTableState {
            variables,
            initial: Some(Arc::clone(&level)),
            levels: vec![Arc::downgrade(&level)],
            head: level,
            challenges: Vec::new(),
            tensor,
        })))
    }
}
