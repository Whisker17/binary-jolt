//! Explicit schedules for nonproduction tests, carrying no soundness claim.

use super::{Level, LevelKind, OpeningParameters, Queries, Schedule};
use crate::commitment::BitsGeometry;
use crate::grinding::GrindBits;
use crate::whir::error::{try_vec, WhirError, WhirPart};
use crate::whir::join_schedule::JoinSchedule;

fn cap_grinding(site: Option<GrindBits>, cap: GrindBits) -> Option<GrindBits> {
    site.map(|bits| if bits.get() > cap.get() { cap } else { bits })
}

impl Schedule {
    /// Test schedule with the same geometry and grind sites at lower difficulty.
    pub fn with_grinding_cap(mut self, cap: GrindBits) -> Self {
        for level in &mut self.levels {
            level.grind_bits = cap_grinding(level.grind_bits, cap);
            level.next_batch_grind_bits = cap_grinding(level.next_batch_grind_bits, cap);
            for bits in &mut level.fold_grind_bits {
                *bits = cap_grinding(*bits, cap);
            }
        }
        self.parameters.bridge_grind_bits = cap_grinding(self.parameters.bridge_grind_bits, cap);
        for bits in &mut self.parameters.closing_grind_bits {
            *bits = cap_grinding(*bits, cap);
        }
        self
    }

    /// Explicit test schedule with chain validation, carrying no soundness claim.
    /// Dimensions, rates and query counts may differ from production parameters;
    /// leaf sizes and allocation lengths must still be representable.
    pub fn from_levels(
        geometry: BitsGeometry,
        levels: &[(usize, usize, usize, Queries, Option<GrindBits>)],
    ) -> Result<Self, WhirError> {
        if levels.is_empty() {
            return Err(WhirError::Shape {
                part: WhirPart::Levels,
                expected: 1,
                actual: 0,
            });
        }
        let mu = geometry
            .log_rows
            .checked_add(1)
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Rounds,
            })?;
        let mut remaining = mu;
        let mut result = try_vec(WhirPart::Levels, levels.len())?;
        for &(k, c, d, queries, grind_bits) in levels {
            let actual = k.checked_add(c).ok_or(WhirError::LengthOverflow {
                part: WhirPart::Rounds,
            })?;
            if actual != remaining {
                return Err(WhirError::Shape {
                    part: WhirPart::Rounds,
                    expected: remaining,
                    actual,
                });
            }
            result.push(Level::new(k, c, d, queries, grind_bits, 16)?);
            if let Some(level) = result.last_mut() {
                level.fold_grind_bits = vec![None; k];
            }
            remaining = c;
        }
        Ok(Self {
            mu,
            res: remaining,
            levels: result,
            parameters: OpeningParameters {
                bridge_grind_bits: None,
                closing_grind_bits: vec![None; remaining],
            },
        })
    }

    /// Sets protected sites on a synthetic schedule after checking round counts.
    pub fn with_level_grinding(
        mut self,
        index: usize,
        fold_bits: Vec<Option<GrindBits>>,
        batch_bits: Option<GrindBits>,
    ) -> Result<Self, WhirError> {
        let level = self
            .levels
            .get_mut(index)
            .ok_or(WhirError::InvalidSchedule { level: index })?;
        if fold_bits.len() != level.k {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: level.k,
                actual: fold_bits.len(),
            });
        }
        level.fold_grind_bits = fold_bits;
        level.next_batch_grind_bits = batch_bits;
        Ok(self)
    }

    /// Makes a synthetic level Johnson: affine folds and `k` overflow
    /// coefficients, with the Johnson geometry `k ≤ K` and `K + k < n`.
    pub fn with_johnson_level(mut self, index: usize) -> Result<Self, WhirError> {
        let level = self
            .levels
            .get_mut(index)
            .ok_or(WhirError::InvalidSchedule { level: index })?;
        let fits = level.c < usize::BITS as usize
            && level.d < usize::BITS as usize
            && level.k <= 1 << level.c
            && (1usize << level.c) + level.k < 1 << level.d;
        if !fits {
            return Err(WhirError::InvalidSchedule { level: index });
        }
        level.kind = LevelKind::Johnson;
        Ok(self)
    }

    /// Synthetic configuration for nonproduction sampling and phase tests.
    pub fn from_levels_with_parameters(
        geometry: BitsGeometry,
        levels: &[(usize, usize, usize, Queries, Option<GrindBits>)],
        parameters: OpeningParameters,
    ) -> Result<Self, WhirError> {
        let mut schedule = Self::from_levels(geometry, levels)?;
        if parameters.closing_grind_bits.len() != schedule.res {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: schedule.res,
                actual: parameters.closing_grind_bits.len(),
            });
        }
        schedule.parameters = parameters;
        Ok(schedule)
    }
}

impl JoinSchedule {
    /// Test join with the same entrances, tail geometry and grind sites.
    pub fn with_grinding_cap(mut self, cap: GrindBits) -> Self {
        self.trace = self.trace.with_grinding_cap(cap);
        self.tail = self.tail.with_grinding_cap(cap);
        self.bridge = cap_grinding(self.bridge, cap);
        self.gq = cap_grinding(self.gq, cap);
        self.gb = cap_grinding(self.gb, cap);
        self
    }
}
