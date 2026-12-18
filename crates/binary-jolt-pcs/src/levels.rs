//! Requests for levels `1..` when the backend keeps the folded message
//! ([`LevelZeroQueries::keeps_affine_prefix`]). The backend encodes each later
//! oracle, answers its samples, induces the next weight and folds the next
//! level. PCS assembles the proof and advances the canonical transcript.
//! [`LevelZeroQueries::finish_level_zero`] exports the final folded message
//! and weight for closing or for combining joined entrances.
//!
//! [`LevelZeroQueries::keeps_affine_prefix`]: crate::backend::LevelZeroQueries::keeps_affine_prefix
//! [`LevelZeroQueries::finish_level_zero`]: crate::backend::LevelZeroQueries::finish_level_zero

mod join;
pub(crate) use join::Entrance;
pub use join::{JoinEncode, JoinInduction, JoinTail, JoinedLevels};

use crate::backend::OracleBinding;
use crate::induce::InductionPlan;
use crate::ntt::Encoder;
use crate::sample::SampleTables;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::params::Level;
use jolt_field::F128;

/// The flat transform constants of `encoder`: layer `l`'s `code_log - l - 1`
/// constants from offset `l (2 code_log - 1 - l) / 2`.
fn flat_bases(encoder: &Encoder<'_>) -> Result<Vec<F128>, WhirError> {
    Ok(encoder.layer_bases()?.concat())
}

/// Level `index`'s oracle: the backend encodes the folded message it holds
/// with [`Self::encoder`], builds the tree and returns the root. Later
/// queries of the level name [`Self::oracle_binding`]. Not `Clone`.
pub struct LevelEncode<'a> {
    oracle_binding: OracleBinding,
    index: usize,
    encoder: Encoder<'a>,
    bases: Vec<F128>,
}

impl<'a> LevelEncode<'a> {
    pub(crate) fn new(
        oracle_binding: OracleBinding,
        index: usize,
        encoder: Encoder<'a>,
    ) -> Result<Self, WhirError> {
        if index == 0 || oracle_binding.level() != index {
            return Err(WhirError::InvalidSchedule { level: index });
        }
        Ok(Self {
            bases: flat_bases(&encoder)?,
            oracle_binding,
            index,
            encoder,
        })
    }

    pub fn index(&self) -> usize {
        self.index
    }

    pub fn oracle_binding(&self) -> &OracleBinding {
        &self.oracle_binding
    }

    /// The level's checked encoder: `2^c` message positions of `lanes` lanes
    /// into `2^d` code positions, hashed under its suite.
    pub fn encoder(&self) -> &Encoder<'a> {
        &self.encoder
    }

    /// The encoder's [`Encoder::layer_bases`], flattened layer by layer.
    pub fn bases(&self) -> &[F128] {
        &self.bases
    }
}

/// The out-of-domain answers `ĝ(z_s)` of the folded message the backend
/// holds before level `index` begins: the unscaled split tables of the points
/// over its `2^c` values. Not `Clone`.
pub struct LevelSamples {
    index: usize,
    tables: SampleTables,
}

impl LevelSamples {
    pub(crate) fn new(
        index: usize,
        points: &[F128],
        message_log: usize,
    ) -> Result<Self, WhirError> {
        let tables = SampleTables::answers(points, message_log)?;
        if tables.count() != points.len() || tables.len().trailing_zeros() as usize != message_log {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: points.len(),
                actual: tables.count(),
            });
        }
        Ok(Self { index, tables })
    }

    pub fn index(&self) -> usize {
        self.index
    }

    pub fn tables(&self) -> &SampleTables {
        &self.tables
    }
}

/// Level `index`'s start on the backend: add the induced weight of the
/// previous level's queries and samples to the held weight, then reduce the
/// first affine round's record. The query part is the one-lane transpose of
/// [`Self::coefficients`] placed at [`Self::positions`] over a domain of
/// `2^code_log` entries, summed over its `2^code_log / 2^message_log` cosets;
/// the sample part adds `Σ_s low[s][t mod low_len]·high[s][t / low_len]` at
/// entry `t`. Not `Clone`.
pub struct LevelInduction {
    index: usize,
    positions: Vec<u64>,
    coefficients: Vec<F128>,
    message_log: usize,
    code_log: usize,
    bases: Vec<F128>,
    samples: SampleTables,
    rounds: usize,
    fold_log: usize,
}

impl LevelInduction {
    pub(crate) fn new(
        index: usize,
        plan: InductionPlan<'_, '_>,
        level: &Level,
    ) -> Result<Self, WhirError> {
        let (encoder, positions, samples, mut coefficients) = plan.into_parts();
        let samples = SampleTables::new(&samples)?;
        if level.k == 0
            || level.c.checked_add(level.k) != Some(encoder.message_log())
            || (!samples.is_empty() && samples.len() != encoder.message_len())
        {
            return Err(WhirError::InvalidSchedule { level: index });
        }
        let overflow = WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        };
        let positions = positions
            .iter()
            .map(|&position| u64::try_from(position).map_err(|_| overflow.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            coefficients: positions
                .iter()
                .map(|_| coefficients.next_query())
                .collect(),
            positions,
            message_log: encoder.message_log(),
            code_log: encoder.code_log(),
            bases: flat_bases(&encoder)?,
            samples,
            rounds: level.k,
            fold_log: level.c,
            index,
        })
    }

    pub fn index(&self) -> usize {
        self.index
    }

    /// The previous level's sorted, distinct query positions.
    pub fn positions(&self) -> &[u64] {
        &self.positions
    }

    /// `λ, λ^2, …`, one per position.
    pub fn coefficients(&self) -> &[F128] {
        &self.coefficients
    }

    /// `log2` of the weight's length.
    pub fn message_log(&self) -> usize {
        self.message_log
    }

    /// `log2` of the one-lane transpose domain.
    pub fn code_log(&self) -> usize {
        self.code_log
    }

    /// The one-lane encoder's [`Encoder::layer_bases`], flattened.
    pub fn bases(&self) -> &[F128] {
        &self.bases
    }

    /// The scaled sample weights' split tables; empty without samples.
    pub fn samples(&self) -> &SampleTables {
        &self.samples
    }

    /// The level's affine rounds, one per lane variable.
    pub fn rounds(&self) -> usize {
        self.rounds
    }

    /// `c`: the level's weight has `2^c` rows of `2^rounds` lanes.
    pub fn fold_log(&self) -> usize {
        self.fold_log
    }
}
