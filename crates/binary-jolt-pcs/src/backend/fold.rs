//! Level 0's fold request to a backend that holds the trace rows, and the
//! folded state it returns.

use super::OracleBinding;
use crate::bridge::{BridgeTables, FoldTables};
use crate::sample::BridgeSamples;
use binary_jolt_verifier::whir::error::{try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::params::Level;
use jolt_field::{One, F128};

/// Level 0's fold of the rows a backend holds: the tables of its bridge
/// weight and the level's shape. Message value `t` is word pair `2(t mod 2)` of
/// row `t/2`. Row `k`'s pair `[Δ_k, W_k]` is the sum of the
/// [`Self::phi_columns`] of the set bits of `e_k = low[k mod |low|]·high[k / |low|]`,
/// and the weight is `Δ_k + W_k + S(2k)` at value `2k` and `W_k + S(2k + 1)` at
/// `2k + 1`, with `S(t)` the sum over [`Self::samples`] of entry `t`. Not `Clone`.
pub struct LevelZeroFold {
    oracle_binding: OracleBinding,
    left: BridgePoint,
    right: Option<BridgePoint>,
    samples: BridgeSamples,
    message_log: usize,
    rounds: usize,
    message_len: usize,
}

enum BridgePoint {
    Tables(FoldTables),
    Compact(Vec<F128>),
}

impl BridgePoint {
    fn new(
        point: &[F128],
        alpha: F128,
        scale: F128,
        len: usize,
        compact: bool,
    ) -> Result<Self, WhirError> {
        if !(2..=33).contains(&point.len()) {
            return Err(WhirError::UnsupportedGeometry {
                log_rows: point.len().saturating_sub(1),
            });
        }
        let actual = 1_usize.checked_shl(point.len() as u32);
        if actual != Some(len) {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: len,
                actual: actual.unwrap_or_default(),
            });
        }
        if !compact {
            return BridgeTables::fold_tables(point, alpha, scale).map(Self::Tables);
        }
        let mut inputs = try_vec(WhirPart::CyclePoint, point.len() + 2)?;
        inputs.extend([alpha, scale]);
        inputs.extend_from_slice(point);
        Ok(Self::Compact(inputs))
    }
}

/// One bridge point. Backends opting into compact bridges receive the
/// coordinates instead of tables, and the three table slices are empty.
pub struct BridgeFoldTables<'a>(&'a BridgePoint);

impl<'a> BridgeFoldTables<'a> {
    pub fn phi_columns(&self) -> &'a [[F128; 2]] {
        match self.0 {
            BridgePoint::Tables(tables) => &tables.phi,
            BridgePoint::Compact(_) => &[],
        }
    }

    pub fn low(&self) -> &'a [F128] {
        match self.0 {
            BridgePoint::Tables(tables) => &tables.low,
            BridgePoint::Compact(_) => &[],
        }
    }

    pub fn high(&self) -> &'a [F128] {
        match self.0 {
            BridgePoint::Tables(tables) => &tables.high,
            BridgePoint::Compact(_) => &[],
        }
    }

    /// `α`, the batching coefficient, then the full point in LSB-first order.
    pub fn inputs(&self) -> Option<&'a [F128]> {
        match self.0 {
            BridgePoint::Tables(_) => None,
            BridgePoint::Compact(inputs) => Some(inputs),
        }
    }
}

impl LevelZeroFold {
    pub(crate) fn new(
        oracle_binding: OracleBinding,
        left: (&[F128], F128),
        right: Option<(&[F128], F128, F128)>,
        (points, gamma): (&[F128], F128),
        level: &Level,
        message_len: usize,
        compact: bool,
    ) -> Result<Self, WhirError> {
        let (point, alpha) = left;
        let left = BridgePoint::new(point, alpha, F128::one(), message_len, compact)?;
        let right = right
            .map(|(point, alpha, scale)| {
                BridgePoint::new(point, alpha, scale, message_len, compact)
            })
            .transpose()?;
        let samples = BridgeSamples::new(points, gamma, message_len)?;
        Ok(Self {
            oracle_binding,
            left,
            right,
            samples,
            message_log: level.c,
            rounds: level.k,
            message_len,
        })
    }

    pub fn is_for(&self, oracle_binding: &OracleBinding) -> bool {
        self.oracle_binding.is(oracle_binding)
    }

    /// Compact bridge input, in the same order as [`BridgeFoldTables::inputs`].
    pub fn inputs(&self) -> Option<&[F128]> {
        BridgeFoldTables(&self.left).inputs()
    }

    /// `(Φ(x^i), Φ(r_0·x^i))` for bit `i < 128` of `e`.
    pub fn phi_columns(&self) -> &[[F128; 2]] {
        BridgeFoldTables(&self.left).phi_columns()
    }

    pub fn low(&self) -> &[F128] {
        BridgeFoldTables(&self.left).low()
    }

    pub fn high(&self) -> &[F128] {
        BridgeFoldTables(&self.left).high()
    }

    /// Adds the second point's contributions to the bridge weight, with its
    /// batching coefficient already applied to the Φ columns.
    pub fn second_bridge(&self) -> Option<BridgeFoldTables<'_>> {
        self.right.as_ref().map(BridgeFoldTables)
    }

    /// The commit samples' scaled factors.
    pub fn samples(&self) -> &BridgeSamples {
        &self.samples
    }

    /// `c`: the level's message has `2^c` rows of `2^rounds` lanes.
    pub fn message_log(&self) -> usize {
        self.message_log
    }

    /// The fold rounds, one per lane variable.
    pub fn rounds(&self) -> usize {
        self.rounds
    }

    /// Message values, twice the rows.
    pub fn message_len(&self) -> usize {
        self.message_len
    }
}

/// Level 0 after its folds: the folded message and weight of `2^c` values
/// each and the overflow, as the host fold leaves them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelZeroFolds {
    pub message: Vec<F128>,
    pub weight: Vec<F128>,
    pub overflow: Vec<F128>,
}

/// The first record is absent when the backend runs closing as one window.
pub struct TerminalFold {
    pub message: Vec<F128>,
    pub overflow: Vec<F128>,
    pub record: Option<[F128; 2]>,
}
