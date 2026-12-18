//! The bridge's rows of the claim inventory, one type per row.
//!
//! Every claim names its [`SourceId`], and a native source claim is read from
//! the router output by that identity alone. No claim is ever matched to
//! another source's opening because the two points look the same.

use super::failure;
use super::reads::Read;
use super::weights::Omega;
use crate::points::eq_index;
use crate::proof::RouterCycleValues;
use crate::stages::reduce::cycles::family::TensorClaim;
use jolt_field::F128;
use jolt_verifier::VerifierError;

/// Endpoint multiplicity and source order for a composed bridge.
#[derive(Clone, Debug, Default)]
pub(crate) struct SourceComposition {
    endpoints: usize,
    sources: Vec<SourceId>,
}

impl SourceComposition {
    pub(crate) fn push(&mut self, source: SourceId) {
        self.endpoints += 1;
        if !self.sources.contains(&source) {
            self.sources.push(source);
        }
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn of(sources: impl IntoIterator<Item = SourceId>) -> Self {
        let mut composition = Self::default();
        for source in sources {
            composition.push(source);
        }
        composition
    }

    pub(crate) fn gather_draws(&self) -> usize {
        self.endpoints
    }

    pub(crate) fn record_draws(&self) -> usize {
        self.sources.len() + 1
    }

    pub(crate) fn sort_sources(&mut self) {
        self.sources.sort_unstable_by_key(|source| source.code());
    }

    pub(crate) fn sources(&self) -> &[SourceId] {
        &self.sources
    }
}

/// An index below `N`: the digit, flavour or attribute of a bounded source
/// family, so every family has exactly `N` source codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Below<const N: usize>(usize);

impl<const N: usize> Below<N> {
    /// `None` unless `index < N`.
    pub const fn new(index: usize) -> Option<Self> {
        if index < N {
            Some(Self(index))
        } else {
            None
        }
    }

    pub const fn get(self) -> usize {
        self.0
    }
}

/// A native or primitive source that a virtual source is routed to.
///
/// A source closes through a `router.cycles` output at `(r_bit, r_3)`, or at
/// `r_3` for a scalar source, or, where no router output exists, through
/// committed `Bits` columns read at `r_3` and authenticated by
/// `reduce.cycles` ([`super::reads`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SourceId {
    /// The first source-register word at `(r_bit, r_3)`.
    Rs1Value,
    /// The second source-register word at `(r_bit, r_3)`.
    Rs2Value,
    /// The destination-register word before the cycle, at `(r_bit, r_3)`.
    RdPreValue,
    /// The branch opcode-lane bit at `r_3`, a scalar source.
    Branch,
    /// The destination-register word after the cycle, `rd_pre ⊕ Inc`: the
    /// router's `rd_pre_value` plus the committed increment word read at
    /// `(r_bit, r_3)`.
    RdOut,
    /// `z`, the committed `ShouldBranch` bit at `r_3`: the router output.
    ShouldBranch,
    /// `o`, the committed `JalrLowBit` bit, read at `r_3`.
    JalrLowBit,
    /// `K`, the committed `KeysDiffer` bit, read at `r_3`.
    KeysDiffer,
    /// The shift-position digit `D_u` as a word (its bits at word bits
    /// `0..w`), expanded from the digit's stored indicator columns at `r_3`.
    Position(Below<2>),
    /// The `ADVICE` selector lane at `r_3`, a scalar source: the router's
    /// `Advice(r_3)`.
    Advice,
    /// The immediate word at `(r_bit, r_3)`, which holds an advice row's code.
    Imm,
    /// The digit's eight one-hot indicators as a word. Indicator zero is
    /// `1 + sum_(d=1..7) I_d`; the seven stored columns authenticate it.
    PositionOneHot(Below<2>),
    RamPre,
    RamPost,
    GlobalTag,
    BigintLane,
    /// Pair-gated reads at the register address with bit zero flipped.
    Rs1Hi,
    Rs2Hi,
    RdPreHi,
}

/// A source equal to one native endpoint plus one authenticated read in `F128`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineSource {
    native: SourceId,
    read: Read,
}

impl AffineSource {
    /// The native endpoint at the same word-bit and cycle point as the source.
    pub fn native(self) -> SourceId {
        self.native
    }

    /// The authenticated read in the source's read order.
    pub fn reads(self) -> [Read; 1] {
        [self.read]
    }

    /// Evaluates the source from endpoints at one common evaluation point.
    #[inline]
    pub fn evaluate(self, native: F128, read: F128) -> F128 {
        native + read
    }

    /// Recovers the read at that point; in characteristic two the native term cancels.
    pub fn solve_read(self, source: F128, native: F128) -> F128 {
        self.evaluate(source, native)
    }
}

/// How a source depends on the word-bit coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceShape {
    /// A 64-bit word, one bit per word-bit vertex.
    Word,
    /// One value per cycle, constant in the bit coordinates.
    Scalar,
}

impl SourceId {
    /// A decomposition into one native endpoint and one read, when available.
    pub const fn affine(self) -> Option<AffineSource> {
        match self {
            Self::RdOut => Some(AffineSource {
                native: Self::RdPreValue,
                read: Read::Inc,
            }),
            Self::RamPost => Some(AffineSource {
                native: Self::RamPre,
                read: Read::Inc,
            }),
            Self::RamPre
            | Self::GlobalTag
            | Self::BigintLane
            | Self::Rs1Value
            | Self::Rs2Value
            | Self::RdPreValue
            | Self::Rs1Hi
            | Self::Rs2Hi
            | Self::RdPreHi
            | Self::Branch
            | Self::ShouldBranch
            | Self::JalrLowBit
            | Self::KeysDiffer
            | Self::Position(_)
            | Self::Advice
            | Self::Imm
            | Self::PositionOneHot(_) => None,
        }
    }

    /// The source's stable word in the bridge statement's transcript encoding.
    pub const fn code(self) -> u64 {
        match self {
            Self::Rs1Value => 0,
            Self::Rs2Value => 1,
            Self::RdPreValue => 2,
            Self::Branch => 3,
            Self::RdOut => 4,
            Self::ShouldBranch => 5,
            Self::JalrLowBit => 6,
            Self::KeysDiffer => 7,
            Self::Position(u) => 8 + u.get() as u64,
            Self::Advice => 10,
            Self::Imm => 11,
            Self::PositionOneHot(u) => 12 + u.get() as u64,
            Self::RamPre => 14,
            Self::RamPost => 15,
            Self::GlobalTag => 16,
            Self::BigintLane => 17,
            Self::Rs1Hi => 18,
            Self::Rs2Hi => 19,
            Self::RdPreHi => 20,
        }
    }

    #[cfg(any(feature = "test-utils", not(target_os = "zkvm")))]
    pub(crate) fn image_source(self) -> String {
        let (label, index) = match self {
            Self::Position(index) => ("Position", index.get()),
            Self::PositionOneHot(index) => ("PositionOneHot", index.get()),
            Self::Rs1Value
            | Self::Rs2Value
            | Self::RdPreValue
            | Self::Rs1Hi
            | Self::Rs2Hi
            | Self::RdPreHi
            | Self::Branch
            | Self::RdOut
            | Self::ShouldBranch
            | Self::JalrLowBit
            | Self::KeysDiffer
            | Self::Advice
            | Self::Imm
            | Self::RamPre
            | Self::RamPost
            | Self::GlobalTag
            | Self::BigintLane => {
                return format!("claims::SourceId::{self:?}");
            }
        };
        format!("claims::SourceId::{label}(claims::Below::new({index}).ok_or(plan::PlanError::Overflow)?)")
    }

    pub const fn shape(self) -> SourceShape {
        match self {
            Self::Rs1Value
            | Self::Rs2Value
            | Self::RdPreValue
            | Self::Rs1Hi
            | Self::Rs2Hi
            | Self::RdPreHi
            | Self::RdOut
            | Self::Imm
            | Self::Position(_)
            | Self::PositionOneHot(_)
            | Self::RamPre
            | Self::RamPost => SourceShape::Word,
            Self::Branch
            | Self::ShouldBranch
            | Self::JalrLowBit
            | Self::KeysDiffer
            | Self::Advice
            | Self::GlobalTag
            | Self::BigintLane => SourceShape::Scalar,
        }
    }

    /// Selects the same reflected register from a replay row and a router opening.
    pub fn reflected<T>(self, high: [T; 3]) -> Option<T> {
        [Self::Rs1Hi, Self::Rs2Hi, Self::RdPreHi]
            .into_iter()
            .zip(high)
            .find_map(|(source, value)| (self == source).then_some(value))
    }

    pub fn embed_scalar(self, value: u64) -> F128 {
        let value = if self == Self::GlobalTag {
            value
        } else {
            value & 1
        };
        F128::from_raw(u128::from(value))
    }

    /// The native source claim at `(r_bit, r_3)`, or at `r_3` for a scalar
    /// source: a `router.cycles` output, or the source's formula over its
    /// column reads `reads` (in [`SourceId::reads`] order), which
    /// `reduce.cycles` authenticates. Memory-call lane sources are resolved by
    /// their family's claims.
    pub fn native_claim(
        self,
        values: &RouterCycleValues,
        reads: &[F128],
        r_bit: &[F128],
    ) -> Result<NativeSourceClaim, VerifierError> {
        self.native_claim_with_high(values, reads, r_bit, None)
    }

    /// Pair-gated openings travel with the Xgf128 gather at the same router point.
    pub fn native_claim_with_high(
        self,
        values: &RouterCycleValues,
        reads: &[F128],
        r_bit: &[F128],
        high: Option<[F128; 3]>,
    ) -> Result<NativeSourceClaim, VerifierError> {
        let read = |k: usize| {
            reads
                .get(k)
                .copied()
                .ok_or_else(|| failure("a source is missing a column read"))
        };
        let value = match self {
            Self::Rs1Value => values.rs1_value,
            Self::Rs2Value => values.rs2_value,
            Self::RdPreValue => values.rd_pre_value,
            Self::Rs1Hi | Self::Rs2Hi | Self::RdPreHi => {
                let high =
                    high.ok_or_else(|| failure("a reflected register read requires Xgf128"))?;
                self.reflected(high)
                    .ok_or_else(|| failure("missing reflected source"))?
            }
            Self::Branch => values.branch,
            Self::Advice => values
                .advice
                .ok_or_else(|| failure("the advice source needs Advice(r_3)"))?,
            Self::Imm => values.imm,
            Self::RamPre => values.ram_read_value,
            Self::RdOut if reads.is_empty() => {
                values.rd_pre_value
                    + values
                        .inc
                        .ok_or_else(|| failure("missing native increment for straddle load"))?
            }
            Self::RdOut | Self::RamPost => {
                let affine = self
                    .affine()
                    .ok_or_else(|| failure("source has no affine decomposition"))?;
                let native = affine.native().native_claim(values, &[], r_bit)?.value;
                affine.evaluate(native, read(0)?)
            }
            Self::ShouldBranch => values.should_branch,
            Self::JalrLowBit | Self::KeysDiffer => read(0)?,
            Self::Position(_) => indicator_word(reads, r_bit)?,
            Self::PositionOneHot(_) => indicator_one_hot(reads, r_bit)?,
            Self::GlobalTag | Self::BigintLane => {
                return Err(failure("memory-call lane source requires family claims"));
            }
        };
        Ok(NativeSourceClaim {
            source: self,
            value,
        })
    }
}

/// A one-hot digit's word at `r_bit` from its stored indicators
/// `I_d(r_3)`, `d = 1..2^w`. Bit `b < w` of the digit is `Σ_{d : d_b = 1}
/// I_d`, so the word is `Σ_d I_d(r_3) Σ_{b<w, d_b = 1} eq(r_bit, b)`. Digit
/// zero has no set bit, so its omitted indicator adds no affine term.
pub(super) fn indicator_word(indicators: &[F128], r_bit: &[F128]) -> Result<F128, VerifierError> {
    let digits = indicators.len() + 1;
    if !digits.is_power_of_two() || digits == 1 {
        return Err(failure("a digit reads 2^w - 1 indicators"));
    }
    let width = digits.trailing_zeros() as usize;
    let bits = (0..width)
        .map(|bit| eq_index(r_bit, bit))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| failure(error.to_string()))?;
    Ok(indicators
        .iter()
        .enumerate()
        .map(|(index, &indicator)| {
            let digit = index + 1;
            indicator
                * bits
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| (digit >> bit) & 1 == 1)
                    .map(|(_, &weight)| weight)
                    .sum::<F128>()
        })
        .sum())
}

/// The omitted-zero one-hot expansion of a position digit at the existing native bit point:
/// `eq(r_bit,0) + sum_(d=1..7) I_d (eq(r_bit,d)+eq(r_bit,0))`.
fn indicator_one_hot(indicators: &[F128], r_bit: &[F128]) -> Result<F128, VerifierError> {
    if indicators.len() != 7 {
        return Err(failure("a position digit has seven stored indicators"));
    }
    let zero = eq_index(r_bit, 0).map_err(|error| failure(error.to_string()))?;
    indicators
        .iter()
        .enumerate()
        .try_fold(zero, |value, (index, &indicator)| {
            let at = eq_index(r_bit, index + 1).map_err(|error| failure(error.to_string()))?;
            Ok(value + indicator * (at + zero))
        })
}

/// Row "weighted original virtual bits" (H): one BitZ endpoint
/// `v_live = Σ_{t,b} W(t,b) S(t,b)` on a native source, after the caller has
/// subtracted its known dummy-record contribution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualBitClaim {
    pub source: SourceId,
    pub omega: Omega,
    pub value: F128,
}

/// One endpoint split before slot routing. The trace terms use global record
/// ranks. Committed terms retain their own targets for the reduction sum-check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MixedClaim {
    pub trace: Vec<(SourceId, Omega)>,
    pub trace_value: F128,
    pub committed: Vec<TensorClaim>,
}

impl MixedClaim {
    /// The endpoint checked by the family, e.g. `P_v + c_hi`.
    pub fn value(&self) -> F128 {
        self.trace_value + self.committed.iter().map(|term| term.value).sum::<F128>()
    }
}

/// One source's combined weight. The sum of all `value` shares is the
/// registered trace target, even when a claim spans several sources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceGather {
    pub source: SourceId,
    pub omega: Omega,
    pub value: F128,
}

/// The gather residual kept at the `router.slots` exit:
/// `residual = α Σ_j G_j(r_bit)`, never sent and never divided by `α`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingCycleClaim {
    pub r_bit: Vec<F128>,
    /// The common slot-batch scale repeated in member order for the cycle kernels.
    pub alphas: Vec<F128>,
    pub residual: F128,
}

/// Row "native source word at `(r_bit, r_3)`" (H), consumed by the existing
/// register, RAM and bytecode reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeSourceClaim {
    pub source: SourceId,
    pub value: F128,
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests assert successful setup and index fixed tables"
    )]

    use super::*;
    use crate::points::WordLift;
    use binary_jolt_arith::Layout;
    use jolt_field::{One, Zero};

    /// Every source, each bounded family at every index.
    fn all() -> Vec<SourceId> {
        let mut sources = vec![
            SourceId::Rs1Value,
            SourceId::Rs2Value,
            SourceId::RdPreValue,
            SourceId::Branch,
            SourceId::RdOut,
            SourceId::ShouldBranch,
            SourceId::JalrLowBit,
            SourceId::KeysDiffer,
            SourceId::Advice,
            SourceId::Imm,
            SourceId::RamPre,
            SourceId::RamPost,
            SourceId::GlobalTag,
            SourceId::BigintLane,
            SourceId::Rs1Hi,
            SourceId::Rs2Hi,
            SourceId::RdPreHi,
        ];
        sources.extend((0..2).map(|u| SourceId::Position(Below::new(u).unwrap())));
        sources.extend((0..2).map(|u| SourceId::PositionOneHot(Below::new(u).unwrap())));
        sources
    }

    // keep: (e) Bounded source indices reject the excluded endpoint
    #[test]
    fn source_codes_are_distinct_and_dense() {
        let mut codes: Vec<u64> = all().into_iter().map(SourceId::code).collect();
        codes.sort_unstable();
        assert_eq!(codes, (0..21).collect::<Vec<_>>());
        assert!(Below::<2>::new(2).is_none());
    }

    // keep: (e) A reflected word can only close against its own pair-gated opening.
    #[test]
    fn reflected_words_require_their_native_openings() {
        use crate::stages::router::cycles::ports::tests::router;
        let high = [element(3), element(4), element(5)];
        let absent = router(None, F128::zero());
        let layout = Layout::new(24, 24, 0).unwrap();
        for (source, value) in [SourceId::Rs1Hi, SourceId::Rs2Hi, SourceId::RdPreHi]
            .into_iter()
            .zip(high)
        {
            assert_eq!(source.shape(), SourceShape::Word);
            assert_eq!(source.reads(&layout).unwrap(), []);
            assert!(source.native_claim(&absent, &[], &[]).is_err());
            assert_eq!(
                source
                    .native_claim_with_high(&absent, &[], &[], Some(high))
                    .unwrap()
                    .value,
                value
            );
        }
    }

    // keep: (e) A mismatched term must fail before registration draws any coefficients.
    #[test]
    fn mixed_gathers_require_uniform_source_shapes() {
        use super::super::weights::{OmegaTensor, TableBits};
        use crate::transcript::recorded_fixture;
        use jolt_transcript::ScriptedTranscript;

        let word = OmegaTensor::packed_word_window(0, vec![]).unwrap();
        let scalar = OmegaTensor::new(0, vec![], TableBits::Scalar, vec![element(1)]).unwrap();
        for (source, terms) in [
            (SourceId::Branch, vec![word.clone()]),
            (SourceId::RdOut, vec![scalar.clone()]),
            (SourceId::Rs1Hi, vec![word, scalar]),
        ] {
            let claim = MixedClaim {
                trace: vec![(source, Omega::tensors(terms).unwrap())],
                trace_value: element(1),
                committed: vec![],
            };
            let mut tape = ScriptedTranscript::with_script(recorded_fixture(b"shape"), vec![]);
            assert!(MixedClaim::register(vec![claim], 0, &mut tape).is_err());
        }
    }

    // keep: (c) A mixed endpoint gets one draw across its sources and leaves committed targets intact.
    #[test]
    fn mixed_gathers_share_only_their_own_claim_coefficient() {
        use super::super::weights::{OmegaTensor, WORD_BITS};
        use crate::stages::reduce::cycles::family::TensorRead;
        use crate::transcript::recorded_fixture;
        use binary_jolt_arith::family::segments::Rect;
        use jolt_transcript::ScriptedTranscript;

        let tensor = OmegaTensor::packed_word_window(0, vec![]).unwrap();
        let weight = Omega::tensors(vec![tensor]).unwrap();
        let committed = TensorClaim {
            reads: vec![TensorRead {
                rect: Rect {
                    column: 0,
                    row: 0,
                    log_columns: 0,
                    log_rows: 0,
                },
                windows: vec![],
                omitted: vec![],
            }],
            value: element(7),
        };
        let first = MixedClaim {
            trace: vec![
                (SourceId::Rs1Hi, weight.clone()),
                (SourceId::RdOut, weight.clone()),
            ],
            trace_value: element(11),
            committed: vec![committed.clone()],
        };
        assert_eq!(first.value(), element(11) + committed.value);
        let second = MixedClaim {
            trace: vec![(SourceId::RdOut, weight)],
            trace_value: element(12),
            committed: vec![],
        };
        let [a, b] = [element(21), element(22)];
        let mut tape = ScriptedTranscript::with_script(recorded_fixture(b"mixed"), vec![a, b]);
        let (gathers, reduction) = MixedClaim::register(vec![first, second], 0, &mut tape).unwrap();
        assert_eq!(reduction, [committed]);
        let bits = [F128::zero(); WORD_BITS];
        assert_eq!(gathers.len(), 2);
        assert_eq!(gathers[0].source, SourceId::RdOut);
        assert_eq!(gathers[0].omega.evaluate(&[], &bits).unwrap(), a + b);
        assert_eq!(gathers[1].source, SourceId::Rs1Hi);
        assert_eq!(gathers[1].omega.evaluate(&[], &bits).unwrap(), a);
        assert_eq!(
            gathers[0].value + gathers[1].value,
            a * element(11) + b * element(12)
        );
    }

    // keep: (c) Affine read recovery in characteristic two
    #[test]
    fn affine_source_evaluation_and_read_recovery_match_binary_field_xor() {
        let affine = SourceId::RdOut.affine().unwrap();
        assert_eq!(affine.native(), SourceId::RdPreValue);
        assert_eq!(affine.reads(), [Read::Inc]);
        let layout = Layout::new(24, 24, 0).unwrap();
        assert_eq!(SourceId::RdOut.reads(&layout).unwrap(), affine.reads());
        for source in all() {
            assert_eq!(
                source.affine().is_some(),
                matches!(source, SourceId::RdOut | SourceId::RamPost)
            );
        }
        let vectors = [
            0,
            1,
            u128::MAX,
            1 << 127,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0xaaaa_5555_aaaa_5555_5555_aaaa_5555_aaaa,
        ];
        for native in vectors {
            for read in vectors {
                let source = F128::from_raw(native ^ read);
                let native = F128::from_raw(native);
                let read = F128::from_raw(read);
                assert_eq!(affine.evaluate(native, read), source);
                assert_eq!(affine.solve_read(source, native), read);
            }
        }
    }

    fn element(seed: u64) -> F128 {
        F128::from_raw(u128::from(seed).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
    }

    /// At one-hot indicators the expansion is the digit's word lift, so it is
    /// the word the prover lifts at the same `r_bit`; it is linear in the
    /// indicators, so it holds at every indicator point.
    // keep: (e) Indicator expansion rejects a short digit word
    #[test]
    fn the_indicator_expansion_is_the_digit_word() {
        let r_bit: Vec<F128> = (0..6).map(|k| element(40 + k)).collect();
        let lift = WordLift::new(&r_bit).unwrap();
        for digit in 0..8_u64 {
            let indicators: Vec<F128> = (1..8_u64)
                .map(|d| {
                    if d == digit {
                        F128::one()
                    } else {
                        F128::zero()
                    }
                })
                .collect();
            assert_eq!(
                indicator_word(&indicators, &r_bit).unwrap(),
                lift.evaluate(digit),
                "digit {digit}"
            );
        }
        let indicators: Vec<F128> = (0..7).map(|k| element(60 + k)).collect();
        let expected = (1..8_u64)
            .map(|digit| indicators[digit as usize - 1] * lift.evaluate(digit))
            .sum::<F128>();
        assert_eq!(indicator_word(&indicators, &r_bit).unwrap(), expected);
        assert!(indicator_word(&indicators[..6], &r_bit).is_err());
    }
    // keep: (e) Position evaluation rejects a short indicator list
    #[test]
    fn one_hot_position_uses_the_omitted_zero_affine_term() {
        let point = (0..6).map(|i| element(90 + i)).collect::<Vec<_>>();
        let lift = WordLift::new(&point).unwrap();
        for digit in 0..8 {
            let indicators = (1..8)
                .map(|i| F128::from_raw(u128::from(i == digit)))
                .collect::<Vec<_>>();
            assert_eq!(
                indicator_one_hot(&indicators, &point).unwrap(),
                lift.evaluate(1 << digit)
            );
        }
        let indicators = (0..7).map(|i| element(120 + i)).collect::<Vec<_>>();
        let value = indicator_one_hot(&indicators, &point).unwrap();
        for index in 0..7 {
            let mut altered = indicators.clone();
            altered[index] += F128::one();
            assert_ne!(indicator_one_hot(&altered, &point).unwrap(), value);
        }
        assert!(indicator_one_hot(&indicators[..6], &point).is_err());
    }
}
