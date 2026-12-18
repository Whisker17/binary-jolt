//! The StraddleLoad and StraddleStore families on the shared port proof:
//! the router's draws they read, their cycle-pointer reads at `r_3`, their
//! public classes, their record-only members and their geometry.

mod geometry;
mod members;
mod words;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::wildcard_enum_match_arm,
    reason = "test fixtures use checked valid geometry; a non-straddling kind fails the test"
)]
mod tests;

pub use geometry::straddle_family;
pub use words::{delta_bit, delta_words, result_bit, result_word};

use super::batch::PortGeometry;
use super::family::{Functional, PortError, PortFamily, PortPoints, Selector};
use crate::bitz::bridge::weights::Omega;
use crate::points::{eq_index, EqualityWindows, WordLift};
use crate::stages::link::pointer::scalar::PointerScalar;
use crate::stages::link::pointer::shifted::PointerFactorPlan;
use crate::stages::link::pointer::{AuxRead, MirrorCertificate, MirrorCoefficients, PointerFactor};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::AccessKind;
use jolt_field::{Zero, F128};

/// The kind projection `C` on a row of kind `kind`: the
/// element whose polynomial-basis encoding is the kind code `c_k`, or zero
/// for a kind that never straddles.
pub fn kind_projection(kind: AccessKind) -> F128 {
    kind_code(kind).map_or(F128::zero(), |code| F128::from_raw(u128::from(code)))
}

pub use crate::stages::router::cycles::straddle::LinkDraws;

/// The router's Zicclsm draws and its cycle point, which the straddle
/// families' record-only members read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StraddlePoints {
    /// `r_3`, the end of the router's cycle rounds.
    pub r_3: Vec<F128>,
    /// The link draws of each occupied family, StraddleLoad then StraddleStore.
    pub links: [Option<LinkDraws>; 2],
    /// The mixed trace gather weight at each family's global record ranks.
    pub trace: [Option<Omega>; 2],
}

impl StraddlePoints {
    pub fn trace_weight(&self, family: Family) -> Option<&Omega> {
        self.trace.get(family as usize)?.as_ref()
    }

    pub fn link(&self, family: Family) -> Option<&LinkDraws> {
        let index = Family::ALL.iter().position(|&other| other == family)?;
        self.links.get(index)?.as_ref()
    }
}

/// The router values a straddle family's first three members target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StraddleBound {
    /// `W_P(r_3)`.
    pub weights: F128,
    /// `Cnt_P(r_3)`.
    pub count: F128,
    /// `z_P`.
    pub link: F128,
}

/// The cycle point a straddle family's `Φ` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StraddlePoint {
    /// `r_3`, for the link and the cycle certificate.
    Link,
}

/// A straddle family's cycle-pointer read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StraddleRead {
    /// The unshifted read of cycle chunk `chunk` at `r_3`.
    Cycle { point: StraddlePoint, chunk: usize },
    /// `D̄`, cycle chunk `chunk` at the mirrored slice of `r_3`.
    Mirror { chunk: usize },
    /// The cycle pointer's inactive-zero read `G` at `r_3`.
    Padding,
    /// The aligned index `lift_b(8A)`, one read over every base digit.
    Base,
}

impl StraddleRead {
    /// The point, chunk and mirroring of a chunk read; `None` for `G`.
    pub(super) fn chunk(self) -> Option<(StraddlePoint, usize, bool)> {
        match self {
            Self::Cycle { point, chunk } => Some((point, chunk, false)),
            Self::Mirror { chunk } => Some((StraddlePoint::Link, chunk, true)),
            Self::Padding | Self::Base => None,
        }
    }
}

/// A straddle family's compiled cycle reads and link draws.
pub(super) struct StraddleReads {
    link: PointerFactor,
    /// The cycle certificate at `r_3`, when the mirror coefficients are drawn.
    certificate: Option<MirrorCertificate>,
    pub(super) draws: LinkDraws,
    pub(super) class_sum: F128,
    pub(super) trace: Option<(Omega, Vec<F128>)>,
    /// `lift_b(8A)`: the sum of the base's per-digit byte-address reads.
    base: AuxRead,
}

impl StraddleReads {
    /// `None` for a family that is not a straddle family. `mirror` holds the
    /// cycle coefficients after one list per base.
    pub(super) fn bind(
        family: &PortFamily,
        points: &PortPoints,
        mirror: Option<&[Vec<MirrorCoefficients>]>,
        address: Option<&PointerScalar>,
        cycle: &PointerFactorPlan,
        lift: Option<&WordLift<F128>>,
    ) -> Result<Option<Self>, PortError> {
        let Some(kind) = family.lowering.straddle_family() else {
            return Ok(None);
        };
        let address = address.ok_or(PortError::Geometry(
            "a straddle base needs its address read",
        ))?;
        let mut words =
            (address.digits().iter()).filter_map(|digit| address.reads().get(digit.word?));
        let mut base = words
            .next()
            .cloned()
            .ok_or(PortError::Geometry("a straddle base has digits"))?;
        words.for_each(|word| base.add(word));
        let missing = PortError::Geometry("a straddle family needs the router's draws");
        let straddle = points.straddle.as_ref().ok_or(missing.clone())?;
        let draws = straddle.link(kind).ok_or(missing)?.clone();
        if draws.u.len() != family.records {
            return Err(PortError::Geometry("u_P spans the record cube"));
        }
        let mut tables = EqualityWindows::default();
        let link = cycle.bind_with_tables(
            &family.cycle,
            &straddle.r_3,
            &[],
            &mut tables,
            &mut EqualityWindows::default(),
        )?;
        let certificate = mirror
            .map(|mirror| {
                let coefficients = (mirror.get(family.bases.len())).ok_or(PortError::Geometry(
                    "the cycle mirror coefficients follow the bases",
                ))?;
                Ok::<_, PortError>(MirrorCertificate::new_with_tables(
                    &family.cycle,
                    &link,
                    &straddle.r_3,
                    coefficients.clone(),
                    &mut tables,
                )?)
            })
            .transpose()?;
        let lift = lift.ok_or(PortError::Geometry(
            "a straddle base needs its address read",
        ))?;
        let Selector::Tiles(table) = &family.selector else {
            return Err(PortError::Geometry("a scalar family needs class tiles"));
        };
        let [code, address] = draws.alpha;
        let mut class_sum = F128::zero();
        for tile in table.scalar_tiles(kind)? {
            let (RecordType::StraddleLoad(index) | RecordType::StraddleStore(index)) =
                tile.class_id
            else {
                return Err(PortError::Geometry("not a scalar class"));
            };
            let pair = kind
                .pairs()
                .get(usize::from(index))
                .ok_or(PortError::Geometry("invalid scalar class"))?;
            let high = draws
                .u
                .get(tile.log_size as usize..)
                .ok_or(PortError::Geometry("a tile outside its cube"))?;
            let mass = eq_index(high, (tile.global_start >> tile.log_size) as usize)?;
            class_sum += mass
                * (code * kind_projection(pair.kind)
                    + address * lift.evaluate(u64::from(pair.offset)));
        }
        let trace = straddle
            .trace_weight(kind)
            .map(|weight| (weight.clone(), points.r_bit.clone()));
        Ok(Some(Self {
            link,
            certificate,
            draws,
            class_sum,
            trace,
            base,
        }))
    }

    pub(super) fn certificate(&self) -> Result<&MirrorCertificate, PortError> {
        (self.certificate.as_ref()).ok_or(PortError::Geometry(
            "the cycle certificate needs mirror coefficients",
        ))
    }

    /// The read with its public constant; `None` outside the compiled reads.
    /// Every one-slot direct read is an alias, so the certificate's own reads
    /// are the mirrored chunks and then `G`.
    pub(super) fn read(&self, read: StraddleRead) -> Option<&AuxRead> {
        let reads = self
            .certificate
            .as_ref()
            .map_or(&[][..], MirrorCertificate::reads);
        match read {
            StraddleRead::Cycle {
                point: StraddlePoint::Link,
                chunk,
            } => self.link.reads().get(chunk),
            StraddleRead::Mirror { chunk } => self.certificate.as_ref()?.mirrored_read(chunk),
            StraddleRead::Padding => reads.last(),
            StraddleRead::Base => Some(&self.base),
        }
    }
}

impl PortFamily {
    /// The straddle functionals after the core's cycle reads: `Φ` at `r_3`,
    /// then the cycle certificate's mirrored reads and
    /// `G`.
    pub(super) fn straddle_functionals(&self) -> Vec<Functional> {
        if self.lowering.straddle_family().is_none() {
            return Vec::new();
        }
        let chunks = 0..self.cycle.chunks().len();
        let cycle = |point| {
            (chunks.clone())
                .map(move |chunk| Functional::Straddle(StraddleRead::Cycle { point, chunk }))
        };
        let mirrors = self
            .cycle
            .certified()
            .map(|(chunk, _)| Functional::Straddle(StraddleRead::Mirror { chunk }));
        cycle(StraddlePoint::Link)
            .chain(mirrors)
            .chain([Functional::Straddle(StraddleRead::Padding)])
            .collect()
    }

    /// No selector coefficients are drawn for public tiles.
    pub(crate) fn straddle_draws(&self) -> Option<usize> {
        self.lowering
            .straddle_family()
            .map(|_| MirrorCoefficients::draws(&self.cycle))
    }
}

impl PortGeometry {
    /// Whether this is a straddle family under its own kind.
    pub(crate) fn is_straddle(&self) -> bool {
        (self.family.lowering.straddle_family())
            .is_some_and(|family| self.id == family.ram_port_id())
    }
}
