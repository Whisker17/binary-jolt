//! The record members of a port family as `RecordCheck`s.
//!
//! A column is public, evaluated by the verifier, or a committed read named by
//! its endpoint [`Functional`]. Lane-dependent public factors are single
//! columns, the multilinear extension of their Boolean product, so each lane
//! coordinate meets at most the weight, one word or head matrix and itself.

use super::batch::FamilyDraws;
use super::builder::{words, Builder, Coefficient, MemberPlan, MirrorBuilder};
use super::family::{
    CarryKind, ClassId, CyclePoint, Functional, Pointer, PortError, PortFamily, Selector,
};
use super::reads::{PortReads, ReadPlan};
use crate::bitz::bridge::ports::PortView;
use crate::bitz::bridge::weights::Omega;
use crate::stages::link::pointer::{mirror_summand, MirrorCoefficients};
use crate::stages::link::record::{RecordCheck, RecordRelation};
use crate::stages::memory::read::ports::RamPortFields;
use jolt_field::{One, Zero, F128};

/// One member read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PortColumn {
    /// `E_g = eq(τ_g, g)`.
    Equality,
    /// `[ℓ < words]` on the whole lane cube.
    Mask { words: usize },
    /// `tile_c(g)`, the public tiles of class `c`.
    Tile { class: ClassId },
    /// `J_c(g; u) = eq(u, g)·tile_c(g)` at the member's record point `u`.
    JointTile { class: ClassId },
    /// The trace gather's already live-masked weight at the word-bit point.
    TraceWeight,
    /// The pushed weight of port `π`'s virtual view, before activity.
    Pushed { port: usize, view: PortView },
    /// A committed read at the endpoint.
    Read(Functional),
}

/// A port member holds its relation, column sources and public equality point.
#[derive(Clone, Debug)]
pub struct PortMember {
    pub(super) check: RecordCheck,
    pub(super) columns: Vec<PortColumn>,
    pub(super) point: Vec<F128>,
    pub(super) selector: Selector,
    pub(super) trace: Option<(Omega, Vec<F128>)>,
}

impl PortMember {
    pub fn check(&self) -> &RecordCheck {
        &self.check
    }

    pub fn columns(&self) -> &[PortColumn] {
        &self.columns
    }

    /// The record point used by the member's public equality or joint tile.
    pub fn point(&self) -> &[F128] {
        &self.point
    }

    /// The committed reads in column order: the member's output claims.
    pub fn opened(&self) -> impl Iterator<Item = Functional> + '_ {
        self.columns.iter().filter_map(|column| match column {
            PortColumn::Read(functional) => Some(*functional),
            PortColumn::Equality
            | PortColumn::Mask { .. }
            | PortColumn::Tile { .. }
            | PortColumn::TraceWeight
            | PortColumn::JointTile { .. }
            | PortColumn::Pushed { .. } => None,
        })
    }
}

/// Draw counts of a family's late members, in draw order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortParameters {
    /// `μ`, for a protected writer.
    pub protected: bool,
    /// `μ′`, for an increment residual.
    pub residual: bool,
    /// The width of `τ_P`, the longest fixed zero-check.
    pub tau: usize,
    /// `η_π`, one per port.
    pub bounds: usize,
}

impl PortFamily {
    /// A straddle family's record-only members, then the applicable members in
    /// order: `PortAccess`, `PortWrite`, `PortBounds`, `PortOneHot`.
    pub fn members(&self) -> Vec<RecordRelation> {
        self.member_relations().collect()
    }

    pub(super) fn member_relations(&self) -> impl Iterator<Item = RecordRelation> {
        self.straddle_members()
            .iter()
            .copied()
            .chain([RecordRelation::PortAccess])
            .chain(self.lowering.writes().then_some(RecordRelation::PortWrite))
            .chain([RecordRelation::PortBounds, RecordRelation::PortOneHot])
    }

    pub(crate) fn mirror_draws(&self) -> impl Iterator<Item = usize> + Clone + '_ {
        self.bases.iter().map(MirrorCoefficients::draws)
    }

    /// The late draws; `μ` follows the read section's protected `WA_P`.
    pub fn parameters(&self, fields: RamPortFields) -> PortParameters {
        PortParameters {
            protected: self.lowering.writes() && fields.read_writers > 0,
            residual: self.lowering.increment_residual(),
            tau: self.records,
            bounds: self.lowering.ports(),
        }
    }

    /// `PortAccess_P`: `Σ_π ω_{P,π} Φ_{r_4} H_π`, target `RA_P(a_ram, r_4)`.
    pub fn access(&self, reads: &PortReads, virtual_fold: F128) -> Result<PortMember, PortError> {
        let values = MemberValues {
            virtual_fold,
            ..MemberValues::new(reads)
        };
        self.plan_access(&reads.plan)?
            .bind(self, &[], |recipe| values.coefficient(recipe))
    }

    pub(super) fn plan_access(&self, reads: &ReadPlan) -> Result<MemberPlan, PortError> {
        let mut builder = Builder::new(self, reads);
        for (f, port, lowering) in self.lowering.active() {
            let selector = builder.selector(f);
            let weight = PortColumn::Pushed {
                port,
                view: PortView::In,
            };
            let mask = PortColumn::Mask {
                words: lowering.words,
            };
            let all = [weight, selector];
            let masked = [weight, mask, selector];
            let prefix: &[PortColumn] = if lowering.words < 1 << self.lane_bits() {
                &masked
            } else {
                &all
            };
            builder.head_terms(
                port,
                (Coefficient::VirtualFold, prefix, CyclePoint::Read),
                None,
            )?;
        }
        builder.finish(RecordRelation::PortAccess, true)
    }

    /// `PortWrite_P`: `Σ_π W_π ((Φ_{r_5} + μ Φ_{r_4}) H_π + μ′ ω_{Out,π})`, target
    /// `WA_P(a_ram, b, r_5) + μ WA_P(a_ram, b, r_4) + μ′ c_{Δ,P}`. `W_π` reads
    /// each increment form masked by its own word count.
    pub fn write(
        &self,
        reads: &PortReads,
        fields: RamPortFields,
        mu: Option<F128>,
        mu_prime: Option<F128>,
    ) -> Result<PortMember, PortError> {
        let parameters = self.parameters(fields);
        if mu.is_some() != parameters.protected || mu_prime.is_some() != parameters.residual {
            return Err(PortError::Geometry(
                "μ and μ′ follow protection and the residual",
            ));
        }
        let values = MemberValues {
            mu,
            mu_prime,
            ..MemberValues::new(reads)
        };
        self.plan_write(&reads.plan, parameters.protected, parameters.residual)?
            .bind(self, &[], |recipe| values.coefficient(recipe))
    }

    pub(super) fn plan_write(
        &self,
        reads: &ReadPlan,
        protected: bool,
        residual: bool,
    ) -> Result<MemberPlan, PortError> {
        let mut builder = Builder::new(self, reads);
        for (f, port, lowering) in self.lowering.active() {
            let selector = builder.selector(f);
            for word in words(lowering.increment_forms(port)) {
                builder.head_terms(
                    port,
                    (Coefficient::One, &[selector, word], CyclePoint::Value),
                    protected.then_some(CyclePoint::Read),
                )?;
                if residual && lowering.routes_output() {
                    builder.term(
                        Coefficient::MuPrime,
                        &[
                            selector,
                            word,
                            PortColumn::Pushed {
                                port,
                                view: PortView::Out,
                            },
                        ],
                    );
                }
            }
        }
        builder.finish(RecordRelation::PortWrite, true)
    }

    /// `PortBounds_P`: `E_g Σ_π η_π Σ_{f using π} s_f Ovf_{π, n_{f,π}−1}`, target 0.
    pub fn bounds(
        &self,
        reads: &PortReads,
        tau: &[F128],
        eta: &[F128],
    ) -> Result<PortMember, PortError> {
        if tau.len() != self.records || eta.len() != self.lowering.ports() {
            return Err(PortError::Geometry(
                "one τ_g coordinate per record bit and one η per port",
            ));
        }
        let values = MemberValues {
            eta,
            ..MemberValues::new(reads)
        };
        self.plan_bounds(&reads.plan)?
            .bind(self, tau, |recipe| values.coefficient(recipe))
    }

    pub(super) fn plan_bounds(&self, reads: &ReadPlan) -> Result<MemberPlan, PortError> {
        let mut builder = Builder::new(self, reads);
        let equality = builder.column(PortColumn::Equality);
        let mut carries = Vec::new();
        for (f, port, lowering) in self.lowering.active() {
            let selector = builder.selector(f);
            let bound = reads
                .port(port)?
                .bounds
                .iter()
                .find_map(|(words, bound)| (*words == lowering.words).then_some(bound))
                .ok_or(PortError::Geometry("no bound for this word count"))?;
            let mut products = bound.carry_factors().peekable();
            if products.peek().is_none() {
                continue;
            }
            let selector = builder.column(selector);
            for product in products {
                carries.clear();
                carries.extend(product.map(|(chunk, generate, addend)| {
                    let kind = if generate {
                        CarryKind::Generate
                    } else {
                        CarryKind::Propagate
                    };
                    builder.column(PortColumn::Read(Functional::Carry {
                        port,
                        chunk,
                        kind,
                        addend,
                    }))
                }));
                builder.indexed(Coefficient::Eta(port), &[equality, selector], &carries);
            }
        }
        builder.finish(RecordRelation::PortBounds, false)
    }

    /// `PortOneHot_P`: `E_g` times the base certificate, target 0. `reads`
    /// must carry the mirror coefficients.
    pub fn one_hot(&self, reads: &PortReads, tau: &[F128]) -> Result<PortMember, PortError> {
        if tau.len() != self.records {
            return Err(PortError::Geometry("one τ_g coordinate per record bit"));
        }
        let values = MemberValues::new(reads);
        self.plan_one_hot(&reads.plan)?
            .bind(self, tau, |recipe| values.coefficient(recipe))
    }

    pub(super) fn plan_one_hot(&self, reads: &ReadPlan) -> Result<MemberPlan, PortError> {
        let mut builder = Builder::new(self, reads);
        let chunks = self
            .bases
            .iter()
            .map(|base| base.certified().count())
            .sum::<usize>();
        let ports = self.lowering.ports();
        builder.reserve_columns(1 + 2 * chunks, 2 * chunks);
        builder.reserve_terms(chunks + ports, 3 * chunks + ports);
        let equality = builder.column(PortColumn::Equality);
        for (port, base) in self.bases.iter().enumerate() {
            let mut sink = MirrorBuilder {
                builder: &mut builder,
                pointer: Pointer::Base(port),
                selector: |builder: &mut Builder<'_>, flag| builder.column(builder.selector(flag)),
            };
            mirror_summand(
                &mut sink,
                equality,
                reads
                    .port(port)?
                    .head
                    .direct_reads()
                    .zip(base.chunks())
                    .enumerate()
                    .filter_map(|(index, (alias, chunk))| {
                        base.needs_mirror(chunk).then_some((index, alias))
                    }),
                |sink, chunk, alias| {
                    let functional = match alias {
                        Some(entry) => Functional::Head { port, entry },
                        None => Functional::Direct { port, chunk },
                    };
                    let direct = sink.builder.column(PortColumn::Read(functional));
                    let mirror = sink
                        .builder
                        .column(PortColumn::Read(Functional::Mirror { port, chunk }));
                    [direct, mirror]
                },
                self.base_padding_blocks(port).next(),
                |sink, _| {
                    let padding = sink
                        .builder
                        .column(PortColumn::Read(Functional::Padding { port }));
                    let count = match &self.selector {
                        Selector::Flags => usize::MAX,
                        Selector::Tiles(_) => 1,
                    };
                    let used = self
                        .lowering
                        .active()
                        .filter(|&(_, other, _)| other == port)
                        .take(count)
                        .map(|(flag, _, _)| flag);
                    (padding, used)
                },
            );
        }
        builder.finish(RecordRelation::PortOneHot, false)
    }
}

pub(super) struct MemberValues<'a> {
    pub(super) reads: &'a PortReads,
    pub(super) mu: Option<F128>,
    pub(super) mu_prime: Option<F128>,
    pub(super) eta: &'a [F128],
    pub(super) virtual_fold: F128,
}

impl<'a> MemberValues<'a> {
    pub(super) fn new(reads: &'a PortReads) -> Self {
        Self {
            reads,
            mu: None,
            mu_prime: None,
            eta: &[],
            virtual_fold: F128::zero(),
        }
    }

    pub(super) fn with_draws(mut self, draws: &'a FamilyDraws) -> Self {
        self.mu = draws.mu;
        self.mu_prime = draws.mu_prime;
        self.eta = &draws.eta;
        self
    }
    pub(super) fn coefficient(&self, recipe: Coefficient) -> Result<F128, PortError> {
        let certificate = |pointer| match pointer {
            Pointer::Cycle => self.reads.straddle()?.certificate(),
            Pointer::Base(port) => self.reads.certificate(port),
        };
        match recipe {
            Coefficient::One => Ok(F128::one()),
            Coefficient::VirtualFold => Ok(self.virtual_fold),
            Coefficient::Mu => self.mu.ok_or_else(missing),
            Coefficient::MuPrime => self.mu_prime.ok_or_else(missing),
            Coefficient::Eta(port) => value(self.eta, port),
            Coefficient::Mirror { pointer, chunk } => certificate(pointer)?
                .coefficients()
                .get(chunk)
                .and_then(|beta| beta.mirror)
                .ok_or_else(missing),
            Coefficient::MirrorConstant(pointer) => Ok(certificate(pointer)?.constant()),
            Coefficient::StraddleClass => Ok(self.reads.straddle()?.class_sum),
            Coefficient::StraddleAddress => {
                let [_, alpha] = self.reads.straddle()?.draws.alpha;
                Ok(alpha)
            }
            Coefficient::Link { .. } => Err(missing()),
        }
    }
}

pub(super) fn missing() -> PortError {
    PortError::Geometry("a port target or weight is not bound")
}

pub(super) fn value(values: &[F128], index: usize) -> Result<F128, PortError> {
    values.get(index).copied().ok_or_else(missing)
}
