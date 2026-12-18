//! Each bigint RAM claim shares one coefficient across its word offsets. Only call membership reaches cycles.

#[cfg(test)]
use super::bigint_record::BigintRecordCheck;
use super::bigint_record::BigintRecordReduction;
use super::claims::{PendingCycleClaim, SourceGather, SourceId};
use super::classes::{membership_weights, MEMBERSHIP_SOURCES};
use super::gather::CYCLE_DEGREE;
use super::ports::prefix::{field_count, PortExit};
use super::ports::{OffsetGather, OffsetWeight, PortGeometry, PortPrefix, PortProvider};
use super::reads::ReadPlan;
use super::weights::{prefix_mass, Omega, TermBudget};
use super::{draw, failure};
use crate::bitz::bigint::{BigintClassPlacement, BigintPlacement};
use crate::bitz::leaves::BigintNativeEndpoint;
use crate::bitz::plan::IntegerClass;
use crate::bitz::proof::wire::WireBound;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::{
    ChallengeGroup, GroupKind, PhaseGroups, PhaseSite, RelationSet, VectorChallenges,
};
use crate::proof::RouterCycleValues;
use crate::stages::hosted::HostedMember;
use crate::stages::memory::bytecode::verify::BigintLaneClaims;
use crate::stages::reduce::cycles::bits_reduction::BitsColumnClaim;

use crate::stages::reduce::ports::PortError;
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::bytecode::bigint_lane_tags;
use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_isa::{BigintFlavour, PortCall};
use jolt_field::{One, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use std::ops::Range;
mod link;
pub use link::pushed_offsets;
#[cfg(test)]
mod tests;

pub(crate) fn port_geometries(placement: &BigintPlacement) -> Result<Vec<PortGeometry>, PortError> {
    let shape = PortError::Geometry("port weights disagree with the bridge prefix");
    placement
        .ported()
        .map(|class| {
            let tiles = class.ports().ok_or_else(|| shape.clone())?;
            Ok(PortGeometry {
                provider: PortProvider::Bigint(class.ordinal()),
                ports: tiles.bases().len(),
                words: tiles.words(),
                lane_bits: tiles.lane_bits() as usize,
                records: tiles.capacity_log() as usize,
            })
        })
        .collect::<Result<Vec<_>, PortError>>()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintBridgeProof {
    pub exit: F128,
    pub port_exit: PortExit,
    pub cycle: BigintCycleValues,
    pub indicators: Vec<Vec<F128>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintCycleValues {
    pub pushed: Vec<F128>,
    pub inc: Option<F128>,
    pub lane: F128,
    pub owned_tag: Option<F128>,
    pub coverage: Vec<F128>,
}

impl BigintCycleValues {
    /// Port classes derive both scalars from their admitted placement.
    pub fn sends_scalar_cells(_families: &FamilyDescriptor) -> bool {
        false
    }

    pub fn field_count(families: &FamilyDescriptor) -> Result<usize, ProofDecodeError> {
        let placement = placement(families)?;
        Ok(pushed_count(placement)? + placement.classes().len() + 1)
    }

    pub(crate) fn lane_claims(&self) -> BigintLaneClaims {
        BigintLaneClaims {
            lane: self.lane,
            owned_tag: self.owned_tag,
        }
    }

    fn fields(&self) -> Vec<F128> {
        self.pushed
            .iter()
            .copied()
            .chain(self.inc)
            .chain(self.coverage.iter().copied())
            .collect()
    }

    pub fn from_fields(
        fields: &[F128],
        families: &FamilyDescriptor,
    ) -> Result<Self, ProofDecodeError> {
        let (pushed, tail) = fields
            .split_at_checked(pushed_count(placement(families)?)?)
            .ok_or(ProofDecodeError::ProofShape)?;
        let (&inc, coverage) = tail.split_first().ok_or(ProofDecodeError::ProofShape)?;
        if coverage.len() != placement(families)?.classes().len() {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(Self {
            pushed: pushed.to_vec(),
            inc: Some(inc),
            lane: F128::default(),
            owned_tag: Some(F128::default()),
            coverage: coverage.to_vec(),
        })
    }
}

fn ported_count(families: &FamilyDescriptor) -> Result<usize, ProofDecodeError> {
    Ok(placement(families)?.ported().count() + families.keccak_ports().len())
}

impl BigintBridgeProof {
    pub(crate) fn wire_bound(families: &FamilyDescriptor) -> Result<u64, ProofDecodeError> {
        let mut bound = WireBound::default();
        bound.fields(1 + BigintCycleValues::field_count(families)?)?;
        bound.fields(field_count(ported_count(families)?))?;
        for class in placement(families)?.classes() {
            bound.fields(BigintRecordReduction::planned_claim_count(class))?;
        }
        Ok(bound.bytes())
    }

    #[cfg(test)]
    pub(crate) fn record_members<'a>(
        &'a self,
        reductions: &'a [BigintRecordReduction],
    ) -> Result<Vec<BigintRecordCheck<'a>>, VerifierError> {
        self.records(reductions)?
            .map(|(reduction, indicators)| reduction.member(indicators.to_vec()))
            .collect()
    }

    #[cfg(test)]
    fn records<'a>(
        &'a self,
        reductions: &'a [BigintRecordReduction],
    ) -> Result<impl Iterator<Item = (&'a BigintRecordReduction, &'a [F128])>, VerifierError> {
        if self.indicators.len() != reductions.len() {
            return Err(failure("bigint record reduction count"));
        }
        Ok(reductions
            .iter()
            .zip(self.indicators.iter().map(Vec::as_slice)))
    }
}

fn placement(families: &FamilyDescriptor) -> Result<&BigintPlacement, ProofDecodeError> {
    families
        .bigint_placement()
        .ok_or(ProofDecodeError::ProofShape)
}

fn pushed_count(placement: &BigintPlacement) -> Result<usize, ProofDecodeError> {
    placement
        .classes()
        .iter()
        .try_fold(0, |sum, class| Ok(sum + class_pushed_count(class)?))
}

pub(crate) fn class_pushed_count(class: &BigintClassPlacement) -> Result<usize, ProofDecodeError> {
    if class.ports().is_none() {
        return Err(ProofDecodeError::ProofShape);
    }
    Ok(MEMBERSHIP_SOURCES.len())
}

pub fn class_draws(ordinal: usize, _ported: bool) -> Result<(usize, usize), ProofDecodeError> {
    let _ = IntegerClass::bigint_arithmetic(ordinal).ok_or(ProofDecodeError::ProofShape)?;
    Ok((MEMBERSHIP_SOURCES.len(), MEMBERSHIP_SOURCES.len()))
}

pub fn lane_tags(ordinal: usize) -> Result<impl Iterator<Item = u16>, ProofDecodeError> {
    let ordinal = u8::try_from(ordinal).map_err(|_| ProofDecodeError::ProofShape)?;
    bigint_lane_tags(ordinal).ok_or(ProofDecodeError::ProofShape)
}

pub fn owns_tag(families: &FamilyDescriptor) -> bool {
    families.has_bigint_classes()
}

pub fn registration_phase(placement: &BigintPlacement) -> PhaseGroups {
    registration_groups(placement.classes().iter().map(log_class_records))
}

pub(crate) fn registration_groups(heights: impl IntoIterator<Item = usize>) -> PhaseGroups {
    let mut phase = PhaseGroups::new(PhaseSite::BigintRegistration);
    for (relation, len) in heights.into_iter().enumerate() {
        phase.push(GroupKind::Point { len }, relation);
    }
    phase
}

pub fn log_class_records(placed: &BigintClassPlacement) -> usize {
    placed.capacity().next_power_of_two().ilog2() as usize
}

pub fn record_phase(placement: &BigintPlacement) -> Result<PhaseGroups, ProofDecodeError> {
    let mut phase = PhaseGroups::new(PhaseSite::BigintRecord);
    let classes = placement.classes();
    let relations = (0..classes.len()).fold(RelationSet::default(), |set, class| {
        set.union(RelationSet::of(class))
    });
    let len = pushed_count(placement)?;
    if len != 0 {
        phase.groups.push(ChallengeGroup {
            kind: GroupKind::Linear { len },
            relations,
        });
    }
    for (relation, class) in classes.iter().enumerate() {
        append_class_record(class, &mut phase, relation)?;
    }
    Ok(phase)
}

pub(crate) fn append_class_record(
    class: &BigintClassPlacement,
    phase: &mut PhaseGroups,
    relation: usize,
) -> Result<(), ProofDecodeError> {
    let pointer = class.pointer().ok_or(ProofDecodeError::ProofShape)?;
    append_record_geometry(class.capacity(), pointer.pointer(), phase, relation)
}

pub(crate) fn append_record_geometry(
    capacity: u64,
    pointer: &Pointer,
    phase: &mut PhaseGroups,
    relation: usize,
) -> Result<(), ProofDecodeError> {
    phase.push(GroupKind::Linear { len: 1 }, relation);
    BigintRecordReduction::push_certificate_groups(capacity, pointer, phase, relation)
}

/// Inputs precede the one written port in each catalogue class.
pub(in crate::bitz) fn ram_offsets(
    flavour: BigintFlavour,
    source: SourceId,
) -> Option<Range<usize>> {
    let end = flavour.ports().len() * BigintFlavour::WORDS;
    let boundary = end - BigintFlavour::WORDS;
    if source == SourceId::RamPre {
        Some(0..boundary)
    } else if source == SourceId::RamPost {
        Some(boundary..end)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct RamSizes {
    flavour: BigintFlavour,
    sources: [TermBudget; 2],
    terms: [usize; 3 * BigintFlavour::WORDS],
}

impl RamSizes {
    fn charge(&mut self, endpoint: &BigintNativeEndpoint) -> Result<(), VerifierError> {
        let invalid = || failure("invalid bigint weight list or aggregate");
        let offsets = ram_offsets(self.flavour, endpoint.source).ok_or_else(invalid)?;
        let [pre, post] = &mut self.sources;
        let budget = if endpoint.source == SourceId::RamPre {
            pre
        } else {
            post
        };
        let mut used = [false; 3 * BigintFlavour::WORDS];
        for (offset, omega) in &endpoint.weights {
            let seen = used.get_mut(*offset).ok_or_else(invalid)?;
            if !offsets.contains(offset) || *seen {
                return Err(failure("unexpected bigint word offset"));
            }
            *seen = true;
            let count = omega.term_count();
            budget.add(count).ok_or_else(invalid)?;
            let terms = self.terms.get_mut(*offset).ok_or_else(invalid)?;
            *terms = terms.checked_add(count).ok_or_else(invalid)?;
        }
        let _ = budget.total_for(offsets.len()).ok_or_else(invalid)?;
        Ok(())
    }

    fn reserve(&self, gather: &mut OffsetGather) -> Result<(), VerifierError> {
        let provider = PortProvider::Bigint(usize::from(self.flavour.index()));
        let offsets = ram_offsets(self.flavour, gather.source)
            .ok_or_else(|| failure("unexpected bigint source"))?;
        for offset in offsets {
            let terms = *self
                .terms
                .get(offset)
                .ok_or_else(|| failure("unexpected bigint word offset"))?;
            gather.reserve_port_key(provider, offset, terms);
        }
        Ok(())
    }
}

pub struct RegisteredBigint {
    gathers: Vec<OffsetGather>,
}

impl RegisteredBigint {
    pub fn register<T: FieldTranscript<F128>>(
        placement: &BigintPlacement,
        endpoints: &[BigintNativeEndpoint],
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Self, BinaryJoltVerifierError> {
        let taus = vectors.phase(transcript, PhaseSite::BigintRegistration, |draws| {
            placement
                .classes()
                .iter()
                .map(|placed| draws.point_scalars(log_class_records(placed)))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut sizes = [None; BigintFlavour::COUNT];
        let mut membership = Vec::with_capacity(placement.classes().len());
        for (placed, tau) in placement.classes().iter().zip(taus) {
            let ordinal = placed.ordinal();
            let class = IntegerClass::bigint_arithmetic(ordinal)
                .ok_or_else(|| failure("unregistered bigint class"))?;
            if placed.ports().is_none() {
                return Err(failure("bigint call requires port tiles").into());
            }
            *sizes
                .get_mut(ordinal)
                .ok_or_else(|| failure("unregistered bigint class"))? = Some(RamSizes {
                flavour: class.flavour(),
                sources: Default::default(),
                terms: Default::default(),
            });
            let mass = prefix_mass(&tau, placed.live() as usize)?;
            let code = F128::from_raw(u128::from(PortCall::Bigint(class.flavour()).advice_code()));
            let weights = membership_weights(&[(F128::one(), 0, tau.as_slice())])?;
            membership.push((ordinal, [mass, code * mass], weights));
        }
        for endpoint in endpoints {
            sizes
                .get_mut(endpoint.ordinal)
                .and_then(Option::as_mut)
                .ok_or_else(|| failure("unregistered bigint class"))?
                .charge(endpoint)?;
        }
        let mut gathers = Vec::with_capacity(4);
        gathers.extend([SourceId::RamPre, SourceId::RamPost].map(OffsetGather::new));
        for class in sizes.iter().flatten() {
            for gather in &mut gathers {
                class.reserve(gather)?;
            }
        }
        for endpoint in endpoints {
            let gather = gathers
                .iter_mut()
                .find(|gather| gather.source == endpoint.source)
                .ok_or_else(|| failure("unexpected bigint source"))?;
            let gamma = draw(transcript)?;
            gather.value += gamma * endpoint.value;
            for (offset, omega) in &endpoint.weights {
                gather.add_registered_weight(
                    PortProvider::Bigint(endpoint.ordinal),
                    *offset,
                    gamma,
                    omega,
                )?;
            }
        }
        let mut members = MEMBERSHIP_SOURCES.map(OffsetGather::new);
        for gather in &mut members {
            gather.weights.reserve_exact(membership.len());
        }
        for (ordinal, values, weights) in membership {
            for ((gather, value), omega) in members.iter_mut().zip(values).zip(weights) {
                let gamma = draw(transcript)?;
                gather.value += gamma * value;
                gather.weights.push(OffsetWeight {
                    provider: PortProvider::Bigint(ordinal),
                    offset: 0,
                    omega: omega.scaled(gamma),
                });
            }
        }
        gathers.extend(members);
        Ok(Self { gathers })
    }

    pub fn port_prefix<'a>(
        &'a self,
        placement: &BigintPlacement,
        pending: &'a PendingCycleClaim,
        deltas: &[F128],
    ) -> Result<Option<PortPrefix<'a>>, PortError> {
        let shape = PortError::Geometry("port weights disagree with the bridge prefix");
        if self.gathers.len() != pending.alphas.len() {
            return Err(shape);
        }
        let geometry = port_geometries(placement)?;
        PortPrefix::new(
            geometry.into_iter(),
            self.gathers.iter().zip(pending.alphas.iter().copied()),
            &pending.r_bit,
            deltas,
        )
    }

    pub fn gathers(&self) -> &[OffsetGather] {
        &self.gathers
    }

    pub(crate) fn prefix_claims(&self) -> Vec<SourceGather> {
        self.gathers
            .iter()
            .map(OffsetGather::prefix_claim)
            .collect()
    }

    pub(crate) fn cycle_member(
        &self,
        families: &FamilyDescriptor,
        pending: &PendingCycleClaim,
        cycle: &BigintCycleValues,
        native: &RouterCycleValues,
    ) -> Result<BigintCycles, VerifierError> {
        if pending.alphas.len() != self.gathers.len() {
            return Err(failure("one host coefficient per bigint gather"));
        }
        let inc = cycle
            .inc
            .or_else(|| native.inc_link())
            .ok_or_else(|| failure("missing bigint increment"))?;
        let mut weights = cycle.pushed.as_slice();
        let mut terminal = F128::default();
        for (gather, &alpha) in self.gathers.iter().zip(&pending.alphas) {
            let (group, rest) = weights
                .split_at_checked(gather.weights.len())
                .ok_or_else(|| failure("missing bigint pushed weight"))?;
            weights = rest;
            let source = gather
                .source
                .native_claim(native, &[inc], &pending.r_bit)?
                .value;
            terminal += alpha * group.iter().copied().sum::<F128>() * source;
        }
        if !weights.is_empty() {
            return Err(failure("extra bigint pushed weights"));
        }
        Ok(BigintCycles {
            degrees: vec![CYCLE_DEGREE; families.log_T()],
            input: pending.residual,
            outputs: cycle.fields(),
            terminal,
        })
    }

    pub fn prepare<T: FieldTranscript<F128>>(
        &self,
        placement: &BigintPlacement,
        cycle: &BigintCycleValues,
        r_bit: &[F128],
        r_3: &[F128],
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Vec<BigintRecordReduction>, BinaryJoltVerifierError> {
        if cycle.coverage.len() != placement.classes().len() {
            return Err(failure("bigint coverage count").into());
        }
        if cycle.lane != F128::default() || cycle.owned_tag.unwrap_or_default() != F128::default() {
            return Err(failure("obsolete bigint lane value").into());
        }
        vectors.phase(transcript, PhaseSite::BigintRecord, |draws| {
            let count = pushed_count(placement)?;
            if count != cycle.pushed.len() {
                return Err(failure("bigint pushed weight count").into());
            }
            let coefficients = draws.linear_scalars(count)?;
            let classes = placement.classes();
            let [_, _, advice, imm] = self.gathers.as_slice() else {
                return Err(failure("missing bigint membership sources").into());
            };
            classes
                .iter()
                .zip(&cycle.coverage)
                .enumerate()
                .map(|(index, (class, &coverage))| {
                    let mut weights = Omega::with_capacity(MEMBERSHIP_SOURCES.len());
                    let mut input = F128::default();
                    for (gather, slot) in [(advice, index), (imm, index + classes.len())] {
                        let weight = gather
                            .weights
                            .get(index)
                            .filter(|w| {
                                w.provider == PortProvider::Bigint(class.ordinal()) && w.offset == 0
                            })
                            .ok_or_else(|| failure("unexpected bigint weight"))?;
                        let beta = *coefficients
                            .get(slot)
                            .ok_or_else(|| failure("missing bigint coefficient"))?;
                        input += beta
                            * *cycle
                                .pushed
                                .get(slot)
                                .ok_or_else(|| failure("missing bigint push"))?;
                        weights.add_scaled(beta, &weight.omega);
                    }
                    let beta = draws.scalar()?;
                    BigintRecordReduction::prepare(
                        class,
                        weights,
                        beta,
                        input + beta * coverage,
                        r_bit,
                        r_3,
                        draws,
                    )
                })
                .collect()
        })
    }
}

pub fn increment_claim<T: FieldTranscript<F128>>(
    value: Option<F128>,
    families: &FamilyDescriptor,
    r_bit: &[F128],
    transcript: &mut T,
) -> Result<Option<BitsColumnClaim<F128>>, VerifierError> {
    value.map_or(Ok(None), |inc| {
        ReadPlan::new([SourceId::RamPost], families.layout())?.column_claim(
            &[inc],
            r_bit,
            transcript,
        )
    })
}

pub(crate) struct BigintCycles {
    degrees: Vec<usize>,
    input: F128,
    outputs: Vec<F128>,
    terminal: F128,
}

impl HostedMember for BigintCycles {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    fn expected_final_claim(&self, _: &[F128]) -> Result<F128, VerifierError> {
        Ok(self.terminal)
    }
}
