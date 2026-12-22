use super::claims::{SourceGather, SourceId};
use super::weights::{active::port_lane, Omega, TermLimit, WeightContractions, WORD_BITS};
use super::{draw, failure};
use crate::error::BinaryJoltVerifierError;
use crate::points::eq_index;
use crate::stages::reduce::ports::PortError;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{keccak::KeccakPartition, MemoryFamily};
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use std::borrow::Cow;
use std::collections::{btree_map::Entry, BTreeMap};
use std::sync::Mutex;

pub mod prefix;

/// The native port provider named in a gather key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PortProvider {
    StraddleLoad,
    StraddleStore,
    Bigint(usize),
    Keccak(KeccakPartition),
}

impl PortProvider {
    pub fn family(self) -> usize {
        let (kind, slot) = match self {
            Self::StraddleLoad => return Family::StraddleLoad.ram_port_id(),
            Self::StraddleStore => return Family::StraddleStore.ram_port_id(),
            Self::Bigint(ordinal) => (MemoryFamily::Bigint, ordinal),
            Self::Keccak(partition) => (MemoryFamily::Keccak, partition.index()),
        };
        256 * usize::from(kind.kind()) + slot
    }

    pub fn bigint_ordinal(self) -> Option<usize> {
        match self {
            Self::Bigint(ordinal) => Some(ordinal),
            Self::Keccak(_) | Self::StraddleLoad | Self::StraddleStore => None,
        }
    }
}

#[derive(Clone)]
pub struct PortGeometry {
    pub provider: PortProvider,
    pub ports: usize,
    pub words: usize,
    pub lane_bits: usize,
    pub records: usize,
}

#[derive(Clone, Debug)]
pub struct OffsetGather {
    pub source: SourceId,
    pub value: F128,
    /// The weights the cycle join pushes, one per gathered pointer offset.
    pub weights: Vec<OffsetWeight>,
    /// Port mode: the RAM views' weights, which read `M` at the call's word
    /// addresses. Only the prefix gathers them; `c_mem` and `c_{Δ,c}` carry
    /// them out of `c_trace`.
    ports: BTreeMap<(PortProvider, usize), Omega>,
}

impl OffsetGather {
    pub fn new(source: SourceId) -> Self {
        Self {
            source,
            value: F128::default(),
            weights: Vec::new(),
            ports: BTreeMap::new(),
        }
    }

    pub(crate) fn prefix_claim(&self) -> SourceGather {
        SourceGather {
            source: self.source,
            omega: Omega::default(),
            value: self.value,
        }
    }

    /// Combines one endpoint into a port key without exceeding its tensor budget.
    pub fn add_port_weight(
        &mut self,
        provider: PortProvider,
        offset: usize,
        coefficient: F128,
        omega: &Omega,
    ) -> Result<(), TermLimit> {
        match self.ports.entry((provider, offset)) {
            Entry::Occupied(mut entry) => entry.get_mut().try_add_scaled(coefficient, omega),
            Entry::Vacant(entry) => {
                let mut combined = Omega::default();
                combined.try_add_scaled(coefficient, omega)?;
                let _ = entry.insert(combined);
                Ok(())
            }
        }
    }

    pub fn port_weights(&self) -> impl Iterator<Item = (PortProvider, usize, &Omega)> {
        self.ports
            .iter()
            .map(|(&(provider, offset), omega)| (provider, offset, omega))
    }

    pub(super) fn add_straddle_weight(
        &mut self,
        provider: PortProvider,
        offset: usize,
        coefficient: F128,
        omega: Cow<'_, Omega>,
    ) -> Result<(), VerifierError> {
        // One endpoint per lane, with at most one tensor per public tile.
        let Entry::Vacant(slot) = self.ports.entry((provider, offset)) else {
            return Err(failure("invalid straddle lane weight"));
        };
        if omega.term_count() > u32::BITS as usize * Family::StraddleLoad.pairs().len() {
            return Err(failure("invalid straddle lane weight"));
        }
        let _ = slot.insert(omega.into_owned().scaled(coefficient));
        Ok(())
    }

    pub(super) fn reserve_port_key(&mut self, provider: PortProvider, offset: usize, terms: usize) {
        let _ = self
            .ports
            .insert((provider, offset), Omega::with_capacity(terms));
    }

    pub(super) fn add_registered_weight(
        &mut self,
        provider: PortProvider,
        offset: usize,
        coefficient: F128,
        omega: &Omega,
    ) -> Result<(), VerifierError> {
        let weight = self
            .ports
            .get_mut(&(provider, offset))
            .ok_or_else(|| failure("unexpected bigint word offset"))?;
        // Each registered endpoint has its own cap even when two endpoints share a word.
        weight.add_scaled(coefficient, omega);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct OffsetWeight {
    pub provider: PortProvider,
    pub offset: usize,
    pub omega: Omega,
}

/// An unbatched RAM equation from a port provider.
pub struct PortGatherEndpoint {
    pub source: SourceId,
    pub value: F128,
    pub weights: Vec<OffsetWeight>,
}

/// Register the independent RamPre and RamPost equations. All endpoint values
/// are fixed before the coefficients that combine the equations by source.
pub fn register_port_gathers(
    endpoints: &[PortGatherEndpoint],
    transcript: &mut impl FieldTranscript<F128>,
) -> Result<[OffsetGather; 2], BinaryJoltVerifierError> {
    register_port_gathers_with(endpoints, || draw(transcript))
}

pub(super) fn register_port_gathers_with(
    endpoints: &[PortGatherEndpoint],
    mut next: impl FnMut() -> Result<F128, VerifierError>,
) -> Result<[OffsetGather; 2], BinaryJoltVerifierError> {
    let mut gathers = [SourceId::RamPre, SourceId::RamPost].map(OffsetGather::new);
    for endpoint in endpoints {
        let gather = gathers
            .iter_mut()
            .find(|gather| gather.source == endpoint.source)
            .ok_or_else(|| failure("port gather endpoint must read RAM"))?;
        let coefficient = next()?;
        gather.value += coefficient * endpoint.value;
        for weight in &endpoint.weights {
            match weight.provider {
                PortProvider::StraddleLoad | PortProvider::StraddleStore => {
                    gather.add_straddle_weight(
                        weight.provider,
                        weight.offset,
                        coefficient,
                        Cow::Borrowed(&weight.omega),
                    )?;
                }
                PortProvider::Bigint(_) | PortProvider::Keccak(_) => gather.add_port_weight(
                    weight.provider,
                    weight.offset,
                    coefficient,
                    &weight.omega,
                )?,
            }
        }
    }
    Ok(gathers)
}

/// Which virtual view a port member reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PortView {
    /// The old-word weight from both RAM gathers.
    In,
    /// The new-word weight from RamPost, which also multiplies the increment.
    Out,
}

impl PortView {
    pub const ALL: [Self; 2] = [Self::In, Self::Out];

    pub fn index(self) -> usize {
        match self {
            Self::In => 0,
            Self::Out => 1,
        }
    }

    pub fn includes(self, source: SourceId) -> bool {
        match self {
            Self::In => matches!(source, SourceId::RamPre | SourceId::RamPost),
            Self::Out => source == SourceId::RamPost,
        }
    }
}

/// A provider's prefix coefficient and word weight, before the live selector.
pub struct PortLaneWeight<'a> {
    pub source: SourceId,
    pub port: usize,
    pub lane: usize,
    pub coefficient: F128,
    pub omega: &'a Omega,
}

/// The pushed word weights and delta of one occupied provider.
pub struct PortWeights<'a> {
    pub r_bit: &'a [F128],
    pub lanes: Vec<PortLaneWeight<'a>>,
    pub(crate) lane_bits: usize,
    pub(crate) records: usize,
    pub(crate) delta: F128,
    pub(crate) trace: Option<(Omega, F128)>,
    pub(crate) ports: usize,
    contractions: Mutex<PortContractions>,
}

#[derive(Default)]
struct PortContractions {
    record: Vec<F128>,
    values: Vec<F128>,
}

impl PortWeights<'_> {
    pub(crate) fn evaluate_pushed(
        &self,
        port: usize,
        view: PortView,
        point: &[F128],
    ) -> Result<F128, PortError> {
        let shape = || PortError::Geometry("missing virtual port weight");
        if port >= self.ports {
            return Err(shape());
        }
        let (lane, record) = point
            .split_at_checked(self.lane_bits)
            .filter(|(_, record)| record.len() == self.records)
            .ok_or_else(shape)?;
        let mut contracted = self.contractions.lock().map_err(|_| shape())?;
        if contracted.record != record || contracted.values.len() != self.lanes.len() {
            let mut tensors = WeightContractions::default();
            let values = self
                .lanes
                .iter()
                .map(|weight| {
                    tensors
                        .evaluate(weight.omega, record, self.r_bit)
                        .map(|value| weight.coefficient * value)
                        .map_err(|_| shape())
                })
                .collect::<Result<_, _>>()?;
            contracted.record = record.to_vec();
            contracted.values = values;
        }
        if lane.len() <= 5 {
            let mut lane_eq = [F128::from_raw(1); 32];
            let mut width = 1usize;
            for &coord in lane {
                if let Some((low, high)) = lane_eq
                    .get_mut(..2 * width)
                    .map(|slice| slice.split_at_mut(width))
                {
                    for (l, h) in low.iter_mut().zip(high) {
                        let p = *l * coord;
                        *l += p;
                        *h = p;
                    }
                }
                width *= 2;
            }
            let table = lane_eq.get(..width).unwrap_or_default();
            let mut sum = F128::zero();
            for (weight, &value) in self.lanes.iter().zip(&contracted.values) {
                if weight.port == port && view.includes(weight.source) {
                    let w = *table.get(weight.lane).ok_or_else(shape)?;
                    sum = crate::field::add_product(sum, w, value);
                }
            }
            return Ok(sum);
        }
        self.lanes
            .iter()
            .zip(&contracted.values)
            .filter(|(weight, _)| weight.port == port && view.includes(weight.source))
            .try_fold(F128::zero(), |sum, (weight, &value)| {
                Ok(sum + eq_index(lane, weight.lane)? * value)
            })
    }

    /// The port count, lane bits and record bits of the admitted provider.
    pub fn geometry(&self) -> (usize, usize, usize) {
        (self.ports, self.lane_bits, self.records)
    }
}

/// The registered prefix weights and exit residuals read by `reduce.ports`.
pub struct PortPrefix<'a>(BTreeMap<usize, PortWeights<'a>>);

impl<'a> PortPrefix<'a> {
    pub fn new(
        geometries: impl ExactSizeIterator<Item = PortGeometry>,
        gathers: impl IntoIterator<Item = (&'a OffsetGather, F128)>,
        r_bit: &'a [F128],
        deltas: &[F128],
    ) -> Result<Option<Self>, PortError> {
        let shape = PortError::Geometry("port weights disagree with the bridge prefix");
        if r_bit.len() != WORD_BITS {
            return Err(shape);
        }
        if geometries.len() == 0 && deltas.is_empty() {
            return Ok(None);
        }
        let mut families = BTreeMap::new();
        let mut deltas = deltas.iter();
        for geometry in geometries {
            let delta = match geometry.provider {
                PortProvider::StraddleLoad | PortProvider::StraddleStore => F128::zero(),
                PortProvider::Bigint(_) | PortProvider::Keccak(_) => {
                    *deltas.next().ok_or_else(|| shape.clone())?
                }
            };
            if families
                .insert(
                    geometry.provider,
                    (
                        PortWeights {
                            r_bit,
                            lanes: Vec::new(),
                            lane_bits: geometry.lane_bits,
                            records: geometry.records,
                            delta,
                            trace: None,
                            ports: geometry.ports,
                            contractions: Mutex::default(),
                        },
                        geometry.words,
                    ),
                )
                .is_some()
            {
                return Err(shape);
            }
        }
        if deltas.next().is_some() {
            return Err(shape);
        }
        for (gather, coefficient) in gathers {
            for (kind, offset, omega) in gather.port_weights() {
                let (weights, words) = families.get_mut(&kind).ok_or_else(|| shape.clone())?;
                let (port, lane) = port_lane(offset, *words)
                    .filter(|&(port, _)| port < weights.ports)
                    .ok_or_else(|| shape.clone())?;
                weights.lanes.push(PortLaneWeight {
                    source: gather.source,
                    port,
                    lane,
                    coefficient,
                    omega,
                });
            }
        }
        let families = families
            .into_iter()
            .map(|(provider, (weights, _))| (provider.family(), weights))
            .collect();
        Ok(Some(Self(families)))
    }

    /// Joins disjoint provider inventories at the shared slot point.
    pub fn join(bigint: Option<Self>, hash: Option<Self>) -> Option<Self> {
        match (bigint, hash) {
            (Some(mut bigint), Some(hash)) => {
                bigint.0.extend(hash.0);
                Some(bigint)
            }
            (bigint, hash) => bigint.or(hash),
        }
    }

    pub(super) fn attach(&mut self, family: usize, trace: (Omega, F128)) -> Result<(), PortError> {
        let weights = self
            .0
            .get_mut(&family)
            .ok_or(PortError::Geometry("missing straddle prefix"))?;
        weights.trace = Some(trace);
        Ok(())
    }

    pub fn weights(&self, family: usize) -> Option<&PortWeights<'a>> {
        self.0.get(&family)
    }

    /// Snapshots this borrowed prefix into an owned carrier for device verifier replay.
    pub fn to_owned(&self) -> OwnedPortPrefix {
        OwnedPortPrefix(
            self.0
                .iter()
                .map(|(family, weights)| OwnedPortFamilyPrefix {
                    family: *family,
                    r_bit: weights.r_bit.to_vec(),
                    lanes: weights
                        .lanes
                        .iter()
                        .map(|lane| OwnedPortLaneWeight {
                            source: lane.source,
                            port: lane.port,
                            lane: lane.lane,
                            coefficient: lane.coefficient,
                            omega: lane.omega.clone(),
                        })
                        .collect(),
                    lane_bits: weights.lane_bits,
                    records: weights.records,
                    delta: weights.delta,
                    trace: weights.trace.clone(),
                    ports: weights.ports,
                })
                .collect(),
        )
    }
}

#[derive(Clone)]
struct OwnedPortLaneWeight {
    source: SourceId,
    port: usize,
    lane: usize,
    coefficient: F128,
    omega: Omega,
}

#[derive(Clone)]
struct OwnedPortFamilyPrefix {
    family: usize,
    r_bit: Vec<F128>,
    lanes: Vec<OwnedPortLaneWeight>,
    lane_bits: usize,
    records: usize,
    delta: F128,
    trace: Option<(Omega, F128)>,
    ports: usize,
}

/// Owned snapshot of [`PortPrefix`] for replaying `reduce.ports` verification.
#[derive(Clone)]
pub struct OwnedPortPrefix(Vec<OwnedPortFamilyPrefix>);

impl OwnedPortPrefix {
    /// Borrows this snapshot as a verifier [`PortPrefix`].
    pub fn as_prefix(&self) -> PortPrefix<'_> {
        PortPrefix(
            self.0
                .iter()
                .map(|entry| {
                    (
                        entry.family,
                        PortWeights {
                            r_bit: &entry.r_bit,
                            lanes: entry
                                .lanes
                                .iter()
                                .map(|lane| PortLaneWeight {
                                    source: lane.source,
                                    port: lane.port,
                                    lane: lane.lane,
                                    coefficient: lane.coefficient,
                                    omega: &lane.omega,
                                })
                                .collect(),
                            lane_bits: entry.lane_bits,
                            records: entry.records,
                            delta: entry.delta,
                            trace: entry.trace.clone(),
                            ports: entry.ports,
                            contractions: Mutex::default(),
                        },
                    )
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::bridge::weights::{OmegaTensor, MAX_TERMS};
    use crate::stages::reduce::ports::PushedWeight;
    use crate::transcript::recorded_fixture;
    use jolt_field::One;

    // keep: (c) Two Bigint endpoints at one offset have independent limits.
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed registered offset")]
    fn registered_offset_accumulates_bounded_lists() {
        let provider = PortProvider::Bigint(0);
        let mut gather = OffsetGather::new(SourceId::RamPre);
        gather.reserve_port_key(provider, 0, 80);
        let term = OmegaTensor::scalar_window(0, vec![]).unwrap();
        let list = Omega::tensors(vec![term; 40]).unwrap();
        for _ in 0..2 {
            gather
                .add_registered_weight(provider, 0, F128::one(), &list)
                .unwrap();
        }
        assert_eq!(gather.port_weights().next().unwrap().2.term_count(), 80);
    }

    // keep: (e) Combined hash weights reject the first tensor over the per-key cap.
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "all fixtures have valid tensor geometry"
    )]
    fn combined_port_key_checks_its_term_limit() {
        let provider = PortProvider::Keccak(KeccakPartition::Short);
        let mut gather = OffsetGather::new(SourceId::RamPre);
        let term = OmegaTensor::scalar_window(0, vec![]).unwrap();
        let full = Omega::tensors(vec![term.clone(); MAX_TERMS]).unwrap();
        let overflow = Omega::tensors(vec![term]).unwrap();
        gather
            .add_port_weight(provider, 1, F128::one(), &full)
            .unwrap();
        gather
            .add_port_weight(provider, 0, F128::one(), &overflow)
            .unwrap();
        assert_eq!(
            gather.add_port_weight(provider, 1, F128::one(), &overflow),
            Err(TermLimit {
                terms: MAX_TERMS + 1,
            })
        );
        assert!(gather
            .port_weights()
            .eq([(provider, 0, &overflow), (provider, 1, &full)]));
    }
    // keep: (e) The read-write port's old-word weight includes both gathers,
    // and only the RamPost weight can multiply the committed increment.
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed transcript and port fixtures")]
    fn register_port_views_use_already_bound_endpoints() {
        let provider = PortProvider::Keccak(KeccakPartition::Sponge);
        let r_bit = [F128::zero(); WORD_BITS];
        let value = F128::from_raw(7);
        let endpoints = [SourceId::RamPre, SourceId::RamPost].map(|source| PortGatherEndpoint {
            source,
            value,
            weights: vec![OffsetWeight {
                provider,
                offset: 0,
                omega: Omega::tensors(vec![OmegaTensor::word_window(0, vec![], &r_bit).unwrap()])
                    .unwrap(),
            }],
        });
        let [pre, post] =
            register_port_gathers(&endpoints, &mut recorded_fixture(b"hash port registration"))
                .unwrap();

        let mut literal = recorded_fixture(b"hash port registration");
        let pre_coefficient = literal.challenge().unwrap();
        let post_coefficient = literal.challenge().unwrap();
        assert_eq!(pre.value, pre_coefficient * value);
        assert_eq!(post.value, post_coefficient * value);

        let geometry = PortGeometry {
            provider,
            ports: 1,
            words: 25,
            lane_bits: 5,
            records: 0,
        };
        let prefix = PortPrefix::new(
            [geometry].into_iter(),
            [(&pre, F128::one()), (&post, F128::one())],
            &r_bit,
            &[F128::zero()],
        )
        .unwrap()
        .unwrap();
        let weights = prefix.weights(provider.family()).unwrap();
        let point = [F128::zero(); 5];
        assert_eq!(
            weights.evaluate(0, PortView::In, &point).unwrap(),
            pre_coefficient + post_coefficient
        );
        assert_eq!(
            weights.evaluate(0, PortView::Out, &point).unwrap(),
            post_coefficient
        );
    }
}
