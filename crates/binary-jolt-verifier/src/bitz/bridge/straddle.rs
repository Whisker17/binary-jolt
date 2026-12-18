//! Misaligned value identities. Each public tile restricts a record equality
//! to a low-coordinate window and shares its class's backward bit weights.

use super::claims::{MixedClaim, SourceGather, SourceId};
use super::ports::{
    register_port_gathers_with, OffsetGather, OffsetWeight, PortGatherEndpoint,
    PortGeometry as ProviderGeometry, PortPrefix, PortProvider,
};
use super::reads::ReadPlan;
use super::weights::{Omega, OmegaTensor, TableBits, MAX_TERMS};
use super::{draw, failure};
use crate::admission::descriptor::Certificate;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::{PhaseSite, VectorChallenges};
use crate::points::{eq_index, equality_table};
use crate::stages::reduce::cycles::family::{RecordPieces, TensorClaim, Window};
use crate::stages::reduce::ports::{delta_bit, result_bit, PortGeometry};
use crate::transcript::Fields128;
use binary_jolt_arith::family::capacity::{RecordEntries, RecordType};
use binary_jolt_arith::straddle::{Family, Pair};
use binary_jolt_arith::FamilyKind;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use std::sync::Arc;

type ResultOf<T> = Result<T, BinaryJoltVerifierError>;
const SHAPE: ProofDecodeError = ProofDecodeError::ProofShape;

pub(crate) fn point_width(slot: usize, m: usize) -> Result<usize, ProofDecodeError> {
    let family = *Family::ALL.get(slot).ok_or(SHAPE)?;
    Ok(Certificate::straddle_value_width(family, m))
}

type Maps = [Arc<Vec<F128>>; 3];

fn backwards(family: Family, pair: Pair, bits: &[F128]) -> ResultOf<Maps> {
    let mut words = [vec![F128::default(); 64], vec![F128::default(); 64]];
    let mut trace = vec![F128::default(); 64];
    for (i, &weight) in bits.iter().enumerate() {
        let bit = match family {
            Family::StraddleLoad => {
                *trace.get_mut(i).ok_or(SHAPE)? = weight;
                let Some(bit) = result_bit(pair, i) else {
                    continue;
                };
                bit
            }
            Family::StraddleStore => {
                let Some(v) = delta_bit(pair, i / 64, i % 64) else {
                    continue;
                };
                *trace.get_mut(v).ok_or(SHAPE)? += weight;
                i
            }
        };
        // Sign extension can map many output coordinates to the same input.
        *words
            .get_mut(bit / 64)
            .and_then(|w| w.get_mut(bit % 64))
            .ok_or(SHAPE)? += weight;
    }
    let [low, high] = words;
    Ok([trace, low, high].map(Arc::new))
}

fn tile_weights(
    family: Family,
    entries: &RecordEntries,
    records: &[F128],
    bits: &[F128],
    mut mapper: impl FnMut(Family, Pair, &[F128]) -> ResultOf<Maps>,
) -> ResultOf<[Omega; 3]> {
    let mut terms = [Vec::new(), Vec::new(), Vec::new()];
    let mut maps: Vec<Option<Maps>> = vec![None; family.pairs().len()];
    let tiles = entries
        .class_tiles(FamilyKind::from_code(family.kind()).ok_or(SHAPE)?)
        .map_err(|_| SHAPE)?;
    for tile in tiles.tiles() {
        let (RecordType::StraddleLoad(h) | RecordType::StraddleStore(h)) = tile.class_id else {
            return Err(SHAPE.into());
        };
        let index = usize::from(h);
        let map = maps.get_mut(index).ok_or(SHAPE)?;
        let map = match map {
            Some(map) => map,
            None => map.insert(mapper(
                family,
                *family.pairs().get(index).ok_or(SHAPE)?,
                bits,
            )?),
        };
        let (low, high) = records
            .split_at_checked(tile.log_size as usize)
            .ok_or(SHAPE)?;
        let scale = eq_index(high, (tile.global_start >> tile.log_size) as usize)
            .map_err(|e| failure(e.to_string()))?;
        for (term, table) in terms.iter_mut().zip(map.iter()) {
            term.push(
                OmegaTensor::with_shared_table(
                    tile.global_start as usize,
                    low.to_vec(),
                    TableBits::Word,
                    Arc::clone(table),
                )?
                .scaled(scale),
            );
        }
    }
    // The statement bounds the number of public tiles. Each tile is one
    // tensor, even when a family has more tiles than one BitZ endpoint.
    Ok(terms.map(Omega::from_public_tiles))
}

pub struct ValuePoint {
    pub slot: usize,
    pub records: Vec<F128>,
    pub theta: Vec<F128>,
    pub terms: [Omega; 3],
}

impl ValuePoint {
    pub fn draw<T: FieldTranscript<F128>>(
        geometry: &PortGeometry,
        entries: &RecordEntries,
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> ResultOf<Self> {
        let family = geometry.family.lowering.straddle_family().ok_or(SHAPE)?;
        let slot = usize::from(family == Family::StraddleStore);
        let m = geometry.family.records;
        let width = point_width(slot, m)?;
        let mut records = vectors.phase(transcript, PhaseSite::StraddleValue(slot), |draws| {
            draws.point_scalars(width)
        })?;
        let theta = records.split_off(m);
        let bits = equality_table(&theta).map_err(|e| failure(e.to_string()))?;
        let terms = tile_weights(family, entries, &records, &bits, backwards)?;
        Ok(Self {
            slot,
            records,
            theta,
            terms,
        })
    }

    pub fn register<T: FieldTranscript<F128>>(
        self,
        geometry: &PortGeometry,
        values: &[F128],
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> ResultOf<Registration> {
        if values.len() != 3 + self.slot || values.iter().copied().sum::<F128>() != F128::default()
        {
            return Err(failure("misaligned value identity").into());
        }
        transcript
            .append(&Fields128::new(values, values.len()).map_err(|e| failure(e.to_string()))?);
        let (&trace_value, ports) = values.split_first().ok_or(SHAPE)?;
        let [trace, low, high] = self.terms;
        let (provider, source, committed) = if self.slot == 0 {
            (PortProvider::StraddleLoad, SourceId::RdOut, Vec::new())
        } else {
            let claim = delta_claim(
                geometry,
                &self.records,
                &self.theta,
                *values.last().ok_or(SHAPE)?,
            )?;
            (
                PortProvider::StraddleStore,
                SourceId::RdPreValue,
                vec![claim],
            )
        };
        let m = self.records.len();
        let trace = if trace.term_count() == 0 {
            vec![(source, trace)]
        } else {
            trace
                .table_tensors()
                .chunks(MAX_TERMS)
                .map(|chunk| Ok((source, Omega::tensors(chunk.to_vec())?)))
                .collect::<ResultOf<Vec<_>>>()?
        };
        let [lambda, lo, hi] =
            vectors.phase(transcript, PhaseSite::StraddleGather(self.slot), |draws| {
                draws.gather_lambdas::<3>()
            })?;
        let (mut trace, committed) = MixedClaim::register_with(
            vec![MixedClaim {
                trace,
                trace_value,
                committed,
            }],
            m,
            || Ok(lambda),
        )?;
        let endpoints = [low, high]
            .into_iter()
            .zip(ports)
            .enumerate()
            .map(|(offset, (omega, &value))| PortGatherEndpoint {
                source: SourceId::RamPre,
                value,
                weights: vec![OffsetWeight {
                    provider,
                    offset,
                    omega,
                }],
            })
            .collect::<Vec<_>>();
        let mut lanes = [lo, hi].into_iter();
        let [ram, _] = register_port_gathers_with(&endpoints, || {
            lanes
                .next()
                .ok_or_else(|| failure("missing lane coefficient"))
        })?;
        Ok(Registration {
            slot: self.slot,
            trace: trace.pop().ok_or(SHAPE)?,
            ram,
            committed,
            geometry: ProviderGeometry {
                provider,
                ports: 1,
                words: 2,
                lane_bits: 1,
                records: m,
            },
        })
    }
}

/// The full committed increment, including the allocated ranks beyond the live prefix.
pub fn delta_claim(
    geometry: &PortGeometry,
    records: &[F128],
    theta: &[F128],
    value: F128,
) -> ResultOf<TensorClaim> {
    if geometry.family.lowering.straddle_family() != Some(Family::StraddleStore)
        || theta.len() != 7
        || records.len() != geometry.family.records
    {
        return Err(SHAPE.into());
    }
    let pieces =
        RecordPieces::new(geometry.capacity()?, records.to_vec(), &geometry.rects).ok_or(SHAPE)?;
    let mut reads = Vec::new();
    let bits = equality_table(theta).map_err(|e| failure(e.to_string()))?;
    pieces
        .append(&mut reads, 0, vec![Window::Table(bits)], 0)
        .ok_or(SHAPE)?;
    Ok(TensorClaim { reads, value })
}

pub struct Registration {
    pub slot: usize,
    pub trace: SourceGather,
    pub ram: OffsetGather,
    pub geometry: ProviderGeometry,
    pub committed: Vec<TensorClaim>,
}

#[derive(Default)]
pub struct Straddles(pub Vec<Registration>);

impl Straddles {
    pub fn plan(&self) -> ReadPlan {
        ReadPlan::straddle(self.0.len())
    }
    pub fn traces(&self) -> Vec<SourceGather> {
        self.0.iter().map(|r| r.trace.clone()).collect()
    }
    pub fn claims(&mut self) -> Vec<TensorClaim> {
        self.0
            .iter_mut()
            .flat_map(|r| std::mem::take(&mut r.committed))
            .collect()
    }
    pub fn bind(
        &self,
        outputs: &[F128],
        transcript: &mut impl FieldTranscript<F128>,
    ) -> ResultOf<Bound> {
        let (weights, reads) = outputs.split_at_checked(self.0.len()).ok_or(SHAPE)?;
        let mut traces = Vec::new();
        for (registration, &weight) in self.0.iter().zip(weights) {
            let beta = draw(transcript)?;
            traces.push((registration.trace.omega.clone().scaled(beta), weight * beta));
        }
        if !reads.is_empty() {
            return Err(SHAPE.into());
        }
        Ok(Bound { traces })
    }
    pub fn prefix<'a>(
        &'a self,
        r_bit: &'a [F128],
        alpha: F128,
        bound: &Bound,
    ) -> ResultOf<Option<PortPrefix<'a>>> {
        let mut prefix = PortPrefix::new(
            self.0.iter().map(|r| r.geometry.clone()),
            self.0.iter().map(|r| (&r.ram, alpha)),
            r_bit,
            &[],
        )?;
        if bound.traces.len() != self.0.len() {
            return Err(SHAPE.into());
        }
        for (registration, trace) in self.0.iter().zip(&bound.traces) {
            prefix
                .as_mut()
                .ok_or(SHAPE)?
                .attach(registration.geometry.provider.family(), trace.clone())?;
        }
        Ok(prefix)
    }
}

#[derive(Default)]
pub struct Bound {
    traces: Vec<(Omega, F128)>,
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed public class declarations")]
mod tests {
    use super::*;
    use crate::stages::reduce::ports::{delta_words, result_word, tests::random_fields};
    use binary_jolt_arith::family::capacity::RecordEntry;
    use binary_jolt_arith::AccessKind;
    use std::collections::HashSet;

    // keep: (c) the three reduced gathers equal the Boolean sums for every load and store pair
    #[test]
    #[expect(
        clippy::indexing_slicing,
        reason = "fixed two-lane words and three gather sources"
    )]
    fn straddle_gathers_match_boolean_sums_at_random_points() {
        let mut fields = random_fields(0x65a7_12fb_faa7_becc);
        let mut point = |n| fields.by_ref().take(n).collect::<Vec<_>>();
        for family in Family::ALL {
            let slot = family as usize;
            let pairs = family.pairs();
            let entries = RecordEntries::new(pairs.iter().map(|&pair| {
                RecordEntry::new(RecordType::straddle(pair).unwrap(), 3, Some(3)).unwrap()
            }))
            .unwrap();
            let m = (3 * pairs.len()).next_power_of_two().ilog2() as usize;
            for _ in 0..3 {
                let (u, rho, theta, bit) = (point(m), point(m), point(6 + slot), point(6));
                let bits = equality_table(&theta).unwrap();
                let terms = tile_weights(family, &entries, &u, &bits, backwards).unwrap();
                let mut direct = [F128::default(); 3];
                // Each class has a tied two-row tile followed by a singleton after all pairs.
                for (h, &pair) in pairs.iter().enumerate() {
                    let rank_weight = [2 * h, 2 * h + 1, 2 * pairs.len() + h]
                        .into_iter()
                        .map(|rank| eq_index(&u, rank).unwrap() * eq_index(&rho, rank).unwrap())
                        .sum::<F128>();
                    for (source, total) in direct.iter_mut().enumerate() {
                        for b in 0..64 {
                            let mut words = [0u64; 3];
                            words[source] = 1 << b;
                            let [register, low, high] = words;
                            let out = match family {
                                Family::StraddleLoad => {
                                    [register ^ result_word(pair, [low, high]), 0]
                                }
                                Family::StraddleStore => delta_words(pair, [low, high], register),
                            };
                            let value = bits
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| out[i / 64] >> (i % 64) & 1 != 0)
                                .map(|(_, weight)| *weight)
                                .sum::<F128>();
                            *total += rank_weight * eq_index(&bit, b).unwrap() * value;
                        }
                    }
                }
                assert_eq!(
                    terms.map(|term| term.evaluate(&rho, &bit).unwrap()),
                    direct,
                    "{family:?}"
                );
            }
        }
    }

    // keep: (c) repeated tiles share one extraction map per live class, even beyond 64 tiles
    #[test]
    fn straddle_maps_only_live_classes() {
        for family in Family::ALL {
            for active in [1, family.pairs().len()] {
                let entries =
                    RecordEntries::new(family.pairs().iter().enumerate().map(|(i, &pair)| {
                        let live = if i < active { 127 } else { 0 };
                        RecordEntry::new(RecordType::straddle(pair).unwrap(), 128, Some(live))
                            .unwrap()
                    }))
                    .unwrap();
                let bits = vec![
                    F128::from_raw(1);
                    if family == Family::StraddleLoad {
                        64
                    } else {
                        128
                    }
                ];
                let mut calls = Vec::new();
                let terms = tile_weights(
                    family,
                    &entries,
                    &[F128::default(); 12],
                    &bits,
                    |family, pair, bits| {
                        calls.push(pair);
                        backwards(family, pair, bits)
                    },
                )
                .unwrap();
                assert_eq!(calls.len(), active);
                assert!(family
                    .pairs()
                    .iter()
                    .take(active)
                    .all(|pair| calls.contains(pair)));
                for term in terms {
                    assert_eq!(term.term_count(), 7 * active);
                    let tables = term
                        .table_tensors()
                        .iter()
                        .map(|t| t.table().as_ptr())
                        .collect::<HashSet<_>>();
                    assert_eq!(tables.len(), active);
                }
            }
        }
    }

    // keep: (c) a sign bit is weighted by every output coordinate that copies it
    #[test]
    fn straddle_lw_at_six_combines_all_sign_copies() {
        let bits = equality_table(&[F128::from_raw(7); 6]).unwrap();
        let [_, _, high] = backwards(
            Family::StraddleLoad,
            Pair {
                kind: AccessKind::LW,
                offset: 6,
            },
            &bits,
        )
        .unwrap();
        assert_eq!(
            high.get(15).copied(),
            Some(bits.iter().skip(31).copied().sum::<F128>())
        );
    }
}
