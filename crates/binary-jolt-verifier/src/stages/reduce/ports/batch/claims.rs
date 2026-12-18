//! Each sent endpoint field as one tensor claim of batch `reduce.cycles`.

use super::super::endpoint::SegmentWeights;
use super::super::family::PortError;
use super::carrier::PortEndpoint;
use super::deferred::DeferredPortFamily;
use super::geometry::{PortFamilies, PortGeometry};
use crate::error::BinaryJoltVerifierError;
use crate::stages::link::keccak::RoutedClaims;
use crate::stages::reduce::cycles::family::{RecordPieces, RecordWindows, TensorClaim, Window};
use binary_jolt_arith::{FamilyKind, MemoryFamily};
use jolt_field::{Zero, F128};
use jolt_verifier::VerifierError;
use std::collections::BTreeMap;

/// One claim per sent field. Only full pointers store nonzero indicators
/// for the public zero records beyond capacity.
pub fn tensor_claims(
    geometry: &PortGeometry,
    endpoint: PortEndpoint,
) -> Result<Vec<TensorClaim>, PortError> {
    tensor_claims_with(geometry, endpoint, false)
}

fn tensor_claims_with(
    geometry: &PortGeometry,
    endpoint: PortEndpoint,
    fused: bool,
) -> Result<Vec<TensorClaim>, PortError> {
    let invalid = || PortError::Geometry("a segment read outside its rectangle");
    if endpoint.fields.len() != endpoint.values.len()
        || endpoint.record.len() != geometry.family.records
    {
        return Err(invalid());
    }
    let records = RecordPieces::new(geometry.capacity()?, endpoint.record, &geometry.rects)
        .ok_or_else(invalid)?;
    let mut zeros = Vec::new();
    let mut zero_mask = 0u64;
    let mut zero_overflow = false;
    if records.len() > 1 {
        zeros.extend(geometry.stored_zero_columns());
        // Blocks may share a segment. Each physical indicator contributes once.
        zeros.sort_unstable();
        zeros.dedup();
        for &(segment, _) in &zeros {
            if segment < u64::BITS as usize {
                zero_mask |= 1u64 << segment;
            } else {
                zero_overflow = true;
            }
        }
    }
    let suffix = (!zeros.is_empty()).then(|| records.suffix_mass());
    let extra = usize::from(!fused && records.len() > 1);
    let per_read = if fused { 1 } else { records.len() };
    endpoint
        .fields
        .into_iter()
        .zip(endpoint.values)
        .map(|(field, mut value)| {
            let mut dead = F128::zero();
            let mut reads = Vec::with_capacity(field.reads.len() * per_read);
            for read in field.reads {
                let mut windows =
                    Vec::with_capacity(if matches!(read.weights, SegmentWeights::Words { .. }) {
                        3 + extra
                    } else {
                        2 + extra
                    });
                match read.weights {
                    SegmentWeights::Columns(mut weights) => {
                        weights.resize(weights.len().next_power_of_two(), F128::zero());
                        windows.push(Window::Table(weights));
                    }
                    SegmentWeights::SharedColumns(table) => {
                        if fused || table.is_dense() {
                            windows.push(Window::SharedTable(table));
                        } else {
                            windows.push(Window::Table(table.to_dense_vec()));
                        }
                    }
                    SegmentWeights::Words { bits, lanes } => {
                        windows
                            .push(Window::shared_table(&bits, 0..bits.len()).ok_or_else(invalid)?);
                        windows.push(
                            Window::shared_table(&lanes, 0..lanes.len()).ok_or_else(invalid)?,
                        );
                    }
                }
                let has_zero = !zeros.is_empty()
                    && (zero_overflow
                        || (read.segment < u64::BITS as usize
                            && (zero_mask >> read.segment) & 1 != 0));
                if has_zero {
                    for &(segment, column) in &zeros {
                        if segment == read.segment {
                            let [weights] = windows.as_slice() else {
                                return Err(invalid());
                            };
                            dead += weights.at_vertex(column);
                        }
                    }
                }
                let table = windows.len() - 1;
                if fused {
                    records
                        .append_fused(&mut reads, read.segment, windows, table)
                        .ok_or_else(invalid)?;
                } else {
                    records
                        .append(&mut reads, read.segment, windows, table)
                        .ok_or_else(invalid)?;
                }
            }
            if let Some(suffix) = suffix {
                value += suffix * dead;
            }
            Ok(TensorClaim { reads, value })
        })
        .collect()
}

/// The port tensor claims of each memory-family kind, families in key order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortClaims {
    pub keccak: Vec<TensorClaim>,
    pub bigint: Vec<TensorClaim>,
    /// The straddle families' claims, which no `reduce.cycles` group takes
    /// before the router wiring.
    pub straddle: Vec<TensorClaim>,
    pub(crate) deferred_keccak: Vec<DeferredPortFamily>,
}

impl PortClaims {
    pub fn new(families: &[PortGeometry], endpoints: Vec<PortEndpoint>) -> Result<Self, PortError> {
        Self::build(families, endpoints, false)
    }

    pub(crate) fn new_fused(
        families: &[PortGeometry],
        endpoints: Vec<PortEndpoint>,
    ) -> Result<Self, PortError> {
        Self::build(families, endpoints, true)
    }

    fn build(
        families: &[PortGeometry],
        endpoints: Vec<PortEndpoint>,
        fused: bool,
    ) -> Result<Self, PortError> {
        if families.len() != endpoints.len() {
            return Err(PortError::Geometry("one endpoint per family"));
        }
        let mut claims = Self::default();
        for (geometry, mut endpoint) in families.iter().zip(endpoints) {
            if fused && endpoint.fields.len() == 1 {
                if let Some(deferred) = endpoint
                    .fields
                    .first_mut()
                    .and_then(|field| field.deferred.take())
                {
                    let family = DeferredPortFamily::from_deferred(
                        geometry,
                        deferred,
                        endpoint.values,
                        endpoint.record,
                    )?;
                    match geometry.kind() {
                        Ok(MemoryFamily::Keccak) => claims.deferred_keccak.push(family),
                        Ok(MemoryFamily::Bigint) => {
                            claims.bigint.push(RecordWindows::deferred_sentinel(family));
                        }
                        Err(_) if geometry.is_straddle() => {
                            claims
                                .straddle
                                .push(RecordWindows::deferred_sentinel(family));
                        }
                        Err(error) => return Err(error),
                    }
                    continue;
                }
            }
            let group = match geometry.kind() {
                Ok(MemoryFamily::Keccak) => &mut claims.keccak,
                Ok(MemoryFamily::Bigint) => &mut claims.bigint,
                Err(_) if geometry.is_straddle() => &mut claims.straddle,
                Err(error) => return Err(error),
            };
            group.extend(tensor_claims_with(geometry, endpoint, fused)?);
        }
        Ok(claims)
    }

    /// The verifier defers port endpoints until after the ordinary tensor
    /// claims. Keep that order when the prover materializes all endpoints.
    pub fn take_straddles(&mut self, mut delta: Vec<TensorClaim>) -> Vec<TensorClaim> {
        delta.append(&mut self.straddle);
        delta
    }

    /// Appends each kind's port claims to its prefix claims (the Keccak
    /// records and shard, the Xbigint advice and bridge), which must exist,
    /// so the kind registers once in [`FamilyClaims`](crate::stages::reduce::cycles::family::FamilyClaims).
    pub fn join(
        self,
        mut keccak: Option<RoutedClaims>,
        mut bigint: Option<Vec<TensorClaim>>,
    ) -> Result<(Option<RoutedClaims>, Option<Vec<TensorClaim>>), PortError> {
        let missing = || PortError::Geometry("port claims without their family's claims");
        if !self.keccak.is_empty() || !self.deferred_keccak.is_empty() {
            let routed = keccak.as_mut().ok_or_else(missing)?;
            routed.claims.extend(self.keccak);
            routed.deferred_ports.extend(self.deferred_keccak);
        }
        if !self.bigint.is_empty() {
            bigint.as_mut().ok_or_else(missing)?.extend(self.bigint);
        }
        Ok((keccak, bigint))
    }
}

impl From<PortError> for BinaryJoltVerifierError {
    fn from(error: PortError) -> Self {
        VerifierError::from(error).into()
    }
}

impl PortFamilies {
    pub(crate) fn terminal_counts(&self) -> Result<BTreeMap<u16, usize>, PortError> {
        let mut counts = BTreeMap::new();
        for (geometry, plan) in self.families().iter().zip(self.endpoint_plans()) {
            let kind = match geometry.kind() {
                Ok(MemoryFamily::Keccak) => FamilyKind::Keccak,
                Ok(MemoryFamily::Bigint) => FamilyKind::Bigint,
                Err(_) if geometry.is_straddle() => FamilyKind::StraddleLoad,
                Err(error) => return Err(error),
            };
            *counts.entry(kind.code()).or_default() += plan.len();
        }
        Ok(counts)
    }
}
