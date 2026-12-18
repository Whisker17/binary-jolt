use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::straddle::WORDS;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::ports::{PortPrefix, PortView, PortWeights};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, WORD_BITS};
use binary_jolt_verifier::stages::memory::read::ports::RamPortFamily;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::{Zero, F128};

use crate::device::schedule::ScheduleError;

/// Compact router weights before the memory fold. A RamPost term contributes
/// to both the old word and the increment, so the packet stores it once.
#[derive(Clone, Debug, Default)]
pub struct Prefix {
    families: Vec<RamPortFamily>,
    bit: Vec<F128>,
    fields: Vec<F128>,
}

fn invalid() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

fn pair(lo: usize, hi: usize) -> F128 {
    F128::from_raw(lo as u128 | (hi as u128) << 64)
}

fn directory(family: &RamPortFamily) -> Result<(usize, usize), ScheduleError> {
    let ports = family.lowering.ports();
    let bits = family.lowering.lane_bits();
    let lanes = 1usize.checked_shl(bits as u32).ok_or_else(invalid)?;
    if lanes > u16::MAX as usize || ports > u16::MAX as usize {
        return Err(invalid());
    }
    Ok((lanes, ports * lanes))
}

// Maximum over 0 <= count <= capacity of sum_{bit k set in count} (2 + k):
// each straddle tile emits one header, one folded row (low_log = 0) and k high points per lane.
fn max_class_weight_fields(mut capacity: u32) -> usize {
    let mut best = 0usize;
    let mut fixed = 0usize;
    while capacity != 0 {
        let msb = capacity.ilog2() as usize;
        best = best.max(fixed + msb * (msb + 3) / 2);
        fixed += 2 + msb;
        capacity ^= 1u32 << msb;
    }
    best.max(fixed)
}

impl Prefix {
    /// One header, a folded coefficient per low record and the high point per tensor.
    pub fn weight_fields(omega: &Omega) -> usize {
        omega
            .table_tensors()
            .iter()
            .map(|tensor| 1 + tensor.low_records() + tensor.point().len())
            .sum()
    }

    /// Worst-case straddle weight fields across every valid live rebind of `families`.
    pub(crate) fn straddle_weight_fields(
        families: &FamilyDescriptor,
    ) -> Result<usize, ScheduleError> {
        let entries = families.records().map_err(|_| invalid())?;
        let mut total = 0usize;
        for entry in entries.iter() {
            if matches!(
                entry.ty(),
                RecordType::StraddleLoad(_) | RecordType::StraddleStore(_)
            ) {
                let lanes = WORDS
                    .checked_mul(max_class_weight_fields(entry.capacity()))
                    .ok_or_else(invalid)?;
                total = total.checked_add(lanes).ok_or_else(invalid)?;
            }
        }
        Ok(total)
    }

    /// Combined prefix budget for all virtually reading families in `plan`, adding
    /// straddle tile headers, folded rows, and high points to `weight_fields`.
    pub(crate) fn capacity_for_families(
        families: &FamilyDescriptor,
        plan: &[RamPortFamily],
        weight_fields: usize,
    ) -> Result<usize, ScheduleError> {
        let weights = weight_fields
            .checked_add(Self::straddle_weight_fields(families)?)
            .ok_or_else(invalid)?;
        Self::capacity(plan, weights)
    }

    pub(crate) fn capacity(
        families: &[RamPortFamily],
        weight_fields: usize,
    ) -> Result<usize, ScheduleError> {
        if !families.iter().any(RamPortFamily::reads_virtually) {
            return Ok(0);
        }
        let mut fields = families
            .len()
            .checked_add(weight_fields)
            .ok_or_else(invalid)?;
        for family in families.iter().filter(|family| family.reads_virtually()) {
            fields = fields
                .checked_add(directory(family)?.1)
                .ok_or_else(invalid)?;
        }
        Ok(fields)
    }

    pub fn new(plan: &RamPortPlan, prefix: &PortPrefix<'_>) -> Result<Self, ScheduleError> {
        let families = plan.families();
        if !families.iter().any(RamPortFamily::reads_virtually) {
            return Ok(Self::default());
        }
        let mut packet = Self {
            families: families.to_vec(),
            bit: Vec::new(),
            fields: vec![F128::zero(); families.len()],
        };
        for (slot, family) in families.iter().enumerate() {
            if !family.reads_virtually() {
                continue;
            }
            let weights = prefix.weights(family.id).ok_or_else(invalid)?;
            if packet.bit.is_empty() {
                packet.bit.extend_from_slice(weights.r_bit);
            }
            if packet.bit != weights.r_bit {
                return Err(invalid());
            }
            emit(&mut packet.fields, slot, family, weights)?;
        }
        Ok(packet)
    }

    /// Number of F128 cells to reserve when declaring the Read layout.
    pub fn field_count(&self) -> usize {
        self.fields.len()
    }

    pub(crate) fn fields(&self) -> &[F128] {
        &self.fields
    }

    #[cfg(test)]
    pub(crate) fn for_single_family(
        family: &RamPortFamily,
        weights: &PortWeights<'_>,
    ) -> Result<Vec<F128>, ScheduleError> {
        let mut fields = vec![F128::zero(); 1];
        emit(&mut fields, 0, family, weights)?;
        Ok(fields)
    }

    pub(super) fn record_bits(&self, slot: usize) -> Option<usize> {
        let family = self.families.get(slot)?;
        family
            .reads_virtually()
            .then(|| (self.fields[slot].to_raw() >> 96) as usize)
    }

    pub(super) fn matches(&self, plan: &RamPortPlan, bit: &[F128]) -> bool {
        if self.fields.is_empty() {
            !plan.families().iter().any(RamPortFamily::reads_virtually)
        } else {
            self.families == plan.families() && self.bit == bit
        }
    }
}

// ram/prefix.cuh indexes the family directory in verifier order, followed by
// one half-open range per (port, lane). Only the low record bits use a table.
fn emit(
    fields: &mut Vec<F128>,
    slot: usize,
    family: &RamPortFamily,
    weights: &PortWeights<'_>,
) -> Result<(), ScheduleError> {
    let (ports, bits, records) = weights.geometry();
    if ports != family.lowering.ports()
        || bits != family.lowering.lane_bits()
        || records > u32::BITS as usize
        || weights.r_bit.len() != WORD_BITS
    {
        return Err(invalid());
    }
    let (lanes, size) = directory(family)?;
    let base = fields.len();
    let mut buckets = vec![Vec::new(); size];
    for term in &weights.lanes {
        if !PortView::In.includes(term.source)
            || term.port >= ports
            || !family
                .lowering
                .active()
                .any(|(_, port, abi)| port == term.port && term.lane < abi.words)
            || !term.omega.fits(records)
        {
            return Err(invalid());
        }
        buckets[term.port * lanes + term.lane].push(term);
    }
    fields[slot] = pair(base, lanes | (ports << 16) | (records << 32));
    fields.resize(base.checked_add(size).ok_or_else(invalid)?, F128::zero());
    for (index, terms) in buckets.into_iter().enumerate() {
        let first = fields.len();
        for term in terms {
            let post = usize::from(PortView::Out.includes(term.source));
            for tensor in term.omega.table_tensors() {
                let rows = tensor.fold_bits(weights.r_bit).map_err(|_| invalid())?;
                let tag = tensor.low_log() | (tensor.point().len() << 8) | (post << 16);
                fields.push(pair(tensor.start(), tag));
                fields.extend(rows.into_iter().map(|value| term.coefficient * value));
                fields.extend_from_slice(tensor.point());
            }
        }
        fields[base + index] = pair(first, fields.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_isa::{KeccakCall, PortCall};
    use binary_jolt_verifier::bitz::bridge::claims::SourceId;
    use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortGeometry, PortProvider};
    use binary_jolt_verifier::bitz::bridge::weights::{OmegaTensor, TableBits};
    use binary_jolt_verifier::points::eq_index;
    use binary_jolt_verifier::stages::reduce::ports::{FamilyLowering, PushedWeight};

    // keep: (c) Both sponge views fit the planned packet and agree with the verifier.
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "fixed family, windows and Boolean points"
    )]
    fn sponge_weights_match_pushed_views() {
        let f = F128::from_raw;
        let bit = [f(9); WORD_BITS];
        let provider = PortProvider::Keccak(KeccakPartition::Sponge);
        let geometry = PortGeometry {
            provider,
            ports: 2,
            words: 25,
            lane_bits: 5,
            records: 3,
        };
        let family = RamPortFamily {
            id: provider.family(),
            writes: true,
            lowering: FamilyLowering::new(&[PortCall::Keccak(KeccakCall::KeccakFXor)]).unwrap(),
        };
        let mut pre = OffsetGather::new(SourceId::RamPre);
        let mut post = OffsetGather::new(SourceId::RamPost);
        let window = OmegaTensor::new(4, vec![f(7)], TableBits::Scalar, vec![f(3), f(5)]).unwrap();
        let full = OmegaTensor::word_window(0, vec![f(13); 3], &[f(2); 6]).unwrap();
        pre.add_port_weight(provider, 7, f(11), &Omega::tensors(vec![window]).unwrap())
            .unwrap();
        post.add_port_weight(provider, 7, f(17), &Omega::tensors(vec![full]).unwrap())
            .unwrap();
        let prefix = PortPrefix::new(
            [geometry].into_iter(),
            [(&pre, f(19)), (&post, f(23))],
            &bit,
            &[f(0)],
        )
        .unwrap()
        .unwrap();
        let weights = prefix.weights(family.id).unwrap();
        let mut fields = vec![f(0); 2];
        emit(&mut fields, 1, &family, weights).unwrap();
        let tensors = [&pre, &post]
            .into_iter()
            .flat_map(OffsetGather::port_weights)
            .map(|(_, _, omega)| Prefix::weight_fields(omega))
            .sum();
        assert_eq!(
            fields.len(),
            1 + Prefix::capacity(&[family], tensors).unwrap()
        );
        let range = fields[fields[1].to_raw() as usize + 7].to_raw();
        for record in 0..8usize {
            let point: Vec<_> = (0..8)
                .map(|i| f(((7 | (record << 5)) >> i & 1) as u128))
                .collect();
            for view in PortView::ALL {
                let mut sum = f(0);
                let mut at = range as usize;
                while at < (range >> 64) as usize {
                    let header = fields[at].to_raw();
                    let low = (header >> 64) as usize & 255;
                    let high = (header >> 72) as usize & 255;
                    let index = record.wrapping_sub(header as usize);
                    let point_at = at + 1 + (1 << low);
                    if index >> (low + high) == 0 && (view == PortView::In || header >> 80 != 0) {
                        sum += fields[at + 1 + (index & ((1 << low) - 1))]
                            * eq_index(&fields[point_at..point_at + high], index >> low).unwrap();
                    }
                    at = point_at + high;
                }
                assert_eq!(sum, weights.evaluate(0, view, &point).unwrap());
            }
        }
    }

    // keep: (c) straddle prefix capacity covers mixed-offset tiles, non-power-of-two tails and reserved classes across rebinds
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed valid capacities and tile tables")]
    fn straddle_prefix_capacity_bounds_all_live_rebinds() {
        use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry};
        use binary_jolt_arith::straddle::Family;
        use binary_jolt_arith::FamilyKind;
        for cap in 0u32..=64 {
            let exact = (0..=cap)
                .map(|c| {
                    (0..u32::BITS)
                        .filter(|&k| (c >> k) & 1 != 0)
                        .map(|k| 2 + k as usize)
                        .sum::<usize>()
                })
                .max()
                .unwrap_or(0);
            assert_eq!(max_class_weight_fields(cap), exact, "cap={cap}");
        }
        let entries = RecordEntries::new([
            RecordEntry::new(RecordType::StraddleLoad(0), 4, Some(0)).unwrap(),
            RecordEntry::new(RecordType::StraddleStore(0), 2, Some(0)).unwrap(),
            RecordEntry::new(RecordType::StraddleLoad(10), 6, Some(5)).unwrap(),
            RecordEntry::new(RecordType::StraddleLoad(22), 8, Some(7)).unwrap(),
            RecordEntry::new(RecordType::StraddleStore(9), 12, Some(11)).unwrap(),
        ])
        .unwrap();
        let bound: usize = entries
            .iter()
            .map(|e| WORDS * max_class_weight_fields(e.capacity()))
            .sum();
        let actual: usize = [FamilyKind::StraddleLoad, FamilyKind::StraddleStore]
            .into_iter()
            .map(|kind| {
                entries
                    .class_tiles(kind)
                    .unwrap()
                    .tiles()
                    .iter()
                    .map(|tile| WORDS * (2 + tile.log_size as usize))
                    .sum::<usize>()
            })
            .sum();
        assert!(bound >= actual);
        let load = RamPortFamily {
            id: PortProvider::StraddleLoad.family(),
            writes: false,
            lowering: FamilyLowering::straddle(Family::StraddleLoad),
        };
        let store = RamPortFamily {
            id: PortProvider::StraddleStore.family(),
            writes: true,
            lowering: FamilyLowering::straddle(Family::StraddleStore),
        };
        assert_eq!(
            Prefix::capacity(&[load, store], bound).unwrap(),
            2 + 2 + 2 + bound
        );
    }
}
