use super::ports::CyclePorts;
use super::ZERO;
use crate::memory::cycles::CycleSlot;
use crate::memory::{AddressWeights, MemoryTrace};
use jolt_field::F128;

/// The RAM cycle columns `ra(j) = eq(r_address, address_j)` and `Val(r_address, j)`.
/// A chunk's fill writes `Val` from zero and returns its change; the shared
/// cycle columns add each chunk's start (`Columns::accumulating`).
pub(super) struct CycleTables<'a> {
    pub(super) memory: &'a MemoryTrace,
    pub(super) inc: &'a [F128],
    pub(super) weights: AddressWeights<'a>,
    pub(super) zero_weight: F128,
    pub(super) protection: Option<F128>,
    /// Port write deltas by cycle, in cycle order.
    pub(super) writes: &'a [(usize, F128)],
}

impl CycleTables<'_> {
    /// Writes chunk `chunk`'s `ra` and `Val`, the latter plus the protection
    /// term at stores when protection is on, and returns the change of `Val`.
    pub(super) fn fill(&self, chunk: usize, ra: &mut [F128], values: &mut [F128]) -> F128 {
        let start = chunk * ra.len();
        let first = self.writes.partition_point(|&(cycle, _)| cycle < start);
        let end =
            first + self.writes[first..].partition_point(|&(cycle, _)| cycle < start + ra.len());
        let writes = &self.writes[first..end];
        if writes.is_empty() {
            self.fill_loop::<false>(start, writes, ra, values)
        } else {
            self.fill_loop::<true>(start, writes, ra, values)
        }
    }

    #[inline(always)]
    fn fill_loop<const PORTS: bool>(
        &self,
        start: usize,
        writes: &[(usize, F128)],
        ra: &mut [F128],
        values: &mut [F128],
    ) -> F128 {
        let mut write_index = 0_usize;
        let mut next_write = if PORTS {
            writes.first().map_or(usize::MAX, |&(cycle, _)| cycle)
        } else {
            usize::MAX
        };
        let mut value = ZERO;
        let protection = self.protection;
        for (offset, (ra, entry)) in ra.iter_mut().zip(values).enumerate() {
            let cycle = start + offset;
            let address = self.memory.index(cycle);
            let w = if address == 0 {
                self.zero_weight
            } else {
                self.weights.at(address)
            };
            *ra = w;
            *entry = value;
            if self.memory.register_store.store(cycle) {
                let inc = self.inc[cycle];
                if inc != ZERO {
                    if let Some(weight) = protection {
                        *entry += weight * inc;
                    }
                    value += w * inc;
                }
            }
            if PORTS && cycle == next_write {
                value += writes[write_index].1;
                write_index += 1;
                next_write = writes
                    .get(write_index)
                    .map_or(usize::MAX, |&(next, _)| next);
            }
        }
        value
    }
}

pub(super) struct CycleState {
    pub(super) slot: CycleSlot,
    pub(super) ports: Option<CyclePorts>,
}
