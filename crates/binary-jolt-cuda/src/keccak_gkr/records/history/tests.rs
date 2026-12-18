use super::{History, Identity, Source};

impl History {
    pub(in crate::keccak_gkr::records) fn fixture(
        identity: Identity,
        source: [Source; 2],
        counts: [u32; 2],
        lowest: u64,
        trace_bits: u32,
        ram_bits: u32,
        (fault, invocation, completion): (u64, u64, u64),
    ) -> Self {
        Self {
            identity,
            source,
            counts,
            counters: [[1, 0], [2, 0]],
            capacity: counts,
            lowest,
            trace_bits,
            ram_bits,
            fault,
            completion,
            invocation,
            leases: None,
        }
    }
}
