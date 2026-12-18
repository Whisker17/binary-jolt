use std::cmp::Reverse;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_tracer::transpile::TraceLogConfig;
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};

use super::Error;
use crate::bitz::compact::BigintPayloadLayout;

const CLASSES: usize = MOpcode::ALL.len();
const TILE: u64 = 256;

pub(super) struct MRecordCapacity {
    pub(super) classes: [u64; CLASSES],
    pub(super) total: u64,
}

impl MRecordCapacity {
    pub(super) fn reservation_bytes(
        &self,
        rows: u64,
        trace_rows: u64,
        extra_bytes: u64,
    ) -> Result<u64, Error> {
        if rows > trace_rows
            || !trace_rows.is_power_of_two()
            || trace_rows > 1 << TraceLogConfig::MAX_LOG_ROWS
        {
            return Err(Error::Geometry);
        }
        let records = self.total.min(rows);
        let mut capacities = MOpcode::ALL
            .into_iter()
            .zip(self.classes)
            .filter(|(_, capacity)| *capacity != 0)
            .map(|(opcode, capacity)| {
                let stride = opcode.class().logical_bits().div_ceil(8) + 4;
                (opcode, capacity.min(records), stride)
            })
            .collect::<Vec<_>>();
        capacities.sort_unstable_by_key(|&(_, _, stride)| Reverse(stride));
        let active_classes = u64::try_from(capacities.len())
            .map_err(|_| Error::Geometry)?
            .min(records);
        let mut remaining = records;
        let compact_bytes =
            capacities
                .into_iter()
                .try_fold(0_u64, |bytes, (_, capacity, stride)| {
                    let count = capacity.min(remaining);
                    remaining -= count;
                    let class_bytes = count.checked_mul(stride as u64).ok_or(Error::Geometry)?;
                    bytes.checked_add(class_bytes).ok_or(Error::Geometry)
                })?;
        let compact_bytes = compact_bytes
            .checked_add(active_classes.checked_mul(18).ok_or(Error::Geometry)?)
            .and_then(|bytes| bytes.checked_add(u64::from(records != 0) * 15))
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(Error::Geometry)?;
        let append = |start: usize, count: u64, stride: usize| {
            usize::try_from(count)
                .ok()
                .and_then(|count| count.checked_mul(stride))
                .and_then(|bytes| start.checked_add(bytes))
                .filter(|&end| end <= isize::MAX as usize)
                .ok_or(Error::Geometry)
        };
        let refs_end = append(compact_bytes, trace_rows, size_of::<u32>())?;
        let advice_start = refs_end.next_multiple_of(size_of::<u64>());
        let payload_capacity = append(advice_start, records, size_of::<u64>())?;
        let scratch_words = rows.div_ceil(TILE).max(1) * CLASSES as u64;
        (payload_capacity as u64)
            .checked_add(extra_bytes)
            .and_then(|v| v.checked_add(8 * (scratch_words + CLASSES as u64 + 1)))
            .ok_or(Error::Geometry)
    }
}

pub(super) fn wide_storage(counts: &BigintCounts, live: u64) -> Result<(u64, u64), Error> {
    // Three u32 base columns padded to two words, followed by four deltas.
    const PORT_BYTES: u64 = 6 * 8;
    const RECEIPT: u64 = 1 + BIGINT_CLASSES as u64;
    const CLASS_WORDS: u64 = 10;
    const EVENT_WORDS: u64 = 21;
    let wide = BigintPayloadLayout::new(counts).map_err(|_| Error::Geometry)?;
    let bytes = wide.bytes() as u64 + live * PORT_BYTES;
    let ingress = if live == 0 {
        0
    } else {
        let scratch = RECEIPT + live.div_ceil(TILE) * BIGINT_CLASSES as u64 / 2;
        (live * EVENT_WORDS + scratch + CLASS_WORDS * BIGINT_CLASSES as u64) * 8
    };
    Ok((bytes, ingress))
}

// keep: (b) padding between active classes must fit even when the total cap is shared.
#[test]
#[expect(clippy::unwrap_used, reason = "four records in a four-row fixture")]
fn reservation_covers_alignment_for_multiple_active_classes() {
    use crate::bitz::compact::payload_bytes;
    let limits = MRecordCapacity {
        classes: [4; CLASSES],
        total: 4,
    };
    let reserved = limits.reservation_bytes(4, 4, 0).unwrap();
    let payload = payload_bytes([(MOpcode::DIV, 1), (MOpcode::REM, 3)]).unwrap();
    let advice = (payload + 4 * size_of::<u32>()).next_multiple_of(size_of::<u64>());
    let scratch_words = 4_u64.div_ceil(TILE) * CLASSES as u64;
    let used = advice as u64 + 8 * (4 + scratch_words + CLASSES as u64 + 1);
    assert!(reserved >= used, "reserved {reserved}, used {used}");
}
