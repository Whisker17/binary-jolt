use crate::bitz::piop::RecordCounts;
use binary_jolt_arith::integer::placement::{PlacementError, PrefixEntry, RecordPlacement};
use binary_jolt_arith::Layout;
use std::sync::Mutex;

struct Entry {
    base: Layout,
    log_t: u32,
    counts: RecordCounts,
    prefix: Vec<PrefixEntry>,
    output: (Layout, RecordPlacement),
}

/// Reuses the canonical chunk search between decoding and typed verification.
/// Keep one geometry per preprocessing object so proof headers cannot grow the cache.
#[derive(Default)]
pub(crate) struct BigintNativePlacement(Mutex<Option<Entry>>);

impl BigintNativePlacement {
    pub(super) fn place(
        &self,
        base: &Layout,
        log_t: u32,
        counts: &RecordCounts,
        prefix: &[PrefixEntry],
    ) -> Result<(Layout, RecordPlacement), PlacementError> {
        if let Ok(guard) = self.0.lock() {
            if let Some(entry) = guard.as_ref() {
                if &entry.base == base
                    && entry.log_t == log_t
                    && &entry.counts == counts
                    && entry.prefix == prefix
                {
                    return Ok(entry.output.clone());
                }
            }
        }
        let output = RecordPlacement::with_native_entries(base, log_t, counts, prefix)?;
        if let Ok(mut guard) = self.0.lock() {
            *guard = Some(Entry {
                base: base.clone(),
                log_t,
                counts: *counts,
                prefix: prefix.to_vec(),
                output: output.clone(),
            });
        }
        Ok(output)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the fixture uses admitted placement inputs"
)]
mod tests {
    use super::BigintNativePlacement;
    use binary_jolt_arith::integer::placement::{PrefixEntry, PrefixSegment};
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::Layout;

    fn packed(exponent: u32) -> [PrefixEntry; 1] {
        [PrefixEntry::Segment(PrefixSegment {
            exponent,
            packed_read: true,
        })]
    }

    // keep: (c) cached bigint placement depends on every geometry input
    #[test]
    fn bigint_placement_reuses_only_the_exact_geometry() {
        let cache = BigintNativePlacement::default();
        let base = Layout::new(10, 12, 0).unwrap();
        let mut counts = [0; 13];
        *counts.first_mut().unwrap() = 3;
        let first = cache.place(&base, 10, &counts, &packed(8)).unwrap();
        assert_eq!(cache.place(&base, 10, &counts, &packed(8)).unwrap(), first);

        let resized = Layout::new(10, 13, 0).unwrap();
        for (layout, log_t) in [(&base, 11), (&resized, 10)] {
            let (selected, placement) = cache.place(layout, log_t, &counts, &packed(8)).unwrap();
            assert_eq!(selected.log_K_ram(), layout.log_K_ram());
            assert_eq!(placement.log_t(), log_t);
        }

        *counts.first_mut().unwrap() = 4;
        let (_, placement) = cache.place(&base, 10, &counts, &packed(8)).unwrap();
        assert_eq!(placement.counts(), &counts);
        *counts.first_mut().unwrap() = 3;
        let (_, placement) = cache.place(&base, 10, &counts, &packed(9)).unwrap();
        let rect = placement.geometry().rects().first().unwrap();
        assert_eq!(rect.log_columns + rect.log_rows, 9);
        assert_eq!(cache.place(&base, 10, &counts, &packed(8)).unwrap(), first);

        let cache = BigintNativePlacement::default();
        let base = Layout::new(5, 15, 0).unwrap();
        let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { 64 } else { 0 });
        let chunks = |packed_read| {
            let aux = PrefixEntry::Segment(PrefixSegment {
                exponent: 5,
                packed_read,
            });
            let prefix = [packed(13)[0], aux, aux, aux];
            let (layout, _) = cache.place(&base, 6, &counts, &prefix).unwrap();
            (layout.bytecode_ra().len(), layout.ram_ra().len())
        };
        assert_eq!(chunks(true), (2, 3));
        assert_eq!(chunks(false), (1, 3));
    }
}
