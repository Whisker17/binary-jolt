#![expect(clippy::unwrap_used, reason = "fixed valid port capacities")]
use super::*;

// keep: (a) invalid inputs fail before allocation and writers need more storage than readers.
#[test]
fn port_capacity_and_overflow() {
    let basic = |cycles, bits, initial| {
        RamAllocationPlan::with_ports(cycles, bits, initial, RamPortCounts::default())
    };
    for cycles in [0, 1, 3, usize::MAX] {
        assert!(basic(cycles, 20, 0).is_err());
    }
    assert!(matches!(
        basic(2, 32, 0),
        Err(CudaError::Ram(RamRequestError::AddressBits {
            bits: 32,
            supported: 31
        }))
    ));
    assert!(basic(2, 20, usize::MAX).is_err());
    assert!(matches!(
        basic(2, 1, 3),
        Err(CudaError::Ram(RamRequestError::InitialCount {
            count: 3,
            words: 2
        }))
    ));
    let read_only = RamPortCounts {
        occurrences: 1,
        cycles: 1,
        groups: 1,
        families: 1,
        ..RamPortCounts::default()
    };
    let writer = RamPortCounts {
        writers: 1,
        writer_groups: 1,
        writer_families: 1,
        protected: true,
        ..read_only
    };
    let read_only_bytes = RamAllocationPlan::with_ports(2, 1, 0, read_only)
        .and_then(|plan| plan.bytes())
        .unwrap();
    let writer_bytes = RamAllocationPlan::with_ports(2, 1, 0, writer)
        .and_then(|plan| plan.bytes())
        .unwrap();
    assert!(writer_bytes > read_only_bytes);
    assert!(matches!(
        RamAllocationPlan::with_ports(
            2,
            1,
            0,
            RamPortCounts {
                protected: true,
                ..read_only
            }
        ),
        Err(CudaError::Ram(RamRequestError::PortShape))
    ));
    for (cycles, occurrences) in [(2, (1 << 31) + 1), (1 << 31, 1 << 31)] {
        let counts = RamPortCounts {
            occurrences,
            ..read_only
        };
        assert!(matches!(
            RamAllocationPlan::with_ports(cycles, 1, 0, counts),
            Err(CudaError::Ram(RamRequestError::PortEncoding))
        ));
    }
}

// keep: (c) radix pass widths cover every address phase and fit the priced checkpoint allocation
#[test]
fn radix_widths_cover_each_phase_and_fit_the_priced_arena() {
    for bits in 1..=ADDRESS_BITS {
        for log_cycles in [1, 12, 13, 26, 31] {
            let plan =
                RamAllocationPlan::with_ports(1 << log_cycles, bits, 0, RamPortCounts::default())
                    .unwrap();
            assert_eq!(plan.checkpoint_entries(), plan.blocks() * PHASE_CELLS);
            assert!(plan.checkpoint_entries() > plan.groups());
            for phase in (0..bits).step_by(PHASE_BITS) {
                let end = (phase + PHASE_BITS).min(bits);
                let sort = RadixSort::new(bits as u32, end as u32);
                let mut next = end as u32;
                for pass in 0..sort.passes() {
                    let width = sort.width(pass);
                    assert!(width <= 10);
                    assert_eq!(sort.shift(pass), next);
                    assert!(
                        (1 << width) * (plan.cycles().div_ceil(4096) + 1)
                            <= 4 * plan.checkpoint_entries()
                    );
                    next += width;
                }
                assert_eq!(next, bits as u32);
                assert_eq!(sort.passes() as usize, (bits - end).div_ceil(10));
            }
        }
    }
}
