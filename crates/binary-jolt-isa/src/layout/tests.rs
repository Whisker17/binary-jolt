use super::{
    DeviceWithLayout, LayoutReserveError, LayoutWithReserve, IO_GAP_RESERVE_BYTES,
    SYSTEM_PAGE_BYTES,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout, MemoryLayoutError},
};

/// Advice, input and output capacities, then stack, heap and program sizes (0: none).
fn config([t, u, i, o, stack, heap, program]: [u64; 7]) -> MemoryConfig {
    MemoryConfig {
        max_input_size: i,
        max_trusted_advice_size: t,
        max_untrusted_advice_size: u,
        max_output_size: o,
        stack_size: stack,
        heap_size: heap,
        program_size: (program != 0).then_some(program),
    }
}

// keep: (a) try_new and try_with_io are the reserve-8 cases of the new constructors, and a
// larger reserve only lowers the I/O segments, all by one shift, keeping the reserve free.
#[test]
fn reserves_reproduce_try_new_and_shift_only_the_io_segments() {
    let max = u64::MAX;
    // The edges `try_new` checks: unaligned capacities, either advice first, the padded
    // region at a power of two with 8 or 64 reserved bytes, the 2^30-byte region limit,
    // an unaligned heap end, then rejected configurations.
    let configs = [
        [0, 0, 0, 0, 4096, 1 << 20, 4096],
        [0, 0, 7, 9, 4096, 1 << 20, 4096],
        [8, 0, 13, 4095, 4096, 1 << 20, 4096],
        [8, 16, 24, 32, 4096, 1 << 20, 4096],
        [1 << 20, 1 << 10, 0, 8, 4096, 1 << 20, 4096],
        [4096, 4096, 4096, 4096, 4096, 32 << 20, 4096],
        [0, 0, 4096, 4096 - 8, 4096, 1 << 20, 4096],
        [0, 0, 4096, 4096 - 64, 4096, 1 << 20, 4096],
        [0, 0, (1 << 30) - 56, 0, 4096, 1 << 20, 4096],
        [0, 0, 8, 8, 4096, 13, 4096],
        [0, 0, 1 << 30, 0, 4096, 1 << 20, 4096],
        [24, 0, 0, 0, 4096, 1 << 20, 4096],
        [0, 0, 8, 8, 4096, 1 << 20, 0],
        [0, 0, max, 0, 4096, 1 << 20, 4096],
        [0, 0, 0, max - 8, 4096, 1 << 20, 4096],
        [1 << 63, 1 << 63, 0, 0, 4096, 1 << 20, 4096],
        [0, 0, 8, 8, max, 1 << 20, 4096],
        [0, 0, 8, 8, 4096, 1 << 20, max],
    ];
    let ten: Vec<u8> = (1..=10).collect();
    let (i, t, u) = (&ten[..], &ten[..8], &ten[..]);
    let mut accepted = 0;
    for config in configs.map(config) {
        let upstream = MemoryLayout::try_new(&config);
        let reserved = MemoryLayout::try_new_with_reserve(&config, IO_GAP_RESERVE_BYTES);
        let expected = upstream.clone().map_err(LayoutReserveError::Layout);
        assert_eq!(reserved, expected);
        let device = |l| JoltDevice::try_with_layout(l, i, t, u);
        let via_io = JoltDevice::try_with_io(&config, i, t, u);
        assert_eq!(upstream.clone().and_then(device), via_io, "{config:?}");
        let Ok(baseline) = upstream else { continue };
        accepted += 1;
        for reserve in [16, SYSTEM_PAGE_BYTES, 72, 1 << 20] {
            // Only the near-2^30 region may refuse: any reserve past 56 bytes doubles it.
            let fits = config.max_input_size != (1 << 30) - 56 || reserve <= 56;
            let result = MemoryLayout::try_new_with_reserve(&config, reserve);
            assert_eq!(result.is_ok(), fits, "{config:?} {reserve}");
            let Ok(layout) = result else { continue };
            let lowest = layout.get_lowest_address();
            let region = (layout.io_end - lowest + reserve).next_power_of_two();
            assert_eq!(lowest, RAM_START_ADDRESS - region, "{config:?} {reserve}");
            let s = baseline.get_lowest_address() - lowest;
            let shifted = MemoryLayout {
                trusted_advice_start: layout.trusted_advice_start + s,
                trusted_advice_end: layout.trusted_advice_end + s,
                untrusted_advice_start: layout.untrusted_advice_start + s,
                untrusted_advice_end: layout.untrusted_advice_end + s,
                input_start: layout.input_start + s,
                input_end: layout.input_end + s,
                output_start: layout.output_start + s,
                output_end: layout.output_end + s,
                io_end: layout.io_end + s,
                ..layout.clone()
            };
            assert_eq!(shifted, baseline, "{config:?} {reserve}");
        }
    }
    assert_eq!(accepted, 10);
}

// keep: (e) bad reserves, and regions a reserve pushes past their limits, return errors.
#[test]
fn rejects_invalid_reserves_and_regions_that_no_longer_fit() {
    let small = config([0, 0, 8, 8, 4096, 1 << 20, 4096]);
    for bytes in [0, 1, 7, 12, 63, 65, u64::MAX] {
        let rejected = Err(LayoutReserveError::InvalidReserve { bytes });
        assert_eq!(MemoryLayout::try_new_with_reserve(&small, bytes), rejected);
    }
    let rejects = |config: MemoryConfig, reserve, error| {
        let result = MemoryLayout::try_new_with_reserve(&config, reserve);
        assert_eq!(result, Err(LayoutReserveError::Layout(error)));
    };
    let overflow = MemoryLayoutError::SizeOverflow { region: "I/O" };
    rejects(small, u64::MAX - 7, overflow);
    let near_max = config([0, 0, 0, u64::MAX - 8, 4096, 1 << 20, 4096]);
    rejects(near_max, SYSTEM_PAGE_BYTES, overflow);
    let too_large = |padded_bytes| MemoryLayoutError::IoRegionTooLarge { padded_bytes };
    rejects(small, RAM_START_ADDRESS, too_large(1 << 32));
    // `try_new` admits this 2^30-byte region; 56 more bytes double it to 2^31.
    let large = config([0, 0, (1 << 30) - 56, 0, 4096, 1 << 20, 4096]);
    assert!(MemoryLayout::try_new(&large).is_ok());
    rejects(large, SYSTEM_PAGE_BYTES, too_large(1 << 31));
}

// keep: (a) the system page doubles the I/O region exactly when it crosses a power of two,
// and a device on the paged layout serves its segments and checks I/O against it.
#[test]
fn device_on_a_paged_layout_serves_segments_and_rejects_bad_io() {
    // Aligned capacities 16 + 8 + 16 + 80 = 120: plus 8 they fill 128, plus 64 they need 256.
    let sizes = config([16, 8, 13, 80, 4096, 1 << 20, 4096]);
    let baseline = MemoryLayout::try_new(&sizes).unwrap();
    assert_eq!(baseline.io_end, RAM_START_ADDRESS - 8);
    let paged = MemoryLayout::try_new_with_reserve(&sizes, SYSTEM_PAGE_BYTES).unwrap();
    let lowest = RAM_START_ADDRESS - 256;
    assert_eq!(paged.get_lowest_address(), lowest);
    let ends = (paged.output_start, paged.io_end);
    assert_eq!(ends, (lowest + 40, lowest + 120));
    let b: Vec<u8> = (1..=17).collect();
    let device = JoltDevice::try_with_layout(paged.clone(), &b[..16], &b[..16], &b[..3]).unwrap();
    assert_eq!((&device.memory_layout, device.panic), (&paged, false));
    assert_eq!(device.outputs, Vec::<u8>::new());
    let expected = [&b[..16], &[1, 2, 3, 0, 0, 0, 0, 0], &b[..16]].concat();
    for (address, &byte) in (lowest..).zip(&expected) {
        assert_eq!(device.load(address), byte, "{address:#x}");
    }
    assert!((paged.output_start..paged.output_end).all(|a| device.is_output(a)));
    assert!((paged.io_end..RAM_START_ADDRESS).all(|a| device.is_io_gap(a)));
    for (i, t, u, region, len, max) in [
        (17, 16, 8, "Input", 17, 16),
        (16, 17, 8, "Trusted advice", 17, 16),
        (16, 16, 9, "Untrusted advice", 9, 8),
    ] {
        let device = JoltDevice::try_with_layout(paged.clone(), &b[..i], &b[..t], &b[..u]);
        let error = MemoryLayoutError::IoTooLong { region, len, max };
        assert_eq!(device, Err(error));
    }
    let refusal = |layout| JoltDevice::try_with_layout(layout, &[1], &[], &[]).unwrap_err();
    let mut misplaced = paged.clone();
    misplaced.io_end += 8;
    let error = refusal(misplaced);
    assert!(matches!(
        error,
        MemoryLayoutError::IoSegmentMisplaced { .. }
    ));
    let mut unaligned = paged;
    unaligned.heap_end += 1;
    let error = refusal(unaligned);
    assert!(matches!(error, MemoryLayoutError::HeapEndUnaligned { .. }));
    // Well-formed segments from address zero, the no-access sentinel, pass `max_ram_k`.
    let mut zero = MemoryLayout::try_new(&config([0, 0, 8, 0, 4096, 1 << 20, 4096])).unwrap();
    (zero.trusted_advice_start, zero.trusted_advice_end) = (0, 0);
    (zero.untrusted_advice_start, zero.untrusted_advice_end) = (0, 0);
    (zero.input_start, zero.input_end) = (0, 8);
    (zero.output_start, zero.output_end, zero.io_end) = (8, 8, 8);
    assert_eq!(zero.max_ram_k(), Ok(1 << 29));
    let padded_bytes = RAM_START_ADDRESS;
    let expected = MemoryLayoutError::IoRegionTooLarge { padded_bytes };
    assert_eq!(refusal(zero), expected);
}
