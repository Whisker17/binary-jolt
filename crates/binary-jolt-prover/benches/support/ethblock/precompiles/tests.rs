#[test]
fn allocator_profile_requires_matching_output_and_valid_success_telemetry() {
    use super::AllocatorTelemetry;
    use common::jolt_device::MemoryConfig;

    let expected = [3_u8; 72];
    let peak_bytes = 1076 << 20;
    let capacity_bytes = 2 * peak_bytes;
    let marker = 1_u64 << 63;
    let out_of_memory = 1_u64 << 62;
    let validate = |phase: u64, expected: &[u8], panic, terminal| {
        let mut outputs = vec![3_u8; 72];
        outputs.extend_from_slice(&phase.to_le_bytes());
        let memory = MemoryConfig {
            max_output_size: outputs.len() as u64,
            heap_size: capacity_bytes,
            ..MemoryConfig::default()
        };
        AllocatorTelemetry::validate(&outputs, expected, memory, panic, terminal)
    };
    assert_eq!(
        validate(marker | peak_bytes, &expected, false, true).ok(),
        Some(AllocatorTelemetry {
            peak_bytes,
            capacity_bytes,
            out_of_memory: false
        })
    );
    assert!(validate(marker | peak_bytes, &[4_u8; 72], false, true).is_err());
    assert!(validate(marker | peak_bytes, &expected, false, false).is_err());
    assert!(validate(peak_bytes, &expected, false, true).is_err());
    assert!(validate(marker | (1 << 32) | peak_bytes, &expected, false, true).is_err());
    assert!(validate(marker | out_of_memory | peak_bytes, &expected, false, true).is_err());
    let stopped = validate(marker | out_of_memory | peak_bytes, &[4_u8; 72], true, true);
    assert!(stopped.err().is_some_and(|error| {
        let error = error.to_string();
        error.contains("output_checked=false")
            && error.contains("\"out_of_memory\":true")
            && error.contains(&format!("\"peak_bytes\":{peak_bytes}"))
    }));
}

#[test]
fn shadow_stack_attributes_calls_through_a_tail_and_nested_return() {
    use super::{RowInfo, Scope, ShadowStack, Transfer, RA, T0};

    let mut stack = ShadowStack::default();
    let mut row = |pc, next, transfer, entry| {
        stack.observe(
            pc,
            next,
            &RowInfo {
                transfer,
                entry,
                ..RowInfo::default()
            },
            false,
        );
    };
    row(0x100, 0x200, Transfer::Link(RA), None);
    row(0x200, 0x300, Transfer::Jump, Some(Scope::Target(0)));
    row(
        0x300,
        0x400,
        Transfer::Link(T0),
        Some(Scope::Field("base.mul")),
    );
    row(
        0x400,
        0x304,
        Transfer::Return(T0),
        Some(Scope::Field("base.square")),
    );
    row(0x304, 0x104, Transfer::Return(RA), None);
    row(0x104, 0x104, Transfer::Other, None);
    assert_eq!(stack.mismatches, 0);
    assert!(stack.frames.is_empty());
    assert!(stack.spans.is_empty());
    assert_eq!(stack.inside.cycles, 4);
    let calls = &stack.completed[0];
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].work.cycles, 4);
    let mul = &calls[0].details["base.mul"];
    assert_eq!(
        (mul.entries, mul.outer_entries, mul.outer.cycles),
        (1, 1, 3)
    );
    let square = &calls[0].details["base.square"];
    assert_eq!(
        (square.entries, square.outer_entries, square.outer.cycles),
        (1, 0, 0)
    );
}
