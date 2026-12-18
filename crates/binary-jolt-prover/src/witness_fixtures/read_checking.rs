//! Batch-local contracts for read checking and the final public RAM interval.
#![expect(clippy::unwrap_used, reason = "invalid test fixtures fail immediately")]

use super::support;
use binary_jolt_kernels::source::layout::TraceLayout;
#[expect(dead_code, reason = "the remaining tests read the whole fixture")]
#[path = "../../tests/support/read_checking.rs"]
mod read_checking_support;
use read_checking_support::Fixture;

#[test]
fn memory_read_rejects_zero_ram_reads_on_cycles_without_access() {
    let fixture = Fixture::new(4);
    assert_ne!(fixture.witness.initial_ram[0].1, 0);
    let mut witness = fixture.witness.clone();
    let mut changed = 0;
    witness
        .trace
        .edit_words(|words| {
            let reads = &mut words[TraceLayout::ram_read_value()];
            for (bits, read) in witness.bits.iter().zip(reads) {
                let row = &witness.bytecode.bytecode().rows()
                    [witness.layout.bytecode_index(bits) as usize];
                if row.variant.unwrap().access().is_none() {
                    assert_ne!(*read, 0);
                    *read = 0;
                    changed += 1;
                }
            }
        })
        .unwrap();
    assert!(changed > 0);
    assert!(fixture.prove(&witness).is_err());
}
