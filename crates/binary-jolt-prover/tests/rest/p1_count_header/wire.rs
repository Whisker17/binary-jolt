use binary_jolt_verifier::format::{ProofKind, PREFIX_BYTES};

pub(crate) fn advised_native_start(wire: &[u8], samples: usize) -> usize {
    let _ = ProofKind::Advised.read(wire).unwrap();
    let end = PREFIX_BYTES + 4 + 32 + 8 + 34 + 16 * samples;
    let start = end.next_multiple_of(8);
    assert!(wire[end..start].iter().all(|&byte| byte == 0));
    start
}

pub(crate) fn class_count_start(log_t: usize, family_count: usize) -> usize {
    log_t + 2 + family_count
}
