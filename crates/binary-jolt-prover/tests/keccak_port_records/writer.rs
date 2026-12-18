use binary_jolt_verifier::stages::link::keccak_port::{
    KeccakPortError, KeccakPortRecord, KeccakPortShape,
};

#[expect(
    clippy::expect_used,
    reason = "an invalid record fixture fails the test"
)]
pub(super) fn write(shape: &KeccakPortShape, records: &[KeccakPortRecord]) -> Vec<Vec<bool>> {
    assert_eq!(records.len() as u64, shape.capacity());
    let mut buffers: Vec<_> = shape
        .exponents()
        .into_iter()
        .map(|exponent| vec![false; 1 << exponent])
        .collect();
    for (record, data) in (0_u64..).zip(records) {
        shape
            .visit_cells(record, data, |(segment, local)| {
                let cell = buffers
                    .get_mut(segment)
                    .and_then(|buffer| buffer.get_mut(usize::try_from(local).ok()?))
                    .ok_or(KeccakPortError::Cell { record })?;
                *cell = true;
                Ok(())
            })
            .expect("record fixture must match the segment buffers");
    }
    buffers
}
