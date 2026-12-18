use super::PlannedChunk;

impl PlannedChunk {
    /// Row and per-domain record destinations in this chunk's buffers.
    pub fn fragment_offsets(&self) -> impl Iterator<Item = (usize, &[u64])> {
        let stride = self.cut.record_counts.len();
        self.fragments.iter().enumerate().map(move |(i, fragment)| {
            (
                fragment.output_offset,
                &self.fragment_record_offsets[i * stride..(i + 1) * stride],
            )
        })
    }
}
