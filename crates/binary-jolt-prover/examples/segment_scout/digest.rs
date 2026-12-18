use binary_jolt_tracer::segment::{Segment, SegmentData};
use sha2::{Digest, Sha256};

#[derive(Default)]
pub(super) struct ScoutDigest(Sha256);

impl ScoutDigest {
    pub(super) fn chunk(&mut self, data: &SegmentData, segments: &[Segment], dirty_pages: &[u64]) {
        self.words([data.tape_origin, data.checkpoints.len() as u64]);
        for checkpoint in &data.checkpoints {
            self.words(checkpoint.registers);
            self.words([
                checkpoint.pc,
                checkpoint.row,
                checkpoint.tape_cursor,
                checkpoint.word_zero,
            ]);
        }
        self.words([segments.len() as u64]);
        for segment in segments {
            let census = &segment.census;
            self.words([
                segment.entry,
                segment.exit,
                segment.port_start,
                segment.port_end,
                census.rows,
                census.ports,
                census.straddles,
                census.tape_words,
                census.highest_word,
                census.record_start,
            ]);
            for delta in census.nonzero_delta {
                self.0.update(delta.to_le_bytes());
            }
        }
        self.words([data.ports.len() as u64]);
        for record in &data.ports {
            self.words([record.cycle, record.post_start, record.post_count]);
        }
        for slab in [
            data.tape.as_slice(),
            data.post_words.as_slice(),
            data.record_counts.as_slice(),
            dirty_pages,
        ] {
            self.words([slab.len() as u64]);
            self.words(slab.iter().copied());
        }
    }

    pub(super) fn finish(self) -> String {
        hex::encode(self.0.finalize())
    }

    fn words(&mut self, words: impl IntoIterator<Item = u64>) {
        for word in words {
            self.0.update(word.to_le_bytes());
        }
    }
}
