use super::{Launch, ReplayError};

const WINDOW_WORDS: usize = 72;
const BOUNDARY_WORDS: usize = WINDOW_WORDS + 1;
const SCRATCH_WORDS: usize = 3;

const MAX_LANE_ROWS: usize = 1024;
const MAX_WINDOW_LANES: usize = 128;
const WINDOWS_PER_BATCH: usize = 64;
// One expansion launch per pinned upload slab.
const BATCH_WORDS: usize = (8 << 20) / size_of::<u64>();
const OFFSET_BITS: u32 = 24;
const _: () = assert!(BATCH_WORDS <= 1 << OFFSET_BITS);

#[derive(Clone, Copy)]
pub struct EventBatchShape {
    lanes: usize,
    windows: usize,
    window_words: usize,
    payload_words: usize,
}

impl EventBatchShape {
    pub fn new(rows: usize, lanes: usize, total: usize, pair: bool) -> Result<Self, ReplayError> {
        if !(1..=MAX_WINDOW_LANES).contains(&lanes) || !(1..=MAX_LANE_ROWS).contains(&rows) {
            return Err(ReplayError::Window);
        }
        let windows = total.div_ceil(lanes).min(WINDOWS_PER_BATCH);
        let words_per_row = if pair { 5 } else { 4 };
        let window_words = WINDOW_WORDS + lanes * (BOUNDARY_WORDS + 4 + words_per_row * rows);
        let payload_words = (windows * (window_words + 1)).min(BATCH_WORDS);
        Ok(Self {
            lanes,
            windows,
            window_words,
            payload_words,
        })
    }

    pub fn status_words(self) -> usize {
        2 * SCRATCH_WORDS + (7 * self.lanes + 4) * self.windows
    }
}

pub struct EventBatch {
    shape: EventBatchShape,
    windows: usize,
    words: Vec<u64>,
}

impl EventBatch {
    pub fn new(shape: EventBatchShape) -> Self {
        Self {
            shape,
            windows: 0,
            words: vec![0; shape.windows],
        }
    }

    pub fn fits(&self, words: usize) -> bool {
        self.windows < self.shape.windows && words <= self.shape.payload_words - self.words.len()
    }

    pub fn push(&mut self, first: usize, lanes: usize, packet: &[u64]) -> Result<(), ReplayError> {
        if !self.fits(packet.len())
            || packet.len() > self.shape.window_words
            || !(1..=self.shape.lanes).contains(&lanes)
        {
            return Err(ReplayError::Window);
        }
        // The next descriptor gives this window's end, replacing the final
        // entry of its lane offset table. Thus batching adds no H2D bytes.
        let first = u32::try_from(first).map_err(|_| ReplayError::Window)?;
        self.words[self.windows] =
            (u64::from(first) << 32) | ((lanes as u64) << OFFSET_BITS) | self.words.len() as u64;
        self.words.extend_from_slice(packet);
        self.windows += 1;
        Ok(())
    }

    pub fn launch(mut self, launch: &mut Launch) -> Option<Vec<u64>> {
        if self.windows == 0 {
            return None;
        }
        launch.first = self.windows as u64;
        launch.lanes = self.shape.lanes as u64;
        let unused = self.shape.windows - self.windows;
        self.words.copy_within(..self.windows, unused);
        for descriptor in &mut self.words[unused..self.shape.windows] {
            *descriptor -= unused as u64;
        }
        drop(self.words.drain(..unused));
        launch.rows = self.words.len() as u64;
        Some(self.words)
    }
}
