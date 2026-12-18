//! Scheduled payloads from host execution and checked device replay.

use jolt_field::F128;
use std::{mem::size_of_val, ops::Range};

/// The output of one prover session, including unabsorbed hints.
#[derive(Default)]
pub struct Output {
    bytes: Vec<u8>,
    #[cfg(feature = "test-utils")]
    log: Option<Vec<Item>>,
}

/// One protocol item, including reserved spans subsequently filled in place.
#[cfg(feature = "test-utils")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// Protocol site.
    pub label: &'static str,
    /// Payload encoding.
    pub kind: &'static str,
    /// Absolute byte range.
    pub range: Range<usize>,
}

impl Output {
    /// Enable an offset log from the beginning of the proof.
    #[cfg(feature = "test-utils")]
    pub fn logged() -> Self {
        Self {
            bytes: Vec::new(),
            log: Some(Vec::new()),
        }
    }

    /// Return the emitted ranges, in order.
    #[cfg(feature = "test-utils")]
    pub fn items(&self) -> &[Item] {
        self.log.as_deref().unwrap_or_default()
    }

    /// Current end offset.
    pub fn position(&self) -> usize {
        self.bytes.len()
    }

    /// Finish an output after all scheduled gathers have returned.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    fn record(&mut self, _label: &'static str, _kind: &'static str, _start: usize) {
        debug_assert!(_start <= self.position());
        #[cfg(feature = "test-utils")]
        if let Some(log) = self.log.as_mut().filter(|_| _start < self.bytes.len()) {
            log.push(Item {
                label: _label,
                kind: _kind,
                range: _start..self.bytes.len(),
            });
        }
    }

    /// Append one unframed item.
    pub fn send(&mut self, label: &'static str, bytes: &[u8]) {
        self.append(label, "bytes", bytes);
    }

    /// Append an item with an explicit encoding.
    pub fn append(&mut self, label: &'static str, kind: &'static str, bytes: &[u8]) {
        let start = self.position();
        self.bytes.extend_from_slice(bytes);
        self.record(label, kind, start);
    }

    /// Append the exact scheduled field width, including any protocol zeroes.
    pub fn fields(&mut self, label: &'static str, fields: &[F128]) {
        let start = self.position();
        for field in fields {
            self.bytes.extend_from_slice(&field.to_raw().to_le_bytes());
        }
        self.record(label, "fields", start);
    }

    /// Append a row or sibling span in wire order.
    pub fn hint_words(&mut self, label: &'static str, words: &[u64]) {
        if words.is_empty() {
            return;
        }
        let start = self.position();
        self.bytes.reserve(size_of_val(words));
        for word in words {
            self.bytes.extend_from_slice(&word.to_le_bytes());
        }
        self.record(label, "hint", start);
    }

    /// Reserve the exact rows or siblings after a position draw.
    pub fn reserve_hint(&mut self, label: &'static str, len: usize) -> Range<usize> {
        let start = self.position();
        self.bytes.extend(std::iter::repeat_n(0, len));
        if len != 0 {
            self.record(label, "hint", start);
        }
        start..self.position()
    }

    /// Fill a reserved span without shifting any later positions.
    pub fn fill_hint_words(&mut self, range: Range<usize>, words: &[u64]) -> Option<()> {
        let slot = self.bytes.get_mut(range)?;
        if slot.len() != size_of_val(words) {
            return None;
        }
        for (lane, word) in slot.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            *lane = word.to_le_bytes();
        }
        Some(())
    }
}
