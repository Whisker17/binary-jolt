//! The P7 estimate of an integer record's committed part: the advice
//! word and a balanced cycle pointer. The admitted placement owns the committed pointer.

use crate::family::pointer::{Pointer, PointerError};
use crate::{LOG_T_MAX, MAX_CHUNKS};

/// The default `M_RECORD_BITS` version parameter: the advice-plus-pointer
/// budget rule P7 aims for.
pub const M_RECORD_BITS: u32 = 128;

/// Estimated committed bits per live record: `advice_bits` hint bits plus the P7 pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordLayout {
    advice_bits: u32,
    pointer: Pointer,
}

impl RecordLayout {
    /// The execution's shared P7 pointer, selected from the widest present
    /// advice word. No present class means no record layout.
    pub fn shared(
        advice_bits: impl IntoIterator<Item = u32>,
        log_t: u32,
        record_bits: u32,
    ) -> Result<Option<Self>, PointerError> {
        if log_t > u32::from(LOG_T_MAX) {
            return Err(PointerError::TraceExponentTooLarge { log_t });
        }
        advice_bits
            .into_iter()
            .max()
            .map(|widest| Self::new(widest, log_t, record_bits))
            .transpose()
    }

    /// Rule P7: the least `d <= min(MAX_CHUNKS, log T)` with
    /// `advice_bits + P(log T, d) <= record_bits`. A custom budget below the
    /// smallest record width uses `MAX_CHUNKS` when the trace permits it.
    pub fn new(advice_bits: u32, log_t: u32, record_bits: u32) -> Result<Self, PointerError> {
        if log_t > u32::from(LOG_T_MAX) {
            return Err(PointerError::TraceExponentTooLarge { log_t });
        }
        let max_chunks = MAX_CHUNKS as u32;
        let pointer = (1..=max_chunks.min(log_t))
            .find_map(|chunks| {
                Pointer::balanced(log_t, chunks).ok().filter(|pointer| {
                    chunks == max_chunks
                        || u64::from(advice_bits) + pointer.committed_bits() as u64
                            <= u64::from(record_bits)
                })
            })
            .ok_or(PointerError::Chunks {
                log_t,
                chunks: max_chunks,
            })?;
        Ok(Self {
            advice_bits,
            pointer,
        })
    }

    pub fn advice_bits(&self) -> u32 {
        self.advice_bits
    }

    pub fn pointer(&self) -> &Pointer {
        &self.pointer
    }

    /// `w + P(log T, d)`.
    pub fn committed_bits(&self) -> usize {
        self.advice_bits as usize + self.pointer.committed_bits()
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert admitted P7 layouts")]
mod tests {
    use super::{PointerError, RecordLayout, M_RECORD_BITS};

    // keep: (d) shared pointer width follows the widest present advice block
    #[test]
    fn shared_p7_uses_widest_present_advice() {
        assert_eq!(RecordLayout::shared([], 24, M_RECORD_BITS).unwrap(), None);
        for (widths, advice, chunks, pointer_bits) in [
            (vec![32], 32, 6, 90),
            (vec![32, 64, 32], 64, 8, 56),
            (vec![64, 32], 64, 8, 56),
        ] {
            let layout = RecordLayout::shared(widths, 24, M_RECORD_BITS)
                .unwrap()
                .unwrap();
            assert_eq!(layout.advice_bits(), advice);
            assert_eq!(layout.pointer().widths().len(), chunks);
            assert_eq!(layout.pointer().committed_bits(), pointer_bits);
        }
    }

    // keep: (e) P7 rejects an oversized trace before deriving a pointer layout
    #[test]
    fn p7_rejects_trace_exponent_32() {
        let error = PointerError::TraceExponentTooLarge { log_t: 32 };
        assert_eq!(RecordLayout::new(64, 32, M_RECORD_BITS), Err(error));
        assert_eq!(RecordLayout::shared([], 32, M_RECORD_BITS), Err(error));
    }
}
