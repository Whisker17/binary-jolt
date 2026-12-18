//! Standalone diagnostic drain. The device timer gives relative subintervals
//! inside one launch. CUDA events remain authoritative across launches.

use binary_jolt_keccak::{EventSchedule, Phase};

use super::{KeccakGkrError, ResidentPlan};
use crate::keccak_gkr::SKIP;

const DEPTH: usize = 12;
const DRAW_WORDS: usize = 6;
const RESERVATION: usize = 65536;
const INVALID: KeccakGkrError = KeccakGkrError::Order("resident diagnostic drain");

#[derive(Clone, Copy, Debug)]
pub struct DrawTiming {
    pub phase: Phase,
    pub bits: u32,
    pub blocks: u64,
    pub start_ns: u64,
    pub search_ns: u64,
    pub protected_ns: u64,
    pub end_ns: u64,
    pub trials: u64,
    pub batches: u64,
}

pub struct Diagnostics {
    pub trials: u64,
    pub reductions_ns: [u64; 2 * DEPTH],
    pub resets_ns: [[u64; 3]; DEPTH],
    pub table_transcript_ns: Vec<[u64; 2]>,
    pub draws: Vec<DrawTiming>,
}

impl Diagnostics {
    pub(super) fn bytes(rounds: usize, draws: usize) -> usize {
        // The leading trial total comes from the cursor, outside the timer array.
        let layer_words = 2 + 3 + 1 + 2 * rounds;
        8 * (1 + DEPTH * layer_words + draws * DRAW_WORDS)
    }

    pub(super) fn fits(rounds: usize, draws: usize) -> bool {
        Self::bytes(rounds, draws) - 8 <= RESERVATION
    }
}

struct Words<'a>(&'a [u8]);

impl Words<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u64; N], KeccakGkrError> {
        let (chunk, rest) = self.0.split_at_checked(N * 8).ok_or(INVALID)?;
        self.0 = rest;
        let mut values = [0; N];
        for (word, bytes) in values.iter_mut().zip(chunk.as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*bytes);
        }
        Ok(values)
    }
}

impl ResidentPlan {
    /// Diagnostic bytes following the captured proof, excluding status and proof.
    pub fn diagnostic_bytes(&self) -> usize {
        if self.ticked != 0 {
            return 0;
        }
        Diagnostics::bytes(
            self.geometry.shape.y_vars() - SKIP,
            self.program.draws as usize,
        )
    }

    /// Decode after the same successful drain as the raw, unencoded proof.
    /// The minimum nonce fixes the number of complete batches independently
    /// of the device counters.
    ///
    /// # Errors
    /// Reject a joint plan, truncated buffers, inconsistent trials or a draw
    /// outside its publication interval.
    pub fn diagnostics(&self, wire: &[u8], raw: &[u8]) -> Result<Diagnostics, KeccakGkrError> {
        if self.ticked != 0
            || wire.len() != self.proof_bytes()
            || raw.len() != self.diagnostic_bytes()
        {
            return Err(INVALID);
        }
        let shape = self.geometry.shape;
        let rounds = shape.y_vars() - SKIP;
        let mut words = Words(raw);
        let [trials] = words.take()?;
        let reductions_ns = words.take()?;
        let mut resets_ns = [[0; 3]; DEPTH];
        for resets in &mut resets_ns {
            *resets = words.take()?;
        }
        let origins = words.take::<DEPTH>()?;
        let table_transcript_ns = (0..DEPTH * rounds)
            .map(|_| words.take::<2>())
            .collect::<Result<Vec<_>, _>>()?;
        let schedule = EventSchedule::shared(shape, 0).map_err(|_| INVALID)?;
        let mut sites = schedule.events().iter().filter_map(|e| e.challenge_row());
        let nonces = wire
            .get(self.program.fields as usize * 16..)
            .ok_or(INVALID)?;
        let mut draws = Vec::with_capacity(self.program.sites.len());
        let mut last_end = 0;
        let mut total = 0;
        for (&bits, raw_nonce) in self.program.sites.iter().zip(nonces.as_chunks::<2>().0) {
            let site = sites.next().ok_or(INVALID)?;
            let nonce = u64::from(u16::from_le_bytes(*raw_nonce));
            if site.bits != u32::from(bits.get()) || nonce >= bits.nonce_bound() {
                return Err(INVALID);
            }
            let [start_ns, search_ns, protected_ns, end_ns, count, blocks] =
                words.take::<DRAW_WORDS>()?;
            let batch = if site.bits <= 2 { 8 } else { 256 };
            let batches = nonce / batch + 1;
            if count != (batches * batch).min(bits.nonce_bound())
                || blocks == 0
                || start_ns < last_end
                || start_ns > search_ns
                || search_ns >= protected_ns
                || protected_ns > end_ns
            {
                return Err(INVALID);
            }
            if let Phase::PackSegment { layer, round } = site.phase {
                if let Some(index) = round.checked_sub(SKIP) {
                    let [begin, end] = table_transcript_ns[layer * rounds + index];
                    let origin = origins[layer];
                    if start_ns.checked_sub(origin).ok_or(INVALID)? < begin
                        || end_ns.checked_sub(origin).ok_or(INVALID)? > end
                    {
                        return Err(INVALID);
                    }
                }
            }
            draws.push(DrawTiming {
                phase: site.phase,
                bits: site.bits,
                blocks,
                start_ns,
                search_ns,
                protected_ns,
                end_ns,
                trials: count,
                batches,
            });
            total += count;
            last_end = end_ns;
        }
        if sites.next().is_some() || !words.0.is_empty() || total != trials {
            return Err(INVALID);
        }
        Ok(Diagnostics {
            trials,
            reductions_ns,
            resets_ns,
            table_transcript_ns,
            draws,
        })
    }
}
