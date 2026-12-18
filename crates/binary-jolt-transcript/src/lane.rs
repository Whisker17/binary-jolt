//! Lane-held Keccak-f[1600] overwrite duplex with lazy rate exhaustion.

#[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
use jolt_platform::keccak::keccakf;
#[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
use keccak::Keccak as KeccakPermutation;
#[cfg(any(feature = "prover-grinding", feature = "test-utils"))]
use spongefish::ProverState as SpongeProverState;
#[cfg(feature = "prover-grinding")]
use spongefish::VerificationError;
#[cfg(feature = "test-utils")]
use spongefish::VerifierState;
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

#[cfg(all(feature = "prover-grinding", feature = "arch"))]
use binary_jolt_keccak_f::VECTOR_LEN;
#[cfg(feature = "test-utils")]
use jolt_transcript::LaneWork;
#[cfg(feature = "prover-grinding")]
use jolt_transcript::{evaluate_candidate, search, search_suffix, Candidates, SpongePow};
use jolt_transcript::{PowSponge, UniformBytes};
#[cfg(feature = "test-utils")]
use trace::TraceId;

#[cfg(feature = "test-utils")]
mod trace;
#[cfg(feature = "test-utils")]
pub use trace::{
    trace_permutations, PermutationEvent, SuffixChecker, SuffixViolation, TraceError, TraceSummary,
};

const RATE: usize = 16;
/// Keccak overwrite duplex rate in bytes; a word index into the rate is below `LANE_RATE_BYTES / 8`.
pub const LANE_RATE_BYTES: usize = RATE * 8;

/// Keccak-f[1600] overwrite duplex, with a 128-byte rate and 72-byte capacity.
///
/// The primitive is byte-oriented, including partial lane operations. Native
/// transcript encodings and challenge codecs keep protocol operations aligned
/// to eight-byte words. Empty absorbs and squeezes leave both cursors unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneKeccak {
    state: [u64; 25],
    absorbed: usize,
    squeezed: usize,
    #[cfg(all(feature = "test-utils", any(not(target_os = "zkvm"), test)))]
    work: LaneWork,
    #[cfg(feature = "test-utils")]
    trace: TraceId,
}

#[cfg(feature = "lane-cursor")]
impl LaneKeccak {
    pub(crate) const fn positions(&self) -> (usize, usize) {
        (self.absorbed, self.squeezed)
    }
}

impl Default for LaneKeccak {
    fn default() -> Self {
        Self {
            state: [0; 25],
            absorbed: 0,
            squeezed: LANE_RATE_BYTES,
            #[cfg(all(feature = "test-utils", any(not(target_os = "zkvm"), test)))]
            work: LaneWork::default(),
            #[cfg(feature = "test-utils")]
            trace: TraceId::default(),
        }
    }
}

#[cfg(not(all(feature = "keccak-precompile", target_arch = "riscv64")))]
fn permute(state: &mut [u64; 25]) {
    KeccakPermutation::new().with_f1600(|f1600| f1600(state));
}

#[cfg(all(feature = "keccak-precompile", target_arch = "riscv64"))]
fn permute(state: &mut [u64; 25]) {
    keccakf(state);
}

impl LaneKeccak {
    fn permute_state(&mut self) {
        #[cfg(feature = "test-utils")]
        let input = self.state;
        permute(&mut self.state);
        #[cfg(all(feature = "test-utils", any(not(target_os = "zkvm"), test)))]
        {
            self.work.permutations += 1;
        }
        #[cfg(feature = "test-utils")]
        self.trace.permuted(input, self.state);
    }
}

impl DuplexSpongeInit for LaneKeccak {
    fn init(session_id: &[u8; 32]) -> Self {
        let mut sponge = Self::default();
        #[cfg(all(feature = "test-utils", any(not(target_os = "zkvm"), test)))]
        {
            sponge.work.initializations += 1;
        }
        let _ = sponge.absorb(session_id);
        sponge
    }
}

impl DuplexSpongeInterface for LaneKeccak {
    type U = u8;

    fn absorb(&mut self, mut input: &[u8]) -> &mut Self {
        #[cfg(all(feature = "test-utils", any(not(target_os = "zkvm"), test)))]
        {
            self.work.absorb_calls += 1;
            self.work.absorbed_bytes += input.len() as u64;
            self.work.empty_absorbs += u64::from(input.is_empty());
        }
        if input.is_empty() {
            return self;
        }
        self.squeezed = LANE_RATE_BYTES;
        while !input.is_empty() {
            if self.absorbed == LANE_RATE_BYTES {
                self.permute_state();
                self.absorbed = 0;
            }
            let count = input.len().min(LANE_RATE_BYTES - self.absorbed);
            let (now, rest) = input.split_at(count);
            let end = self.absorbed + count;
            // The serialized rate consists of little-endian permutation lanes.
            if cfg!(target_endian = "big") {
                self.state = self.state.map(u64::to_le);
            }
            if let Some(span) = bytemuck::bytes_of_mut(&mut self.state).get_mut(self.absorbed..end)
            {
                span.copy_from_slice(now);
            }
            if cfg!(target_endian = "big") {
                self.state = self.state.map(u64::from_le);
            }
            self.absorbed = end;
            input = rest;
        }
        self
    }

    fn squeeze(&mut self, mut output: &mut [u8]) -> &mut Self {
        #[cfg(all(feature = "test-utils", any(not(target_os = "zkvm"), test)))]
        {
            self.work.squeeze_calls += 1;
            self.work.squeezed_bytes += output.len() as u64;
            self.work.empty_squeezes += u64::from(output.is_empty());
        }
        if output.is_empty() {
            return self;
        }
        self.absorbed = 0;
        while !output.is_empty() {
            if self.squeezed == LANE_RATE_BYTES {
                self.permute_state();
                self.squeezed = 0;
            }
            let count = output.len().min(LANE_RATE_BYTES - self.squeezed);
            let (now, rest) = output.split_at_mut(count);
            let end = self.squeezed + count;
            let little_endian;
            let state = if cfg!(target_endian = "little") {
                &self.state
            } else {
                little_endian = self.state.map(u64::to_le);
                &little_endian
            };
            if let Some(span) = bytemuck::bytes_of(state).get(self.squeezed..end) {
                now.copy_from_slice(span);
            }
            self.squeezed = end;
            output = rest;
        }
        self
    }
}

#[expect(unsafe_code, reason = "attests to the UniformBytes contract")]
// SAFETY: LaneKeccak binds the session in a Keccak overwrite duplex with little-endian lanes.
unsafe impl UniformBytes for LaneKeccak {}

#[expect(unsafe_code, reason = "attests to the PowSponge contract")]
// SAFETY: Cloning copies the lanes and cursors by value, creating an independent,
// byte-equivalent snapshot. Normalizing a full rate performs the pending
// permutation before nonce absorption. Both search paths overwrite the nonce
// and test the same squeezed word.
unsafe impl PowSponge for LaneKeccak {
    #[cfg(feature = "prover-grinding")]
    #[track_caller]
    fn search_pow_with(
        &self,
        pow: SpongePow,
        _fallback: impl FnOnce(SpongePow, Self) -> Option<u64>,
    ) -> Option<u64> {
        let sponge = self.prepare_pow();
        if sponge.absorbed.is_multiple_of(8) {
            search(pow, &PreparedPow { sponge })
        } else {
            pow.search_prepared(&sponge)
        }
    }

    fn prepare_pow(&self) -> Self {
        let mut prepared = self.clone();
        if prepared.absorbed == LANE_RATE_BYTES {
            prepared.permute_state();
            prepared.absorbed = 0;
        }
        prepared
    }
}

/// An owned pre-nonce public sponge snapshot, normalized for one-word nonces.
///
/// This carries neither private randomness nor NARG bytes. It can evaluate
/// candidates and expose the device input, but cannot restore a live transcript.
#[cfg(feature = "prover-grinding")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedPow {
    sponge: LaneKeccak,
}

#[cfg(feature = "prover-grinding")]
impl PreparedPow {
    /// Normalized public permutation lanes, in little-endian lane order.
    pub const fn lanes(&self) -> &[u64; 25] {
        &self.sponge.state
    }

    /// The rate lane overwritten by the nonce's little-endian word.
    pub const fn nonce_word_index(&self) -> usize {
        self.sponge.absorbed / 8
    }

    /// The check word after overwriting the nonce and applying Keccak-f once.
    pub fn check_word(&self, nonce: u64) -> u64 {
        let mut check = [0; 8];
        evaluate_candidate(&self.sponge, &nonce.to_le_bytes(), &mut check);
        u64::from_le_bytes(check)
    }

    /// Records an accelerator candidate's captured permutation boundary under
    /// this prepared clone's identity in the active test trace.
    #[cfg(feature = "test-utils")]
    pub fn trace_candidate(&self, input: [u64; 25], output: [u64; 25]) {
        self.sponge.trace.candidate(input, output);
    }

    /// Return the least nonce in the canonical range using the shared engine.
    /// Zero difficulty returns no nonce; exhaustion and unsupported difficulty
    /// return `VerificationError` without changing any transcript.
    #[track_caller]
    pub fn search(&self, bits: u32) -> Result<Option<u64>, VerificationError> {
        if bits == 0 {
            return Ok(None);
        }
        let pow = SpongePow::new(bits).ok_or(VerificationError)?;
        search(pow, self).map(Some).ok_or(VerificationError)
    }

    /// Find the least passing nonce at or after `first` in the canonical range.
    /// Return the number of evaluations, including repeated or speculative queries.
    pub fn search_from(
        &self,
        bits: u32,
        first: u64,
    ) -> Result<(Option<u64>, u64), VerificationError> {
        let pow = SpongePow::new(bits).ok_or(VerificationError)?;
        Ok(search_suffix(pow, self, first))
    }
}

/// Prepare a public pre-nonce snapshot without advancing the live transcript.
///
/// An exhausted absorb rate is permuted once before any candidate is cloned.
/// Non-word-aligned positions reject; native transcript payloads always align.
#[cfg(feature = "prover-grinding")]
pub fn prepare_public_grind<R>(
    transcript: &SpongeProverState<LaneKeccak, R>,
) -> Result<PreparedPow, VerificationError>
where
    R: DuplexSpongeInit<U = u8>,
{
    let sponge = transcript.duplex_sponge_state.prepare_pow();
    if !sponge.absorbed.is_multiple_of(8) {
        return Err(VerificationError);
    }
    Ok(PreparedPow { sponge })
}

/// Read-only lane state and byte cursors for independently instantiated tests.
#[cfg(feature = "test-utils")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneInspection {
    /// Full permutation lanes in little-endian order.
    pub lanes: [u64; 25],
    /// Next absorbed byte, including the lazy full-rate value `LANE_RATE_BYTES`.
    pub absorb_pos: usize,
    /// Next squeezed byte, including the exhausted-rate value `LANE_RATE_BYTES`.
    pub squeeze_pos: usize,
}

#[cfg(feature = "test-utils")]
impl LaneKeccak {
    /// Work executed by this instance, including its initializer.
    ///
    /// Clones receive an independent copy; candidate-search clones never add to
    /// the live instance's counters. Empty operations count as calls, but add no
    /// bytes or permutations. zkVM guest builds leave these counters at zero. The guest
    /// census measures work from executed instructions.
    pub const fn work_counts(&self) -> LaneWork {
        #[cfg(any(not(target_os = "zkvm"), test))]
        {
            self.work
        }
        #[cfg(all(target_os = "zkvm", not(test)))]
        {
            LaneWork {
                initializations: 0,
                absorb_calls: 0,
                empty_absorbs: 0,
                absorbed_bytes: 0,
                squeeze_calls: 0,
                empty_squeezes: 0,
                squeezed_bytes: 0,
                permutations: 0,
            }
        }
    }

    /// Inspect the primitive without advancing or restoring any state.
    pub fn inspect(&self) -> LaneInspection {
        LaneInspection {
            lanes: self.state,
            absorb_pos: self.absorbed,
            squeeze_pos: self.squeezed,
        }
    }
}

/// Inspect a native prover's public lane state without accessing its RNG/NARG.
#[cfg(feature = "test-utils")]
pub fn inspect_prover_lane<R>(transcript: &SpongeProverState<LaneKeccak, R>) -> LaneInspection
where
    R: DuplexSpongeInit<U = u8>,
{
    transcript.duplex_sponge_state.inspect()
}

/// Inspect a native verifier's public lane state without advancing it.
#[cfg(feature = "test-utils")]
pub fn inspect_verifier_lane(transcript: &VerifierState<'_, LaneKeccak>) -> LaneInspection {
    transcript.duplex_sponge_state.inspect()
}

/// Read actual work on the native prover's live public sponge instance.
#[cfg(feature = "test-utils")]
pub fn inspect_prover_lane_work<R>(transcript: &SpongeProverState<LaneKeccak, R>) -> LaneWork
where
    R: DuplexSpongeInit<U = u8>,
{
    transcript.duplex_sponge_state.work_counts()
}

/// Read actual work on the native verifier's live public sponge instance.
#[cfg(feature = "test-utils")]
pub fn inspect_verifier_lane_work(transcript: &VerifierState<'_, LaneKeccak>) -> LaneWork {
    transcript.duplex_sponge_state.work_counts()
}

#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
#[expect(
    unexpected_cfgs,
    unused_results,
    dead_code,
    reason = "unmodified pinned stock test reference"
)]
#[path = "lane/reference_duplex.rs"]
mod reference_duplex;

#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
use reference_duplex::{DuplexSponge as StockDuplex, Permutation as StockPermutationTrait};

/// Independently instantiated stock byte duplex with read-only state inspection.
///
/// This test facility uses the pinned spongefish 0.8.0 byte-duplex source with
/// a read-only accessor. It exposes no live transcript restoration operation.
#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
pub struct StockKeccakInspection(StockDuplex<StockPermutation, 200, 128>);

#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
impl StockKeccakInspection {
    /// Initialize from the exact raw 32-byte session, with no extra instance.
    pub fn new(session: &[u8; 32]) -> Self {
        use reference_duplex::DuplexSpongeInit as _;
        Self(StockDuplex::init(session))
    }

    /// Absorb the exact bytes into the independent byte duplex.
    pub fn absorb(&mut self, bytes: &[u8]) {
        use reference_duplex::DuplexSpongeInterface as _;
        let _ = self.0.absorb(bytes);
    }

    /// Squeeze bytes from the independent byte duplex.
    pub fn squeeze(&mut self, bytes: &mut [u8]) {
        use reference_duplex::DuplexSpongeInterface as _;
        let _ = self.0.squeeze(bytes);
    }

    /// Full stock permutation state and both byte cursors.
    pub fn inspect(&self) -> LaneInspection {
        let (bytes, absorb_pos, squeeze_pos) = self.0.inspect();
        let (words, _) = bytes.as_chunks::<8>();
        let mut lanes = [0; 25];
        for (lane, bytes) in lanes.iter_mut().zip(words) {
            *lane = u64::from_le_bytes(*bytes);
        }
        LaneInspection {
            lanes,
            absorb_pos,
            squeeze_pos,
        }
    }
}

#[cfg(all(test, feature = "test-utils", feature = "transcript-keccak"))]
#[path = "lane/tests.rs"]
mod tests;

#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
#[derive(Clone, Default)]
struct StockPermutation;

#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
impl StockPermutationTrait<200> for StockPermutation {
    type U = u8;

    fn permute_mut(&self, state: &mut [u8; 200]) {
        use spongefish::instantiations::KeccakF1600;
        use spongefish::Permutation;
        KeccakF1600.permute_mut(state);
    }
}

#[cfg(feature = "prover-grinding")]
impl Candidates for PreparedPow {
    fn batch<const N: usize>(&self, start: u64, last: u64, bits: u32) -> (Option<u64>, u64) {
        if N == 0 {
            return (None, 0);
        }
        #[cfg(feature = "arch")]
        {
            let words = self.check_words::<N>(start);
            let nonce = words.into_iter().enumerate().find_map(|(offset, word)| {
                start
                    .checked_add(offset as u64)
                    .filter(|&nonce| nonce <= last && word.trailing_zeros() >= bits)
            });
            (nonce, N.div_ceil(VECTOR_LEN) as u64 * VECTOR_LEN as u64)
        }
        #[cfg(not(feature = "arch"))]
        {
            (|nonce| self.check_word(nonce)).batch::<N>(start, last, bits)
        }
    }
}

#[cfg(all(feature = "prover-grinding", feature = "arch"))]
impl PreparedPow {
    pub(crate) fn check_words<const N: usize>(&self, start: u64) -> [u64; N] {
        let mut words = [0; N];
        for (group, output) in words.chunks_mut(VECTOR_LEN).enumerate() {
            let mut state = self.lanes().map(|word| [word; VECTOR_LEN]);
            // prepare_public_grind and the lane search check word alignment;
            // prepare_pow normalizes the exhausted rate before this snapshot exists.
            if let Some(nonces) = state.get_mut(self.nonce_word_index()) {
                for (offset, nonce) in nonces.iter_mut().enumerate() {
                    *nonce = start.saturating_add((group * VECTOR_LEN + offset) as u64);
                }
            }
            #[cfg(feature = "test-utils")]
            let input = trace::active().then_some(state);
            binary_jolt_keccak_f::permute(&mut state);
            #[cfg(feature = "test-utils")]
            if let Some(input) = input {
                self.sponge.trace.candidates(&input, &state);
            }
            if let Some(first) = state.first().and_then(|word| word.get(..output.len())) {
                output.copy_from_slice(first);
            }
        }
        words
    }
}
