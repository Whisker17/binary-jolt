#[cfg(feature = "test-utils")]
use super::ChunkSealer;
use super::{
    budget::ram_minimum, first_passing, legality::EdgeContext, ChunkAssembler, ChunkBuilder,
    ChunkingError,
};
use crate::{
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    prover::{
        advice::{AdviceReplay, CommittedAdvice},
        backend::ResidentAdviceCommitment,
        CpuBackend, ProvingBackend,
    },
};
use binary_jolt_verifier::{
    advice::{check_context, AdviceError, AdviceIdentity, AdviceRegion, CheckedAdvisedExecution},
    error::BinaryJoltVerifierError,
    statement::CheckedInputs,
    transcript::BinaryJoltTranscript,
};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice};
use std::sync::{Arc, OnceLock};

/// The source moves once to the sealer. The builder retains only shared replay
/// rows and contexts after `into_prover` splits the two pipeline stages.
pub(super) struct ChunkAdvice {
    pub source: Option<CommittedAdvice>,
    pub replay: Option<AdviceReplay>,
    pub resident_genesis: bool,
    pub execution: Arc<AdvisedChunks>,
}

pub(super) struct AdvisedChunks {
    single: Arc<CheckedAdvisedExecution>,
    single_ram: u8,
    continuation: OnceLock<Arc<CheckedAdvisedExecution>>,
}

impl AdvisedChunks {
    pub fn context(&self) -> &Arc<CheckedAdvisedExecution> {
        self.continuation.get().unwrap_or(&self.single)
    }
}

impl ChunkAdvice {
    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn for_generation(single: CheckedAdvisedExecution, single_ram: u8) -> Self {
        Self {
            source: None,
            replay: None,
            resident_genesis: false,
            execution: Arc::new(AdvisedChunks {
                single: Arc::new(single),
                single_ram,
                continuation: OnceLock::new(),
            }),
        }
    }

    pub fn split(&mut self) -> Self {
        Self {
            source: self.source.take(),
            replay: None,
            resident_genesis: self.resident_genesis,
            execution: Arc::clone(&self.execution),
        }
    }
}

impl<'a, S: BitsCommitmentProver> ChunkBuilder<'a, S> {
    fn check_genesis(&self, n_max: u32) -> Result<(), ChunkingError> {
        if !self.cut.is_fresh() || self.cut.has_run_profile() || self.assembly.advice.is_some() {
            return Err(ChunkingError::UnsupportedExecution);
        }
        if n_max == 0 {
            return Err(ChunkingError::Dimension);
        }
        check_context(
            self.assembly.preprocessing.verifier(),
            self.assembly.statement,
            self.assembly.log_T,
        )
        .map_err(BinaryJoltProverError::from)?;
        Ok(())
    }

    /// The guest reads the framed bytes from its device. Only the extent
    /// histogram needs their word indices before the proof backend commits them.
    pub(super) fn seed_checkpoints(
        &mut self,
        bytes: &[u8],
        n_max: u32,
    ) -> Result<AdviceRegion, ChunkingError> {
        self.check_genesis(n_max)?;
        let assembly = &self.assembly;
        let device = &assembly.statement.device;
        let verifier = assembly.preprocessing.verifier();
        let registration = assembly
            .registration
            .as_ref()
            .ok_or(ChunkingError::UnsupportedExecution)?;
        let fields = registration.fields();
        let limits = fields.statement_caps;
        let region = AdviceRegion::new(&device.memory_layout, bytes.len() as u64)
            .map_err(BinaryJoltProverError::from)?;
        if n_max > limits.chunk_count_max
            || !verifier
                .admission()
                .policy()
                .continuation
                .allows_horizon(n_max)
            || region.byte_length() > limits.advice_bytes_max
            || !device.trusted_advice.is_empty()
            || !device.untrusted_advice.is_empty()
            || registration.hash_suite() != verifier.hash_suite()
            || u16::from(S::transcript_parameter_set(assembly.parameters)) != fields.parameter_set
        {
            return Err(BinaryJoltProverError::Advice(AdviceError::Admission).into());
        }
        let end = region
            .start_word()
            .checked_add(region.capacity_bytes() / 8)
            .ok_or(ChunkingError::Dimension)?;
        if assembly
            .initial_ram
            .first()
            .is_some_and(|&(word, _)| word < end)
            || assembly
                .initial_ram
                .windows(2)
                .any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err(BinaryJoltProverError::Advice(AdviceError::Replay).into());
        }
        let caps = self.cut.caps.as_mut().ok_or(ChunkingError::Dimension)?;
        for (offset, word) in bytes.chunks(8).enumerate() {
            if word.iter().any(|&byte| byte != 0) {
                caps.seed_advice(region.start_word() + offset as u64)?;
            }
        }
        self.cut.horizon = Some(n_max);
        Ok(region)
    }

    /// Seeds genesis advice words for scouting without committing the advice on a
    /// proving backend. Produces the same initial RAM image, extent caps, and
    /// horizon as [`Self::with_untrusted_advice_with_backend`].
    pub fn with_scout_advice(mut self, bytes: &[u8], n_max: u32) -> Result<Self, ChunkingError> {
        self.check_genesis(n_max)?;
        let assembly = &mut self.assembly;
        let region =
            AdviceRegion::new(&assembly.statement.device.memory_layout, bytes.len() as u64)
                .map_err(BinaryJoltProverError::from)?;
        let start = region.start_word();
        let (chunks, tail) = bytes.as_chunks::<8>();
        let _ = start
            .checked_add(chunks.len() as u64)
            .ok_or(ChunkingError::Dimension)?;
        const PAR_MIN_WORDS: usize = 16_384;
        let mut initial = if chunks.len() >= PAR_MIN_WORDS {
            let parts: Vec<_> = chunks
                .par_chunks(PAR_MIN_WORDS)
                .enumerate()
                .map(|(chunk_idx, slice)| {
                    let base = start + (chunk_idx * PAR_MIN_WORDS) as u64;
                    let mut out = Vec::with_capacity(slice.len());
                    let mut hist = [0_i64; 65];
                    let mut max_end = 0_u64;
                    for (offset, &raw) in slice.iter().enumerate() {
                        let word = u64::from_le_bytes(raw);
                        if word != 0 {
                            let addr = base + offset as u64;
                            hist[addr.bit_width() as usize] += 1;
                            max_end = max_end.max(addr.saturating_add(1));
                            out.push((addr, word));
                        }
                    }
                    (out, hist, max_end)
                })
                .collect();
            let advice_words: usize = parts.iter().map(|(words, _, _)| words.len()).sum();
            let mut initial = Vec::with_capacity(
                advice_words + usize::from(!tail.is_empty()) + assembly.initial_ram.len(),
            );
            let mut total_hist = [0_i64; 65];
            let mut max_end = 0_u64;
            for (words, hist, part_end) in parts {
                initial.extend_from_slice(&words);
                for (dst, src) in total_hist.iter_mut().zip(hist) {
                    *dst += src;
                }
                max_end = max_end.max(part_end);
            }
            if let Some(caps) = &mut self.cut.caps {
                caps.seed_advice_histogram(&total_hist, max_end)?;
            }
            initial
        } else {
            let mut initial = Vec::with_capacity(
                chunks.len() + usize::from(!tail.is_empty()) + assembly.initial_ram.len(),
            );
            for (offset, &chunk) in chunks.iter().enumerate() {
                let word = u64::from_le_bytes(chunk);
                if word != 0 {
                    let addr = start + offset as u64;
                    if let Some(caps) = &mut self.cut.caps {
                        caps.seed_advice(addr)?;
                    }
                    initial.push((addr, word));
                }
            }
            initial
        };
        if !tail.is_empty() {
            let mut packed = [0_u8; 8];
            packed[..tail.len()].copy_from_slice(tail);
            let word = u64::from_le_bytes(packed);
            if word != 0 {
                let addr = start + chunks.len() as u64;
                if let Some(caps) = &mut self.cut.caps {
                    caps.seed_advice(addr)?;
                }
                initial.push((addr, word));
            }
        }
        let boundary_bad = initial
            .last()
            .zip(assembly.initial_ram.first())
            .is_some_and(|(&(last_advice, _), &(first_prog, _))| last_advice >= first_prog);
        let prog_bad = if assembly.initial_ram.len() >= PAR_MIN_WORDS {
            assembly
                .initial_ram
                .par_windows(2)
                .any(|pair| pair[0].0 >= pair[1].0)
        } else {
            assembly
                .initial_ram
                .windows(2)
                .any(|pair| pair[0].0 >= pair[1].0)
        };
        if boundary_bad || prog_bad {
            return Err(BinaryJoltProverError::Advice(AdviceError::Replay).into());
        }
        initial.extend_from_slice(&assembly.initial_ram);
        assembly.initial_ram = initial;
        self.cut.horizon = Some(n_max);
        Ok(self)
    }

    /// Commits and seeds the single private genesis stream before any facts.
    /// `into_prover().into_parts()` transfers its opening state to the sealer.
    /// A continuation profile is checked only when the builder emits First.
    pub fn with_untrusted_advice(self, bytes: &[u8], n_max: u32) -> Result<Self, ChunkingError> {
        self.with_untrusted_advice_with_backend(bytes, n_max, &CpuBackend)
    }

    /// Seeds genesis advice and commits it with the backend that will seal the chunks.
    /// Pass the same backend instance to [`Self::into_prover_with_backend`].
    pub fn with_untrusted_advice_with_backend(
        mut self,
        bytes: &[u8],
        n_max: u32,
        backend: &'a impl ProvingBackend,
    ) -> Result<Self, ChunkingError> {
        self.check_genesis(n_max)?;
        let assembly = &mut self.assembly;
        assembly.prepare_backend(backend)?;
        let source = CommittedAdvice::new_with_backend::<BinaryJoltTranscript>(
            &assembly.statement.device.memory_layout,
            bytes,
            backend,
        )?;
        let replay = source
            .replay()
            .ok_or(BinaryJoltProverError::Advice(AdviceError::Replay))?;
        let execution = assembly.advised_genesis(replay.identity(), n_max)?;
        let mut initial = replay
            .words()
            .map(|pair| {
                if let Some(caps) = &mut self.cut.caps {
                    caps.seed_advice(pair.0)?;
                }
                Ok::<_, ChunkingError>(pair)
            })
            .collect::<Result<Vec<_>, _>>()?;
        initial.extend_from_slice(&assembly.initial_ram);
        if initial.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(BinaryJoltProverError::Advice(AdviceError::Replay).into());
        }
        assembly.initial_ram = initial;
        self.cut.horizon = Some(n_max);
        assembly.advice = Some(ChunkAdvice {
            source: Some(source),
            replay: Some(replay),
            resident_genesis: false,
            execution,
        });
        Ok(self)
    }

    /// Binds a device-resident genesis advice commitment (identity, generation,
    /// and device oracle) without host row packing or host replay allocation.
    /// Prepares `backend`, validates and seeds `initial_advice_words` into the
    /// genesis RAM image (and extent caps if configured), and computes the
    /// common execution digest from the checked continuation-free genesis
    /// statement; imported chunks carry only that checked common context.
    pub fn with_resident_untrusted_advice(
        mut self,
        resident: ResidentAdviceCommitment,
        initial_advice_words: &[(u64, u64)],
        n_max: u32,
        backend: &'a impl ProvingBackend,
    ) -> Result<Self, ChunkingError> {
        self.check_genesis(n_max)?;
        let assembly = &mut self.assembly;
        assembly.prepare_backend(backend)?;
        let identity = resident.identity();
        let execution = assembly.advised_genesis(identity, n_max)?;
        let region = identity.region();
        let start = region.start_word();
        let end = start
            .checked_add(region.byte_length().div_ceil(8))
            .ok_or(BinaryJoltProverError::Advice(AdviceError::Replay))?;
        let rem_bits = (region.byte_length() % 8) * 8;
        let last_word_mask = if rem_bits == 0 {
            u64::MAX
        } else {
            (1_u64 << rem_bits) - 1
        };
        if initial_advice_words
            .windows(2)
            .any(|pair| pair[0].0 >= pair[1].0)
            || initial_advice_words.iter().any(|&(addr, word)| {
                addr < start
                    || addr >= end
                    || word == 0
                    || (addr + 1 == end && (word & !last_word_mask) != 0)
            })
        {
            return Err(BinaryJoltProverError::Advice(AdviceError::Replay).into());
        }
        let mut initial =
            Vec::with_capacity(initial_advice_words.len() + assembly.initial_ram.len());
        initial.extend_from_slice(initial_advice_words);
        initial.extend_from_slice(&assembly.initial_ram);
        if initial.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(BinaryJoltProverError::Advice(AdviceError::Replay).into());
        }
        assembly.initial_ram = initial;
        if let Some(caps) = self.cut.caps.as_mut() {
            for &(addr, _) in initial_advice_words {
                caps.seed_advice(addr)?;
            }
        }
        let source =
            CommittedAdvice::from_resident(resident).map_err(BinaryJoltProverError::from)?;
        self.cut.horizon = Some(n_max);
        assembly.advice = Some(ChunkAdvice {
            source: Some(source),
            replay: None,
            resident_genesis: true,
            execution,
        });
        Ok(self)
    }

    /// The selected immutable common context. Before First is emitted this is
    /// the Single context with the same canonical digest and caller cap.
    pub fn advised_execution(&self) -> Option<&CheckedAdvisedExecution> {
        self.assembly
            .advice
            .as_ref()
            .map(|advice| advice.execution.context().as_ref())
    }
}

impl<S: BitsCommitmentProver> EdgeContext<'_, '_, S> {
    pub(super) fn check_genesis_at(
        &self,
        log_K_ram: u8,
        terminal: bool,
    ) -> Result<Option<CheckedAdvisedExecution>, ChunkingError> {
        let Some(advice) = self.advice else {
            return Ok(None);
        };
        if terminal && advice.single_ram == log_K_ram {
            return Ok(None);
        }
        let checked = CheckedInputs::of_advised_genesis(
            self.preprocessing.verifier(),
            self.statement,
            self.log_T,
            log_K_ram,
        )?;
        let single = &advice.single;
        let parameters = self.parameter_set;
        let common = if terminal {
            CheckedAdvisedExecution::single(
                &checked,
                single.n_max(),
                parameters,
                single.identity().clone(),
            )
        } else {
            let row = self.registration.ok_or(ChunkingError::Dimension)?;
            CheckedAdvisedExecution::continuation(
                &checked,
                row,
                single.n_max(),
                parameters,
                single.identity().clone(),
            )
        }
        .map_err(BinaryJoltVerifierError::from)?;
        if common.digest() != single.digest() {
            return Err(BinaryJoltProverError::Advice(AdviceError::Replay).into());
        }
        Ok((!terminal).then_some(common))
    }
}

impl<S: BitsCommitmentProver> ChunkAssembler<'_, S> {
    fn advised_genesis(
        &self,
        identity: &AdviceIdentity,
        n_max: u32,
    ) -> Result<Arc<AdvisedChunks>, ChunkingError> {
        let floor = ram_minimum(self.configuration(), [self.public_words], [])?;
        let (single, single_ram) = first_passing(self.registration.as_ref(), floor, |x| {
            let checked = CheckedInputs::of_advised_genesis(
                self.preprocessing.verifier(),
                self.statement,
                self.log_T,
                x,
            )?;
            CheckedAdvisedExecution::single(
                &checked,
                n_max,
                S::transcript_parameter_set(self.parameters),
                identity.clone(),
            )
            .map(|single| (single, x))
            .map_err(BinaryJoltVerifierError::from)
            .map_err(ChunkingError::from)
        })?;
        Ok(Arc::new(AdvisedChunks {
            single: Arc::new(single),
            single_ram,
            continuation: OnceLock::new(),
        }))
    }

    pub(super) fn select_advised_continuation(
        &self,
        common: CheckedAdvisedExecution,
    ) -> Result<(), ChunkingError> {
        let advice = self.advice.as_ref().ok_or(ChunkingError::Dimension)?;
        advice
            .execution
            .continuation
            .set(Arc::new(common))
            .map_err(|_| ChunkingError::Dimension)
    }
}

#[cfg(feature = "test-utils")]
impl<S: BitsCommitmentProver> ChunkSealer<'_, S> {
    /// A reference sealer proves the chunks another pipeline builds, so it binds
    /// the advised context that pipeline's builder selects at chunk 0.
    #[must_use]
    pub fn sharing_advice_of(self, measured: &ChunkSealer<'_, S>) -> Self {
        self.sharing_advice_of_backend(measured)
    }
}

#[cfg(feature = "test-utils")]
impl<S: BitsCommitmentProver, B: ProvingBackend> ChunkSealer<'_, S, B> {
    /// Binds the advised context selected by another pipeline's builder, regardless of backend.
    #[must_use]
    pub fn sharing_advice_of_backend(
        mut self,
        measured: &ChunkSealer<'_, S, impl ProvingBackend>,
    ) -> Self {
        if let (Some(own), Some(theirs)) = (self.advice.as_mut(), measured.advice.as_ref()) {
            own.execution = Arc::clone(&theirs.execution);
        }
        self
    }
}
