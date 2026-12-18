//! Move-only registration state machine coordinating Xbigint with shared T/K ticks and
//! standalone execution.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::bitz::bigint::BigintPlacement;
use binary_jolt_verifier::bitz::bridge::bigint::{
    class_draws, log_class_records, registration_phase, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::leaves::BigintNativeEndpoint;
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;
use jolt_transcript::Transcript;

use super::BigintScheduleError;
use crate::device::DeviceTable;

static NEXT_TOKEN_ID: AtomicU64 = AtomicU64::new(1);

/// Pre-bound execution route established before issuing any `CursorToken`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationRoute {
    /// Shared BitZ/Keccak ticks: K6 split -> X (or empty skip) -> K7 RAM -> Outer.
    SharedKeccak { has_bigint: bool },
    /// Standalone Keccak after X front: X (or empty skip) -> standalone K -> Outer.
    StandaloneKeccak { has_bigint: bool },
    /// No Keccak present: X (or empty skip) -> Outer.
    BigintOnly { has_bigint: bool },
}

impl RegistrationRoute {
    pub fn has_bigint(self) -> bool {
        match self {
            Self::SharedKeccak { has_bigint }
            | Self::StandaloneKeccak { has_bigint }
            | Self::BigintOnly { has_bigint } => has_bigint,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationPhase {
    AfterArithmeticNormalize,
    AfterKeccakSplit,
    AfterBigintRegistration,
    AfterKeccakRamRegistration,
    ReadyForOuter,
}

/// Cursor delta reported by a Keccak handoff callback (K6, K7, or standalone K).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeccakCursorAdvance {
    pub vector_draws: usize,
    pub proof_fields: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakSplitReceipt {
    pub proof: ProofScope,
    pub cut: u64,
    pub generation: u64,
    pub split_digest: [u8; 32],
    pub proof_range: Range<usize>,
    pub vector_draws: usize,
    pub poisoned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassDrawRange {
    pub ordinal: usize,
    pub start: usize,
    pub len: usize,
}

impl ClassDrawRange {
    pub fn range(self) -> Range<usize> {
        self.start..self.start + self.len
    }
}

pub struct BigintRegistrationReceipt {
    pub proof: ProofScope,
    pub registered: RegisteredBigint,
    pub vector_start: usize,
    pub draw_ranges: Vec<ClassDrawRange>,
    pub proof_range: Range<usize>,
    pub generation: u64,
}

/// Single-owner derivation of per-class registration vector ranges and
/// membership field count for an admitted `BigintPlacement`, delegating
/// class draw lengths and field counts directly to verifier-owned helpers.
pub(crate) fn expected_draw_ranges(
    placement: &BigintPlacement,
    start: usize,
) -> Result<(Vec<ClassDrawRange>, usize, usize), BigintScheduleError> {
    let mut cursor = start;
    let mut draw_ranges = Vec::with_capacity(placement.classes().len());
    let mut membership_fields = 0usize;
    for class in placement.classes() {
        let len = log_class_records(class);
        draw_ranges.push(ClassDrawRange {
            ordinal: class.ordinal(),
            start: cursor,
            len,
        });
        cursor = cursor
            .checked_add(len)
            .ok_or(BigintScheduleError::Shape("bigint draw cursor overflow"))?;
        let (fields, _) = class_draws(class.ordinal(), class.ports().is_some())
            .map_err(|_| BigintScheduleError::Shape("unknown bigint class ordinal"))?;
        membership_fields =
            membership_fields
                .checked_add(fields)
                .ok_or(BigintScheduleError::Shape(
                    "bigint membership field count overflow",
                ))?;
    }
    if cursor.saturating_sub(start) != registration_phase(placement).elements() {
        return Err(BigintScheduleError::Shape(
            "bigint registration phase mismatch",
        ));
    }
    Ok((draw_ranges, cursor, membership_fields))
}

/// Move-only sole-writer token carried across K6 -> X -> K7 -> Outer (shared) or
/// X -> K -> Outer (standalone). Never implements `Clone` or `Copy`.
#[derive(Debug)]
pub struct CursorToken {
    token_id: u64,
    proof: ProofScope,
    cut: u64,
    generation: u64,
    route: RegistrationRoute,
    phase: RegistrationPhase,
    duplex: EndState,
    vector_cursor: usize,
    proof_offset: usize,
    keccak_split: Option<KeccakSplitReceipt>,
    skipped_empty: bool,
    fault: Option<DeviceTable<u32>>,
}

impl CursorToken {
    pub fn token_id(&self) -> u64 {
        self.token_id
    }

    pub fn proof(&self) -> ProofScope {
        self.proof
    }

    pub fn cut(&self) -> u64 {
        self.cut
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn route(&self) -> RegistrationRoute {
        self.route
    }

    pub fn phase(&self) -> RegistrationPhase {
        self.phase
    }

    pub fn duplex(&self) -> &EndState {
        &self.duplex
    }

    pub fn vector_cursor(&self) -> usize {
        self.vector_cursor
    }

    pub fn proof_offset(&self) -> usize {
        self.proof_offset
    }

    pub fn keccak_split(&self) -> Option<&KeccakSplitReceipt> {
        self.keccak_split.as_ref()
    }

    pub fn skipped_empty(&self) -> bool {
        self.skipped_empty
    }

    fn check_fault(&self) -> Result<(), BigintScheduleError> {
        let Some(fault) = &self.fault else {
            return Ok(());
        };
        let words = fault.to_host()?;
        if words.first().copied().unwrap_or(0) != 0 {
            return Err(BigintScheduleError::DeviceFault);
        }
        Ok(())
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn duplicate_for_negative_test(&self) -> Self {
        Self {
            token_id: self.token_id,
            proof: self.proof,
            cut: self.cut,
            generation: self.generation,
            route: self.route,
            phase: self.phase,
            duplex: self.duplex.clone(),
            vector_cursor: self.vector_cursor,
            proof_offset: self.proof_offset,
            keccak_split: self.keccak_split.clone(),
            skipped_empty: self.skipped_empty,
            fault: self.fault.clone(),
        }
    }
}

/// Per-generation gate enforcing single consumption, pre-bound route, pre-bound placement
/// and complete endpoint inventory (including `Omega` weights), exact scope/generation match,
/// duplex continuity, and K6/X/K7 order.
#[derive(Debug)]
pub struct RegistrationGate {
    proof: ProofScope,
    cut: u64,
    generation: u64,
    route: RegistrationRoute,
    expected_placement: Option<BigintPlacement>,
    expected_endpoints: Vec<BigintNativeEndpoint>,
    consumed: BTreeSet<u64>,
    active_token: Option<u64>,
}

impl RegistrationGate {
    /// Binds the expected route, bigint placement, and native endpoint inventory upfront
    /// before any `CursorToken` can be issued.
    pub fn new(
        proof: ProofScope,
        cut: u64,
        generation: u64,
        route: RegistrationRoute,
        expected_placement: Option<&BigintPlacement>,
        expected_endpoints: &[BigintNativeEndpoint],
    ) -> Result<Self, BigintScheduleError> {
        let non_empty = expected_placement.is_some_and(|p| !p.classes().is_empty());
        if route.has_bigint() != non_empty {
            return Err(BigintScheduleError::Shape(
                "registration route disagrees with bigint placement occupancy",
            ));
        }
        if let Some(placement) = expected_placement.filter(|p| !p.classes().is_empty()) {
            validate_endpoints(placement, expected_endpoints)?;
        } else if !expected_endpoints.is_empty() {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "endpoints supplied for configured-empty bigint placement",
            });
        }
        Ok(Self {
            proof,
            cut,
            generation,
            route,
            expected_placement: expected_placement.cloned(),
            expected_endpoints: expected_endpoints.to_vec(),
            consumed: BTreeSet::new(),
            active_token: None,
        })
    }

    pub fn route(&self) -> RegistrationRoute {
        self.route
    }

    pub fn issue_after_normalize(
        &mut self,
        transcript: &BinaryJoltTranscript,
        vector_cursor: usize,
        proof_offset: usize,
        fault: Option<DeviceTable<u32>>,
    ) -> Result<CursorToken, BigintScheduleError> {
        if self.active_token.is_some() || !self.consumed.is_empty() {
            return Err(BigintScheduleError::DuplicateToken {
                token_id: self.active_token.unwrap_or(0),
            });
        }
        if let Some(fault) = &fault {
            let words = fault.to_host()?;
            if words.first().copied().unwrap_or(0) != 0 {
                return Err(BigintScheduleError::DeviceFault);
            }
        }
        let duplex = capture_duplex(transcript, "after_arithmetic_normalize")?;
        let token_id = NEXT_TOKEN_ID.fetch_add(1, Ordering::Relaxed);
        self.active_token = Some(token_id);
        Ok(CursorToken {
            token_id,
            proof: self.proof,
            cut: self.cut,
            generation: self.generation,
            route: self.route,
            phase: RegistrationPhase::AfterArithmeticNormalize,
            duplex,
            vector_cursor,
            proof_offset,
            keccak_split: None,
            skipped_empty: false,
            fault,
        })
    }

    /// Mints a single-use `AfterKeccakSplit` token on a `SharedKeccak` route once
    /// the K6 split proof fields and vector draws have been observed and absorbed
    /// by the shared Keccak chain before X registration.
    pub fn issue_after_observed_keccak_split(
        &mut self,
        transcript: &BinaryJoltTranscript,
        vector_cursor: usize,
        split: KeccakSplitReceipt,
        fault: Option<DeviceTable<u32>>,
    ) -> Result<CursorToken, BigintScheduleError> {
        if !matches!(self.route, RegistrationRoute::SharedKeccak { .. }) {
            return Err(BigintScheduleError::InvalidTransition {
                from: RegistrationPhase::AfterArithmeticNormalize,
                to: RegistrationPhase::AfterKeccakSplit,
            });
        }
        if self.active_token.is_some() || !self.consumed.is_empty() {
            return Err(BigintScheduleError::DuplicateToken {
                token_id: self.active_token.unwrap_or(0),
            });
        }
        if split.poisoned {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "keccak split receipt is poisoned",
            });
        }
        if split.proof != self.proof || split.cut != self.cut || split.generation != self.generation
        {
            return Err(BigintScheduleError::GenerationMismatch);
        }
        if let Some(fault) = &fault {
            let words = fault.to_host()?;
            if words.first().copied().unwrap_or(0) != 0 {
                return Err(BigintScheduleError::DeviceFault);
            }
        }
        let duplex = capture_duplex(transcript, "issue_after_observed_keccak_split")?;
        let token_id = NEXT_TOKEN_ID.fetch_add(1, Ordering::Relaxed);
        self.active_token = Some(token_id);
        let proof_offset = split.proof_range.end;
        Ok(CursorToken {
            token_id,
            proof: self.proof,
            cut: self.cut,
            generation: self.generation,
            route: self.route,
            phase: RegistrationPhase::AfterKeccakSplit,
            duplex,
            vector_cursor,
            proof_offset,
            keccak_split: Some(split),
            skipped_empty: false,
            fault,
        })
    }

    fn consume_and_check(
        &mut self,
        token: &CursorToken,
        transcript: &BinaryJoltTranscript,
        site: &'static str,
    ) -> Result<(), BigintScheduleError> {
        if token.proof != self.proof
            || token.cut != self.cut
            || token.generation != self.generation
            || token.route != self.route
        {
            return Err(BigintScheduleError::GenerationMismatch);
        }
        if self.consumed.contains(&token.token_id) || self.active_token != Some(token.token_id) {
            return Err(BigintScheduleError::DuplicateToken {
                token_id: token.token_id,
            });
        }
        token.check_fault()?;
        let current = capture_duplex(transcript, site)?;
        if current != token.duplex {
            return Err(BigintScheduleError::StaleCursor { site });
        }
        let _ = self.consumed.insert(token.token_id);
        self.active_token = None;
        Ok(())
    }

    fn mint(
        &mut self,
        mut next: CursorToken,
        phase: RegistrationPhase,
        transcript: &BinaryJoltTranscript,
        site: &'static str,
    ) -> Result<CursorToken, BigintScheduleError> {
        let duplex = capture_duplex(transcript, site)?;
        let token_id = NEXT_TOKEN_ID.fetch_add(1, Ordering::Relaxed);
        self.active_token = Some(token_id);
        next.token_id = token_id;
        next.phase = phase;
        next.duplex = duplex;
        Ok(next)
    }

    /// K tail node 6: absorbs the Keccak split values into `transcript`
    /// (`verifier/src/stages/link/keccak.rs:329-331`), enforces a strictly contiguous
    /// proof range, and advances both proof and vector cursors before X registration.
    pub fn accept_keccak_split(
        &mut self,
        mut token: CursorToken,
        split: KeccakSplitReceipt,
        split_values: &[F128],
        transcript: &mut BinaryJoltTranscript,
    ) -> Result<CursorToken, BigintScheduleError> {
        if !matches!(self.route, RegistrationRoute::SharedKeccak { .. })
            || token.phase != RegistrationPhase::AfterArithmeticNormalize
        {
            return Err(BigintScheduleError::InvalidTransition {
                from: token.phase,
                to: RegistrationPhase::AfterKeccakSplit,
            });
        }
        if split.poisoned {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "keccak split receipt is poisoned",
            });
        }
        if split.proof != self.proof || split.cut != self.cut || split.generation != self.generation
        {
            return Err(BigintScheduleError::GenerationMismatch);
        }
        // Contiguous proof range and checked vector cursor: validate both
        // before consuming the token or mutating transcript state.
        let expected_end = token
            .proof_offset
            .checked_add(split_values.len())
            .ok_or(BigintScheduleError::Shape("K6 split proof range overflow"))?;
        if split.proof_range.start != token.proof_offset || split.proof_range.end != expected_end {
            return Err(BigintScheduleError::Shape(
                "non-contiguous K6 split proof range",
            ));
        }
        let next_vector_cursor = token
            .vector_cursor
            .checked_add(split.vector_draws)
            .ok_or(BigintScheduleError::Shape("vector cursor overflow"))?;
        self.consume_and_check(&token, transcript, "accept_keccak_split")?;
        for value in split_values {
            transcript.append(value);
        }
        token.proof_offset = expected_end;
        token.vector_cursor = next_vector_cursor;
        token.keccak_split = Some(split);
        token.skipped_empty = false;
        self.mint(
            token,
            RegistrationPhase::AfterKeccakSplit,
            transcript,
            "accept_keccak_split",
        )
    }

    /// X `BigintRegistration` node: requires `AfterKeccakSplit` on `SharedKeccak` routes
    /// and `AfterArithmeticNormalize` on non-shared routes. Verifies placement and endpoints
    /// match the pre-bound inventory before drawing.
    pub fn register_bigint(
        &mut self,
        mut token: CursorToken,
        placement: &BigintPlacement,
        endpoints: &[BigintNativeEndpoint],
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut impl VectorChallenges<BinaryJoltTranscript>,
    ) -> Result<(CursorToken, BigintRegistrationReceipt), BigintScheduleError> {
        let expected_phase = match self.route {
            RegistrationRoute::SharedKeccak { .. } => RegistrationPhase::AfterKeccakSplit,
            RegistrationRoute::StandaloneKeccak { .. } | RegistrationRoute::BigintOnly { .. } => {
                RegistrationPhase::AfterArithmeticNormalize
            }
        };
        if token.phase != expected_phase {
            return Err(BigintScheduleError::InvalidTransition {
                from: token.phase,
                to: RegistrationPhase::AfterBigintRegistration,
            });
        }
        if placement.classes().is_empty() || !self.route.has_bigint() {
            return Err(BigintScheduleError::EmptyPlacementRegistration);
        }
        if self.expected_placement.as_ref() != Some(placement) {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "bigint placement disagrees with pre-bound registration gate",
            });
        }
        validate_endpoints(placement, endpoints)?;
        if endpoints != self.expected_endpoints.as_slice() {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "bigint endpoints disagree with pre-bound inventory",
            });
        }
        let vector_start = token.vector_cursor;
        let (draw_ranges, cursor, membership_fields) =
            expected_draw_ranges(placement, vector_start)?;
        let proof_start = token.proof_offset;
        let proof_end = proof_start
            .checked_add(membership_fields)
            .ok_or(BigintScheduleError::Shape("bigint proof offset overflow"))?;
        self.consume_and_check(&token, transcript, "register_bigint")?;

        let registered = RegisteredBigint::register(placement, endpoints, (transcript, vectors))?;
        let proof = token.proof;
        let generation = token.generation;
        token.vector_cursor = cursor;
        token.proof_offset = proof_end;
        token.skipped_empty = false;
        let next = self.mint(
            token,
            RegistrationPhase::AfterBigintRegistration,
            transcript,
            "register_bigint",
        )?;
        Ok((
            next,
            BigintRegistrationReceipt {
                proof,
                registered,
                vector_start,
                draw_ranges,
                proof_range: proof_start..proof_end,
                generation,
            },
        ))
    }

    /// Direct handoff for configured-empty X: never touches the transcript or vector cursor.
    pub fn skip_empty_bigint(
        &mut self,
        mut token: CursorToken,
        placement: Option<&BigintPlacement>,
        transcript: &BinaryJoltTranscript,
    ) -> Result<CursorToken, BigintScheduleError> {
        let expected_phase = match self.route {
            RegistrationRoute::SharedKeccak { .. } => RegistrationPhase::AfterKeccakSplit,
            RegistrationRoute::StandaloneKeccak { .. } | RegistrationRoute::BigintOnly { .. } => {
                RegistrationPhase::AfterArithmeticNormalize
            }
        };
        if token.phase != expected_phase {
            return Err(BigintScheduleError::InvalidTransition {
                from: token.phase,
                to: RegistrationPhase::AfterBigintRegistration,
            });
        }
        if self.route.has_bigint() || placement.is_some_and(|p| !p.classes().is_empty()) {
            return Err(BigintScheduleError::NonEmptyPlacementSkip);
        }
        self.consume_and_check(&token, transcript, "skip_empty_bigint")?;
        token.skipped_empty = true;
        self.mint(
            token,
            RegistrationPhase::AfterBigintRegistration,
            transcript,
            "skip_empty_bigint",
        )
    }

    /// Shared-ticks K node 7 (`RegisterRam`): requires `SharedKeccak` route, pending K6 split,
    /// and completed X (or empty skip). Advances vector and proof cursors from callback.
    pub fn hand_off_to_keccak_ram<R>(
        &mut self,
        mut token: CursorToken,
        expected_split: &KeccakSplitReceipt,
        transcript: &mut BinaryJoltTranscript,
        register_k: impl FnOnce(
            &mut BinaryJoltTranscript,
        ) -> Result<(R, KeccakCursorAdvance), BigintScheduleError>,
    ) -> Result<(CursorToken, R), BigintScheduleError> {
        if !matches!(self.route, RegistrationRoute::SharedKeccak { .. })
            || token.phase != RegistrationPhase::AfterBigintRegistration
        {
            return Err(BigintScheduleError::InvalidTransition {
                from: token.phase,
                to: RegistrationPhase::AfterKeccakRamRegistration,
            });
        }
        let Some(recorded) = token.keccak_split.as_ref() else {
            return Err(BigintScheduleError::MissingKeccakSplit);
        };
        if recorded != expected_split || expected_split.poisoned {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "keccak split receipt does not match K6 handoff",
            });
        }
        self.consume_and_check(&token, transcript, "hand_off_to_keccak_ram")?;
        let (out, advance) = register_k(transcript)?;
        token.vector_cursor = token
            .vector_cursor
            .checked_add(advance.vector_draws)
            .ok_or(BigintScheduleError::Shape("vector cursor overflow"))?;
        token.proof_offset = token
            .proof_offset
            .checked_add(advance.proof_fields)
            .ok_or(BigintScheduleError::Shape("proof offset overflow"))?;
        let next = self.mint(
            token,
            RegistrationPhase::AfterKeccakRamRegistration,
            transcript,
            "hand_off_to_keccak_ram",
        )?;
        Ok((next, out))
    }

    /// Standalone K path (no shared ticks): requires `StandaloneKeccak` route and advances
    /// vector and proof cursors from the callback.
    pub fn run_standalone_keccak<R>(
        &mut self,
        mut token: CursorToken,
        transcript: &mut BinaryJoltTranscript,
        register_k: impl FnOnce(
            &mut BinaryJoltTranscript,
        ) -> Result<(R, KeccakCursorAdvance), BigintScheduleError>,
    ) -> Result<(CursorToken, R), BigintScheduleError> {
        if !matches!(self.route, RegistrationRoute::StandaloneKeccak { .. })
            || token.phase != RegistrationPhase::AfterBigintRegistration
            || token.keccak_split.is_some()
        {
            return Err(BigintScheduleError::InvalidTransition {
                from: token.phase,
                to: RegistrationPhase::AfterKeccakRamRegistration,
            });
        }
        self.consume_and_check(&token, transcript, "run_standalone_keccak")?;
        let (out, advance) = register_k(transcript)?;
        token.vector_cursor = token
            .vector_cursor
            .checked_add(advance.vector_draws)
            .ok_or(BigintScheduleError::Shape("vector cursor overflow"))?;
        token.proof_offset = token
            .proof_offset
            .checked_add(advance.proof_fields)
            .ok_or(BigintScheduleError::Shape("proof offset overflow"))?;
        let next = self.mint(
            token,
            RegistrationPhase::AfterKeccakRamRegistration,
            transcript,
            "run_standalone_keccak",
        )?;
        Ok((next, out))
    }

    /// Transitions to Outer only when every required stage of the pre-bound route completed.
    pub fn enter_outer(
        &mut self,
        token: CursorToken,
        transcript: &BinaryJoltTranscript,
    ) -> Result<CursorToken, BigintScheduleError> {
        let required_phase = match self.route {
            RegistrationRoute::BigintOnly { .. } => RegistrationPhase::AfterBigintRegistration,
            RegistrationRoute::SharedKeccak { .. } | RegistrationRoute::StandaloneKeccak { .. } => {
                RegistrationPhase::AfterKeccakRamRegistration
            }
        };
        if token.phase != required_phase {
            return Err(BigintScheduleError::InvalidTransition {
                from: token.phase,
                to: RegistrationPhase::ReadyForOuter,
            });
        }
        self.consume_and_check(&token, transcript, "enter_outer")?;
        self.mint(
            token,
            RegistrationPhase::ReadyForOuter,
            transcript,
            "enter_outer",
        )
    }
}

fn capture_duplex(
    transcript: &BinaryJoltTranscript,
    site: &'static str,
) -> Result<EndState, BigintScheduleError> {
    EndState::capture(transcript).map_err(|_| BigintScheduleError::StaleCursor { site })
}

fn validate_endpoints(
    placement: &BigintPlacement,
    endpoints: &[BigintNativeEndpoint],
) -> Result<(), BigintScheduleError> {
    if endpoints.is_empty() {
        return Err(BigintScheduleError::PoisonedEndpoint {
            reason: "nonempty bigint placement requires native arithmetic endpoints",
        });
    }
    let valid_ordinals: BTreeSet<usize> = placement
        .classes()
        .iter()
        .map(|class| class.ordinal())
        .collect();
    let mut covered_pre = BTreeSet::new();
    let mut covered_post = BTreeSet::new();
    for endpoint in endpoints {
        if !valid_ordinals.contains(&endpoint.ordinal) {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "endpoint ordinal not present in placement",
            });
        }
        if endpoint.weights.is_empty() {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "native bigint endpoint carries empty weights",
            });
        }
        match endpoint.source {
            SourceId::RamPre => {
                let _ = covered_pre.insert(endpoint.ordinal);
            }
            SourceId::RamPost => {
                let _ = covered_post.insert(endpoint.ordinal);
            }
            _ => {
                return Err(BigintScheduleError::PoisonedEndpoint {
                    reason: "native bigint endpoint must target RAM source",
                });
            }
        }
    }
    if covered_pre != valid_ordinals || covered_post != valid_ordinals {
        return Err(BigintScheduleError::PoisonedEndpoint {
            reason: "every placed bigint class must supply RamPre and RamPost endpoints",
        });
    }
    Ok(())
}
