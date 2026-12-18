import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured
import BinaryJoltQed.Piop.Integer.Defs.Phases
import BinaryJoltQed.Piop.Ledger.Defs
import Batteries.Tactic.OpenPrivate

/-!
# Erasing empty challenges in coverage registration

For a single reserved rank the verifier can omit the membership point and draw the
gather coefficients immediately. Both interpreters preserve the continuation, including
the unused tape and the duplex state. The two derived claims still have coefficients.
-/

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript

variable {ε α : Type} {O : OracleBundle}

/-- An empty vector before any continuation consumes no tape and changes neither the
duplex nor its record of previous draws.
`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::squeeze` -/
theorem erase_empty_vector (k : Vector F128 0 → FS ε α) (tape : List F128)
    (state : Duplex) (acc : Array F128) :
    (drawF 0 >>= k).runReplay tape = (k #v[]).runReplay tape ∧
    (drawF 0 >>= k).runDuplexFrom state acc = (k #v[]).runDuplexFrom state acc := by
  constructor
  · rfl
  · change (k (decodeFields ByteArray.empty 0)).runDuplexFrom state
      (acc ++ (decodeFields ByteArray.empty 0).toArray) = _
    have empty : decodeFields ByteArray.empty 0 = #v[] := by
      ext i hi
      omega
    rw [empty]
    simp

/-- The only possible membership point has no coordinates, whether the rank is live or idle.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records` -/
theorem singleton_dimension (view : BridgeView O)
    (one : view.registration.placement.ranks = 1) : view.logRecords = 0 := by
  rw [view.registration.placement.height, one]
  decide

private theorem empty_points {n : ℕ} (zero : n = 0) (point : Fin n → F128) :
    drawRoundPoint n = pure point ∧ drawScalars n = pure point ∧ List.ofFn point = [] := by
  subst n
  have eq : point = Fin.elim0 := funext fun i => i.elim0
  subst point
  exact ⟨rfl, rfl, rfl⟩

/-- At zero difficulty Lean checks the decoded nonce option. It rejects `some nonce`
and leaves the duplex unchanged for `none`. Rust reads no nonce bytes here.
Any extra word remains in the stream for the next read.
`crates/binary-jolt-verifier/src/grinding/vector/stream.rs::Reading::phase`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce` -/
theorem singleton_nonce (nonce : UInt64) (state : Duplex) :
    phaseNonce 0 (some nonce) = .fail (.wire .proofShape) ∧
    (phaseNonce 0 none).runDuplex state = .ok ((), state, #[]) := by
  exact ⟨rfl, rfl⟩

/-- At dimension zero the only transcript operations are the scalar draws for the
endpoints, Advice and Imm. In particular the verifier absorbs neither derived value.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::draw_membership`,
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
theorem singleton_duplex (view : BridgeView O) (zero : view.logRecords = 0)
    (values : Fin view.registration.endpointCount → F128)
    (point : Fin view.logRecords → F128) (state : Duplex) (acc : Array F128) :
    (runCoverage view values none).runDuplexFrom state acc =
      (do
        let c ← drawRoundPoint (view.registration.endpointCount + 2)
        pure (CoverageOutput.mk point c (gatherValue view.registration view.live point c values))
        ).runDuplexFrom state acc ∧
    (replayCoverage view values none).runDuplexFrom state acc =
      (do
        let c ← drawScalars (view.registration.endpointCount + 2)
        pure (CoverageOutput.mk point c (gatherValue view.registration view.live point c values))
        ).runDuplexFrom state acc := by
  obtain ⟨rounds, scalars, _⟩ := empty_points zero point
  have phase : phaseNonce view.logRecords none = checkGrind 0 none := by rw [zero]; rfl
  have check : checkPhase view.logRecords none = checkGrind 0 none := by rw [zero]; rfl
  rw [runCoverage, replayCoverage, phase, check, rounds, scalars]
  exact ⟨rfl, rfl⟩

open private replay_vector from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured

private theorem replay_rounds {n : ℕ} (v : Fin n → F128) (tail : List F128) :
    (drawRoundPoint n).runReplay (List.ofFn v ++ tail) = .ok (v, tail) := by
  induction n with
  | zero =>
    rw [(empty_points rfl v).1]
    rfl
  | succ n ih =>
    rw [drawRoundPoint, List.ofFn_succ, List.cons_append, FS.runReplay_bind]
    change (drawRoundPoint n >>= fun rest =>
      pure (Fin.cons (α := fun _ : Fin (n+1) => F128) (v 0) rest)).runReplay
        (List.ofFn (Fin.tail v) ++ tail) = _
    rw [FS.runReplay_bind, ih]
    change Except.ok (Fin.cons (α := fun _ : Fin (n+1) => F128) (v 0) (Fin.tail v), tail) = _
    rw [Fin.cons_self_tail]

/-- Every interactive challenge at a singleton reservation replays with the same gathers
and untouched suffix. Even with no endpoints the gather consumes two coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem singleton_replay (view : BridgeView O) (zero : view.logRecords = 0)
    (values : Fin view.registration.endpointCount → F128) (data : O.Data)
    (point : Fin view.logRecords → F128) (c : Fin (view.registration.endpointCount + 2) → F128)
    (tail : List F128) :
    let output := CoverageOutput.mk point c (gatherValue view.registration view.live point c values)
    let tape := List.ofFn c ++ tail
    List.ofFn point = [] ∧ tape.length = view.registration.endpointCount + 2 + tail.length ∧
    (runCoverage view values none).runReplay tape = .ok (output, tail) ∧
    (replayCoverage view values none).runReplay tape = .ok (output, tail) ∧
    (coverageProtocol view values).eval data (coverageTranscript output) = ([], output, data) := by
  obtain ⟨rounds, scalars, empty⟩ := empty_points zero point
  have phase : (phaseNonce view.logRecords none).runReplay (List.ofFn c ++ tail) =
      .ok ((), List.ofFn c ++ tail) := by
    conv_lhs => arg 1; rw [zero]
    rfl
  have check : (checkPhase view.logRecords none).runReplay (List.ofFn c ++ tail) =
      .ok ((), List.ofFn c ++ tail) := by
    conv_lhs => arg 1; rw [zero]
    rfl
  refine ⟨empty, by rw [List.length_append, List.length_ofFn], ?_, ?_, rfl⟩
  · simp only [runCoverage, FS.runReplay_bind, phase, rounds, pure, FS.runReplay, replay_rounds]
  · simp only [replayCoverage, FS.runReplay_bind, check, scalars, pure, FS.runReplay, replay_vector]

/-- Without an M reservation the verifier requires an empty list of native endpoints
and checks that the other counts sum to the advice value. Neither check uses the
transcript. Lean's `.check` labels abstract Rust's `StageClaimSumcheckFailed` errors
for `bitz.bridge` and `router.cycles`. The router wraps the latter in a batch error.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/mod.rs::failure`,
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::check_advice_coverage`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem unreserved_checks {sources reads : ℕ} (input : RecordPreparationInput sources reads)
    (endpoints : ℕ) :
    runEmptyCoverage endpoints =
      (if endpoints = 0 then pure () else failWith (.check "native endpoints require a live M table")) ∧
    runEmptyPreparation input =
      (if input.otherCounts = input.advice then pure () else failWith (.check "advice coverage")) := by
  simp [runEmptyCoverage, runEmptyPreparation]

open Ledger in
/-- The gather is the only charged phase for one reserved rank.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::membership_groups` -/
theorem singleton_phases (plan : BridgePlan) (zero : plan.logRecords = 0) :
    coveragePhases plan = [⟨bridgeId .gather, "bridge.gather", .binary 1⟩] := by
  simp [coveragePhases, zero, drawPhases, bridgeId, groupDraw, binaryDraw,
    group, GroupKind.len, phaseLoss, relationBit, GroupKind.loss]

end BinaryJoltQed.Piop.Integer.Bridge
