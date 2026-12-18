import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Integer.ExecutionStatements
import BinaryJoltQed.Piop.Integer.Proofs.HostedReplay
import BinaryJoltQed.Piop.Integer.Proofs.Phases
import BinaryJoltQed.Piop.Integer.Proofs.Single
import BinaryJoltQed.Piop.Integer.Proofs.Stage

/-!
# Proofs for refinement from the executable proof

## Main definitions

The propositions are in `Piop/Integer/ExecutionStatements.lean`.

## Main results

* `executable_front_refines`: `ExecutableFrontRefines`.
* `executable_field_refines`: `ExecutableFieldRefines`.
* `executable_host_refines`: `ExecutableHostRefines`.
* `executable_prefix_refines`: `ExecutablePrefixRefines`.
* `executable_coverage_refines`: `ExecutableCoverageRefines`.
* `executable_closing_refines`: `ExecutableClosingRefines`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Bridge Verifier Verifier.Transcript Verifier.Stages.Arithmetic
open Verifier.Stages (runReplay_bind_ok)

/-- An accepting implementation records its actual moves and replays the specified program. -/
private theorem Implements.accepted {α : Type} {actual expected : FS ReplayFailure α}
    (instructions : Implements actual expected) {stream unused : List F128} {result : α}
    (accepted : actual.runReplay stream = .ok (result, unused)) :
    ∃ actions, FieldTrace actual actions result ∧ stream = fieldAnswers actions ++ unused ∧
      expected.runReplay stream = .ok (result, unused) := by
  induction instructions generalizing stream with
  | reject => cases accepted
  | done =>
    simp only [FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at accepted
    obtain ⟨rfl, rfl⟩ := accepted
    exact ⟨[], .done _, rfl, rfl⟩
  | absorb _ ih =>
    rw [FS.runReplay] at accepted
    obtain ⟨actions, trace, draws, replay⟩ := ih accepted
    exact ⟨_ :: actions, .absorb trace, draws, replay⟩
  | grind _ ih =>
    rw [FS.runReplay] at accepted
    split at accepted <;> [rename_i shape; cases accepted]
    obtain ⟨actions, trace, draws, replay⟩ := ih accepted
    exact ⟨_ :: actions, .grind shape trace, draws, by rwa [FS.runReplay, ite_eq_left shape]⟩
  | work _ ih =>
    rw [FS.runReplay] at accepted
    split at accepted <;> [rename_i shape; cases accepted]
    obtain ⟨actions, trace, draws, replay⟩ := ih accepted
    exact ⟨_ :: actions, .grind shape trace, draws, replay⟩
  | @draw count actual expected _ ih =>
    rw [FS.runReplay] at accepted
    split at accepted <;> [rename_i fits; cases accepted]
    dsimp only at accepted
    split at accepted <;> [rename_i length; cases accepted]
    let values : Vector F128 count := ⟨(stream.take count).toArray, by simp [length]⟩
    obtain ⟨actions, trace, draws, replay⟩ := ih values accepted
    refine ⟨_, .draw values fits trace, ?_, ?_⟩
    · change stream = (values.toList ++ fieldAnswers actions) ++ unused
      rw [List.append_assoc, ← draws]
      simp [values]
    · simp only [FS.runReplay, ite_eq_left fits, dite_eq_left length]
      exact replay

/-- Dropping whole field elements commutes with decoding, even with a short final block. -/
private theorem fieldStream_drop (bytes : List (Fin 256)) (count : ℕ) :
    fieldStream (bytes.drop (16 * count)) = (fieldStream bytes).drop count := by
  apply List.ext_getElem
  · simp only [fieldStream, List.length_map, List.length_range, List.length_drop]
    omega
  · intro index _ _
    simp [fieldStream, Nat.mul_add]

/-- The modular rounds squeeze only the wide challenges.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
private theorem modularAnswers {count : ℕ} (prime : ℕ)
    (messages : Fin count → Word × Word) (nonces : Fin count → Option UInt64)
    (draws : Fin count → WideDraw) :
    byteAnswers (modularActions prime messages nonces draws) =
      encodeWideDraws (List.ofFn draws) := by
  unfold modularActions
  simp only [byteAnswers, encodeWideDraws, List.flatMap_assoc, List.ofFn_eq_map,
    List.flatMap_map, List.flatMap_cons, List.flatMap_nil,
    List.nil_append, List.append_nil]

/-- Projecting the byte actions recovers the raw draws and all four wide vectors in order.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
private theorem byteActions_answers (stage : IntegerStage) (schedule : PrimeSchedule)
    (decoded : DecodedFront stage) (result : FrontReplay stage.plan.system) :
    byteAnswers (stage.byteActions schedule decoded result) =
      encodeRawDraws result.primeDraws ++ encodeWideDraws result.draws.toList := by
  have append (xs ys : List IntegerAction) :
      byteAnswers (xs ++ ys) = byteAnswers xs ++ byteAnswers ys := List.flatMap_append
  have joint : byteAnswers (if stage.plan.system.jointDrawCount = 0 then [] else
      [.bytes (encodeWideDraws (List.ofFn result.draws.joint))]) =
      encodeWideDraws (List.ofFn result.draws.joint) := by
    split
    · rename_i empty
      rw [List.eq_nil_of_length_eq_zero (by simpa using empty :
        (List.ofFn result.draws.joint).length = 0)]
      rfl
    · simp [byteAnswers]
  simp only [IntegerStage.byteActions, append, modularAnswers, joint]
  split <;> simp only [byteAnswers, List.flatMap_map, encodeRawDraws, encodeWideDraws,
    FrontDraws.toList, List.append_assoc, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
    List.nil_append, List.append_nil]

/-- An accepted byte replay splits at the cursor passed to its continuation. -/
private theorem replay_bind_ok {α β : Type} {first : Replay α} {next : α → Replay β}
    {stream unused : List (Fin 256)} {result : β}
    (accepted : (first >>= next).run stream = .ok (result, unused)) :
    ∃ value rest, first.run stream = .ok (value, rest) ∧
      (next value).run rest = .ok (result, unused) := by
  rw [StateT.run_bind] at accepted
  cases step : first.run stream with
  | error => rw [step] at accepted; cases accepted
  | ok pair =>
    rw [step] at accepted
    exact ⟨pair.1, pair.2, rfl, accepted⟩

/-- Every wide vector advances the replay cursor by forty bytes per coordinate. -/
private theorem wideVector_suffix {count : ℕ} {stream unused : List (Fin 256)}
    {values : Fin count → WideDraw}
    (accepted : (squeezeWideVector count).run stream = .ok (values, unused)) :
    unused = stream.drop (40 * count) := by
  induction count generalizing stream with
  | zero => cases accepted; rfl
  | succ count ih =>
    rw [squeezeWideVector] at accepted
    obtain ⟨first, rest, draw, accepted⟩ := replay_bind_ok accepted
    obtain ⟨tail, last, draws, returned⟩ := replay_bind_ok accepted
    have step : rest = stream.drop 40 := by
      simp only [squeezeWideDraw, squeezeBytes, StateT.run_bind, StateT.run_get, pure_bind] at draw
      split at draw <;> cases draw
      rfl
    cases returned
    rw [ih draws, step, List.drop_drop, Nat.mul_succ, Nat.add_comm]

/-- Word and equation checks leave the byte cursor unchanged. -/
private theorem after_check {α : Type} {name : ReplayFailure} {condition : Prop} [Decidable condition]
    {next : Unit → Replay α} {stream unused : List (Fin 256)} {result : α}
    (accepted : (checkReplay name condition >>= next).run stream = .ok (result, unused)) :
    (next ()).run stream = .ok (result, unused) := by
  unfold checkReplay at accepted
  split at accepted
  · exact accepted
  · cases accepted

/-- Byte length of the joint, record, weight and bit challenge vectors together. -/
private abbrev wideBytes (system : IntegerSystem) : ℕ :=
  40 * (system.jointDrawCount + system.logRecords + 3 * system.equationCount + system.logBits)

/-- The four vectors end exactly where the executable front begins decoding fields.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
private theorem modular_suffix {system : IntegerSystem} {prime : ℕ} {messages : FrontMessages system}
    {stream unused : List (Fin 256)} {result : FrontDraws system × BitQuery system}
    (accepted : (replayModularFront system prime messages).run stream = .ok (result, unused)) :
    unused = stream.drop (wideBytes system) := by
  unfold replayModularFront replayModularWith at accepted
  obtain ⟨_, _, joint, rest⟩ := replay_bind_ok accepted
  obtain ⟨_, _, records, rest⟩ := replay_bind_ok rest
  obtain ⟨_, _, weights, rest⟩ := replay_bind_ok (after_check (after_check rest))
  obtain ⟨_, _, bits, rest⟩ := replay_bind_ok rest
  have records := (squeezeWideVector_ok _ _ _ _).mpr ((replayRoundDraws_ok _ _ _ _ _ _ _ _).mp records).2
  have bits := (squeezeWideVector_ok _ _ _ _).mpr ((replayRoundDraws_ok _ _ _ _ _ _ _ _).mp bits).2
  have returned := after_check (after_check rest)
  cases returned
  rw [wideVector_suffix bits, wideVector_suffix weights, wideVector_suffix records,
    wideVector_suffix joint]
  simp only [wideBytes, List.drop_drop, Nat.mul_add]

/-- The exponent checks return the modular record and byte suffix they received. -/
private theorem exponent_prefix {stage : IntegerStage} {messages : ArithmeticMessages
      stage.plan.system stage.levels stage.sources} {modular : FrontReplay stage.plan.system}
    {bytes : List (Fin 256)} {stream unused : List F128}
    {result : ArithmeticReplay stage.plan.system stage.levels stage.sources}
    (accepted : (runExponent stage.plan.system stage.levels stage.sources stage.catalogue.binding
      messages modular bytes).runReplay stream = .ok (result, unused)) :
    result.modular = modular ∧ result.unusedBytes = bytes := by
  have replay := replay_bound_exponent stage.catalogue.binding messages modular bytes
    (fun _ => false) (fun _ _ => false) accepted
  exact ⟨replay.1, replay.2.1⟩

/-- Successful execution of the wire reader also executes the same draw after erasing
nonce checks. `crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce` -/
private def Projects {α : Type} (wire plain : Replay α) : Prop :=
  ∀ {stream result}, wire.run stream = .ok result → plain.run stream = .ok result

/-- Erasing nonce checks preserves the cursor at every continuation.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
private theorem Projects.bind {α β : Type} {a b : Replay α} {f g : α → Replay β}
    (head : Projects a b) (tail : ∀ x, Projects (f x) (g x)) :
    Projects (a >>= f) (b >>= g) := by
  rintro stream ⟨value, rest⟩ accepted
  obtain ⟨x, cursor, read, ok⟩ := replay_bind_ok accepted
  exact replay_bind_ok_iff.mpr ⟨x, cursor, head read, tail x ok⟩

/-- The outer and inner nonces do not consume challenge bytes.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
private theorem checked_vector (bits : ℕ) (nonce : Option UInt64) (count : ℕ) :
    Projects (checkedVector bits nonce count) (squeezeWideVector count) := by
  unfold checkedVector
  split
  · exact fun ok => ok
  · intro stream result ok
    cases ok

/-- Every successful wire round validates both residues as well as the nonce.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::residue_round` -/
private theorem checked_rounds (q n : ℕ) (words : Fin n → Word × Word) (gate : Fin n → Bool) :
    Projects (replayRoundDraws q (.wire .proofShape) n words gate)
      (replayRoundDraws q (.wire .proofShape) n words (fun _ => true)) := by
  rintro stream ⟨v, rest⟩ h
  rw [replayRoundDraws_ok] at h ⊢
  exact ⟨fun j => ⟨(h.1 j).1, (h.1 j).2.1, rfl⟩, h.2⟩

/-- Erase the four groups of nonce checks without changing the modular result.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
private theorem modular_projection (stage : IntegerStage) (decoded : DecodedFront stage) (prime : ℕ) :
    Projects (DecodedFront.modularReplay stage decoded prime)
      (replayModularFront stage.plan.system prime decoded.messages.modular) := by
  unfold DecodedFront.modularReplay replayModularFront replayModularWith
  refine Projects.bind (checked_vector _ _ _) fun _ => ?_
  refine Projects.bind (checked_rounds _ _ _ _) fun _ => ?_
  refine Projects.bind (fun ok => ok) fun _ => ?_
  refine Projects.bind (fun ok => ok) fun _ => ?_
  refine Projects.bind (checked_vector _ _ _) fun _ => ?_
  refine Projects.bind (checked_rounds _ _ _ _) fun _ => ?_
  exact fun ok => ok

open private drawRoundPoint_consumes from BinaryJoltQed.Piop.Integer.Proofs.HostedReplay

/-- Commit samples consume exactly one coordinate per transmitted evaluation.
`crates/binary-jolt-verifier/src/whir/verify.rs::draw_samples` -/
private theorem auxiliary_consumes {session : Option AuxiliarySession} {points stream rest : List F128}
    (ok : (runAuxiliary session).runReplay stream = .ok (points, rest)) :
    stream = points ++ rest ∧ points.length = (session.map fun a => a.samples.size).getD 0 := by
  cases session with
  | none => cases ok; exact ⟨rfl, rfl⟩
  | some a =>
    rw [runAuxiliary] at ok
    obtain ⟨_, _, root, ok⟩ := runReplay_bind_ok ok
    cases root
    obtain ⟨coordinates, _, drawn, ok⟩ := runReplay_bind_ok ok
    obtain ⟨_, _, values, returned⟩ := runReplay_bind_ok ok
    cases values
    cases returned
    exact ⟨drawRoundPoint_consumes drawn, List.length_ofFn⟩

/-- Specialization checks the reserved front and continues with the exponent program.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
private theorem specialize_replay {stage : IntegerStage} {schedule : PrimeSchedule}
    {source : PrimeSource} {input : IntegerProof stage} {decoded : DecodedFront stage}
    {bytes remaining : List (Fin 256)} {prime : ℕ} {raw : List (Fin (2 ^ 128))}
    {stream unused : List F128} {actions : List IntegerAction}
    {result : ArithmeticReplay stage.plan.system stage.levels stage.sources}
    (ready : schedule.preSamplingFails = false)
    (sampled : (replayPrime source).run bytes = .ok ((prime, raw), remaining))
    (accepted : (stage.specialize schedule source input decoded bytes).runReplay stream =
      .ok ((actions, result), unused)) :
    input.front.toOption.map (·.commitsAuxiliaryTable) =
        some decoded.auxiliary.isSome ∧
      decoded.auxiliary.isSome = decide (0 < stage.levels.nonterminalCount) ∧
      actions = stage.byteActions schedule decoded result.modular ∧
      result.unusedBytes = remaining.drop (wideBytes stage.plan.system) ∧
      ∃ (points tail : List F128) (front : ReservedFront (Records.MOpcode.all.map stage.plan.layout.capacities).sum),
        stream = points ++ tail ∧ IntegerProof.sampleCount stage input = some points.length ∧
        points.length = (decoded.auxiliary.map fun a => a.samples.size).getD 0 ∧
        (runBoundFront stage.plan.system stage.levels stage.sources stage.catalogue.binding source
          front decoded.messages bytes).runReplay tail = .ok (result, unused) := by
  have pure_step {α β : Type} (x : α) (f : α → FS ReplayFailure β) :
      (pure x >>= f) = f x := rfl
  simp only [IntegerStage.specialize, ready, Bool.false_eq_true, ↓reduceIte, sampled, pure_step] at accepted
  split at accepted <;> [rename_i record present; cases accepted]
  split at accepted <;> [skip; cases accepted]
  split at accepted <;> [cases accepted; rename_i draws query suffix checked]
  have modular := modular_projection stage decoded prime checked
  split at accepted <;> [skip; cases accepted]
  split at accepted <;> [rename_i flags; cases accepted]
  split at accepted <;> [rename_i count; cases accepted]
  obtain ⟨points, afterSamples, samples, accepted⟩ := runReplay_bind_ok accepted
  obtain ⟨prefixEq, size⟩ := auxiliary_consumes samples
  obtain ⟨out, rest, exponent, returned⟩ := runReplay_bind_ok accepted
  cases returned
  obtain ⟨same, tail⟩ := exponent_prefix (stage := stage) exponent
  refine ⟨by rw [present, Option.map_some, flags.1], flags.2, by rw [same],
    tail.trans (modular_suffix modular), ?_⟩
  have prefixRun : (replayBitzFront stage.plan.system source decoded.messages.modular).run bytes =
      .ok (⟨raw, draws, query⟩, suffix) := by
    have ok_bind {α β : Type} (x : α) (f : α → Except ReplayFailure β) :
        (Except.ok x >>= f) = f x := rfl
    simp only [replayBitzFront, StateT.run_bind, sampled, modular, ok_bind]
    rfl
  refine ⟨points, afterSamples, input.front, prefixEq, by rw [size]; exact count, size, ?_⟩
  simpa only [runBoundFront, present, ite_eq_left (flags.1.trans flags.2), prefixRun,
    pure_step] using exponent

/-- Successful front replay starts the field program immediately after the wide draws. -/
private theorem FrontExecution.accepted {stage : IntegerStage} {schedule : PrimeSchedule}
    {source : PrimeSource} {execution : FrontExecution stage schedule source}
    {input : IntegerProof stage} {stream unused : List (Fin 256)}
    {output : List IntegerAction × ArithmeticReplay stage.plan.system stage.levels stage.sources}
    (accepted : execution.runReplay input stream = .ok (output, unused)) :
    schedule.preSamplingFails = false ∧
      ∃ prime raw remaining rest,
        (replayPrime source).run stream = .ok ((prime, raw), remaining) ∧
        let bytes := remaining.drop (wideBytes stage.plan.system)
        (execution.run input stream).runReplay (fieldStream bytes) = .ok (output, rest) ∧
        unused = bytes.drop (16 * ((fieldStream bytes).length - rest.length)) := by
  unfold FrontExecution.runReplay at accepted
  by_cases valid : (execution.decode input).any (fun d => projectionValid schedule d.prime) = true
  case neg =>
    rw [ite_eq_right valid] at accepted
    cases accepted
  rw [ite_eq_left valid] at accepted
  cases ready : schedule.preSamplingFails with
  | true => rw [ready] at accepted; cases accepted
  | false =>
    refine ⟨rfl, ?_⟩
    cases sampled : (replayPrime source).run stream with
    | error => simp only [ready, Bool.false_eq_true, ↓reduceIte, sampled] at accepted; cases accepted
    | ok pair =>
      rcases pair with ⟨⟨prime, raw⟩, remaining⟩
      simp only [ready, Bool.false_eq_true, ↓reduceIte, sampled, pure_bind] at accepted
      let bytes := remaining.drop (wideBytes stage.plan.system)
      cases run : (execution.run input stream).runReplay (fieldStream bytes) with
      | error => rw [run] at accepted; cases accepted
      | ok result =>
        obtain ⟨out, rest⟩ := result
        rw [run] at accepted
        cases accepted
        exact ⟨prime, raw, remaining, rest, rfl, run, rfl⟩

/-- An executable front gives the same claims on one ordered stream. -/
theorem executable_front_refines : ExecutableFrontRefines := by
  intro stage schedule sameSystem hProth hCount execution input stream unused actions result earlier
    data padding accepted
  obtain ⟨ready, prime, raw, remaining, rest, sampled, run, suffix⟩ :=
    FrontExecution.accepted accepted
  let source := schedule.source hProth hCount
  obtain ⟨fields, trace, draws, specialized⟩ := (execution.instructions input stream).accepted run
  split at specialized <;> [cases specialized; rename_i decoded decode]
  obtain ⟨present, auxiliary, actionsEq, cursorEq, points, tail, front, prefixEq, planned, size, replay⟩ :=
    specialize_replay ready sampled specialized
  rw [← cursorEq] at prefixEq draws suffix
  have answers := (congrArg byteAnswers actionsEq).trans
    (byteActions_answers stage schedule decoded result.modular)
  let selected := {schedule with system := stage.plan.system}
  have same : selected = schedule := by
    unfold selected
    rw [← sameSystem]
  have plannedRun : (selected.runFront stage.levels stage.catalogue.binding hProth hCount
      front decoded.messages stream).runReplay tail = .ok (result, rest) := by
    have ready' : selected.preSamplingFails = false := same ▸ ready
    have sourceEq : selected.source hProth hCount = source := by rw [same]
    rw [PrimeSchedule.runFront, ite_eq_right (by simp [ready']), sourceEq]
    exact replay
  have configured := fun payload => plannedReplay_refines stage schedule sameSystem hProth hCount front
    decoded.messages stream tail rest result earlier data padding payload
    plannedRun
  obtain ⟨_, bytes, exponent, _, _, claims⟩ := configured (fun _ => false)
  have combined : fieldStream result.unusedBytes = (points ++ result.exponent.toList) ++ rest := by
    rw [prefixEq, exponent, List.append_assoc]
  have consumed : (fieldStream result.unusedBytes).length - rest.length =
      points.length + result.exponent.toList.length := by
    rw [combined, List.length_append, Nat.add_sub_cancel, List.length_append]
  rw [consumed] at suffix
  refine ⟨decoded, fields, points, decode, present, auxiliary, actionsEq, trace, ?_, answers,
    planned, size, List.append_cancel_right (draws.symm.trans combined), ?_, suffix, claims, ?_, ?_⟩
  · rw [answers]
    exact bytes
  · rw [suffix, fieldStream_drop, combined, ← List.length_append, List.drop_left]
  · intro single
    obtain ⟨_, checks, output, _⟩ := single_replay_refines stage single source front decoded.messages
      stream tail rest result earlier data padding replay
    exact ⟨checks, output⟩
  · intro _ payload
    obtain ⟨_, _, _, checks, output, _⟩ := configured payload
    exact ⟨checks, output⟩

/-- The field interpreter preserves every instruction and the unused suffix. -/
theorem executable_field_refines : ExecutableFieldRefines := by
  intro stage Message Result interpret execution input stream unused result accepted
  obtain ⟨actions, trace, draws, replay⟩ := (execution.instructions input).accepted accepted
  split at replay <;> [cases replay; rename_i message decoded]
  exact ⟨message, actions, decoded, trace, draws, replay⟩

/-- Every accepted hosted batch recovers its messages and output. -/
theorem executable_host_refines : ExecutableHostRefines := by
  intro stage input bundle shape shapes native members claims execution stream unused output data accepted
  obtain ⟨messages, _, decoded, _, _, replay⟩ := executable_field_refines stage _ _ _ execution
    input stream unused output accepted
  exact ⟨messages, decoded, host_replay_refines bundle shape shapes native members claims messages
    stream unused output data replay⟩

/-- The decoded slot prefix gives the same exit and residual. -/
theorem executable_prefix_refines : ExecutablePrefixRefines := by
  intro stage input bundle shape shapes native members claims execution stream unused output data accepted
  obtain ⟨messages, _, decoded, _, _, replay⟩ := executable_field_refines stage _ _ _ execution
    input stream unused output accepted
  exact ⟨messages, decoded, (prefix_replay_refines bundle shape shapes native members 6 claims
    messages stream unused output data replay).2⟩

/-- Coverage registration decodes its nonce and binds the appended native claims.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem executable_coverage_refines : ExecutableCoverageRefines := by
  intro stage input view plan claims order execution stream unused data output registration accepted
  obtain ⟨message, _, decoded, _, _, replay⟩ := executable_field_refines stage _ _ _ execution
    input stream unused output accepted
  exact ⟨by rw [← registration input, decoded]; rfl, ⟨message, decoded⟩,
    coverageReplay_refines order.registeredView data claims.values message stream unused output replay⟩

/-- The verifier decodes the nonce, checks coverage and returns the record draws.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
theorem executable_closing_refines : ExecutableClosingRefines := by
  intro stage proof view certificate cyclePoint readCount input contribution execution stream unused
    data output closing accepted
  obtain ⟨message, _, decoded, _, _, replay⟩ := executable_field_refines stage _ _ _ execution
    proof stream unused output accepted
  exact ⟨by rw [← closing proof, decoded]; rfl, ⟨message, decoded⟩,
    preparationReplay_refines view data certificate cyclePoint input contribution message
      stream unused output replay⟩

end BinaryJoltQed.Piop.Integer
