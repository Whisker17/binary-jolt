import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Integer.Bridge.ReplayStatements
import BinaryJoltQed.Piop.CubicRounds

/-!
# Replay of the configured bridge

Every accepted group of draws supplies the corresponding part of the interactive
transcript. Compressed rounds preserve the claim chain and record the drawn point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.ReplayProofs

open Interactive Interaction Hosted Router Verifier.Transcript
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Stages (absorbValues runReplay_bind_ok)
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound NonceSchedule rounds rounds_chain
  eval decompress decompress_endpoints)
open private roundsFrom Sumcheck.round from BinaryJoltQed.Verifier.Sumcheck
open private evaluate_coefficients decompress_eq_decode from BinaryJoltQed.Piop.CubicRounds
open Sumcheck Sumcheck.Impl.Representation

variable {O : OracleBundle} {admitted : Admitted} {draws unused : List F128}

/-- Absorbing a list leaves the challenge stream unchanged. -/
private theorem replay_absorb {ε : Type} (values : List F128) (cs : List F128) :
    (absorbValues (ε := ε) values).runReplay cs = .ok ((), cs) := by
  induction values with
  | nil => rfl
  | cons a l ih => simp only [absorbValues, FS.runReplay_bind, absorbMsg, FS.runReplay, ih]

/-- The phase nonce consumes no field challenges. -/
private theorem phase_draws {loss : ℕ} {nonce : Option UInt64}
    (h : (checkPhase loss nonce).runReplay draws = .ok ((), unused)) : draws = unused := by
  unfold checkPhase at h
  split at h
  · cases h
  simp only [checkGrind, FS.runReplay] at h
  split at h <;> cases h
  rfl

/-- A scalar challenge consumes precisely the first field element. -/
private theorem one_draw {x : F128}
    (h : (challenge (ε := String)).runReplay draws = .ok (x, unused)) :
    draws = x :: unused := by
  cases draws with
  | nil => simp [challenge, FS.runReplay] at h; split at h <;> cases h
  | cons a l =>
    simp only [challenge, FS.runReplay] at h
    split at h <;> cases h
    rfl

/-- The sequence of scalar draws has the same order as its vector. -/
private theorem scalar_draws {n : ℕ} {xs : Fin n → F128}
    (h : (drawScalars n).runReplay draws = .ok (xs, unused)) :
    draws = List.ofFn xs ++ unused := by
  induction n generalizing draws with
  | zero =>
    simp only [drawScalars, pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    simpa using h.2
  | succ n ih =>
    rw [drawScalars] at h
    obtain ⟨x, cs, hx, h⟩ := runReplay_bind_ok h
    obtain ⟨rest, tail, hr, h⟩ := runReplay_bind_ok h
    cases h
    rw [one_draw hx, ih hr]
    simp [List.ofFn_succ]

/-- Concatenating the answers preserves the order of the verifier's vector requests.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`,
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
private theorem vectors_draws {ε : Type} {ns : List ℕ} {xs : Fin (ns.foldr Nat.add 0) → F128}
    (h : (drawVectors (ε := ε) ns).runReplay draws = .ok (xs, unused)) :
    draws = List.ofFn xs ++ unused := by
  induction ns generalizing draws with
  | nil => cases h; simp
  | cons n ns ih =>
    rw [drawVectors] at h
    obtain ⟨v, cs, hv, h⟩ := runReplay_bind_ok h
    obtain ⟨rest, tail, hr, h⟩ := runReplay_bind_ok h
    cases h
    change draws = List.ofFn (Fin.append (fun i : Fin n => v[i]) rest) ++ unused
    rw [List.ofFn_fin_append, ofFn_getElem_eq_toList, List.append_assoc, ← ih hr]
    simp only [drawF, FS.runReplay] at hv
    split_ifs at hv <;> cases hv
    simp

/-- Grouped draws consume exactly the coordinates of the joint challenge.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify`,
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
theorem grouped_draws {ε : Type} {groups : List ℕ} {n : ℕ}
    {total : groups.foldr Nat.add 0 = n} {xs : Fin n → F128}
    (h : (drawGrouped (ε := ε) groups total).runReplay draws = .ok (xs, unused)) :
    draws = List.ofFn xs ++ unused := by
  subst n
  exact vectors_draws h

/-- Registration draws exactly the membership point and the gather coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem coverage_replay_refines : CoverageReplayRefines := by
  intro O view nonce cs tail output data values h
  unfold replayCoverage at h
  obtain ⟨⟨⟩, afterPhase, hphase, h⟩ := runReplay_bind_ok h
  obtain ⟨point, afterPoint, hp, h⟩ := runReplay_bind_ok h
  obtain ⟨coefficients, rest, hc, h⟩ := runReplay_bind_ok h
  cases h
  refine ⟨?_, fun _ hmem => (nomatch hmem), rfl⟩
  rw [phase_draws hphase, scalar_draws hp, scalar_draws hc, List.append_assoc]

/-- The empty path checks the endpoint count without any draws.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem empty_coverage_replay_refines : EmptyCoverageReplayRefines := by
  intro O count values cs tail data h
  by_cases hcount : count = 0
  case neg =>
    simp only [replayEmptyCoverage, hcount, ite_false, failWith, FS.runReplay_bind, FS.runReplay] at h
    cases h
  have hcs : cs = tail := by
    simp only [replayEmptyCoverage, hcount, ite_true, pure, FS.runReplay_bind, FS.runReplay,
      Except.ok.injEq, Prod.mk.injEq] at h
    exact h.2
  refine ⟨hcs, ?_, rfl⟩
  intro check hc
  obtain rfl := List.mem_singleton.mp hc
  simp [hcount]

/-- Empty preparation checks advice coverage without reading a contribution.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem empty_preparation_replay_refines : EmptyPreparationReplayRefines := by
  intro O input cs tail data h
  by_cases hok : 0 + input.otherCounts = input.advice
  case neg => simp only [replayEmptyPreparation, hok, ite_false, FS.runReplay_bind, failWith,
    FS.runReplay] at h; cases h
  have hcs : cs = tail := by
    simp only [replayEmptyPreparation, hok, ite_true, pure, FS.runReplay_bind, FS.runReplay,
      Except.ok.injEq, Prod.mk.injEq] at h
    exact h.2
  refine ⟨hcs, ?_, rfl⟩
  intro check hc
  obtain rfl := List.mem_singleton.mp hc
  exact decide_eq_true hok

/-- Splitting the joint draw recovers the pointer and read coefficients. -/
theorem preparation_replay_refines : PreparationReplayRefines := by
  intro O view cert point count input contribution nonce cs tail output data h
  by_cases hok : contribution + input.otherCounts = input.advice
  case neg => simp only [replayPreparation, hok, ite_false, FS.runReplay_bind, failWith,
    FS.runReplay] at h; cases h
  simp only [replayPreparation, hok, ite_true] at h
  obtain ⟨⟨⟩, afterAbsorb, ha, h⟩ := runReplay_bind_ok h
  cases ha
  obtain ⟨⟨⟩, afterNonce, hn, h⟩ := runReplay_bind_ok h
  obtain ⟨pointer, afterPointer, hp, h⟩ := runReplay_bind_ok h
  obtain ⟨columns, rest, hc, h⟩ := runReplay_bind_ok h
  cases h
  refine ⟨?_, rfl, ?_, ?_⟩
  · rw [phase_draws hn, scalar_draws hp, scalar_draws hc, List.append_assoc]
  · intro check hmem
    obtain rfl := List.mem_singleton.mp hmem
    exact decide_eq_true hok
  · have hl : Fin.append pointer columns ∘ Fin.castAdd count = pointer := by
      funext i; simp
    have hr : Fin.append pointer columns ∘ Fin.natAdd (pointerDrawCount view cert) = columns := by
      funext i; simp
    change ((input, RecordPreparation.mk contribution (Fin.append pointer columns ∘ Fin.castAdd count)
      (Fin.append pointer columns ∘ Fin.natAdd (pointerDrawCount view cert))), data) = _
    rw [hl, hr]

/-- Replay of the round loop appends exactly the consumed coordinates to the accumulator. -/
private theorem roundsFrom_draws {n d : ℕ} [NeZero d] {bits : ℕ}
    {messages : Vector (CompressedRound d) n} {count : ℕ} {hle : count ≤ n}
    {nonces : List UInt64} {initial final : F128} {acc : Vector F128 (n - count)}
    {point : Vector F128 n}
    (h : (roundsFrom (ε := String) bits messages count hle nonces initial acc).runReplay draws =
      .ok ((final, point), unused)) : acc.toList ++ draws = point.toList ++ unused := by
  induction count generalizing initial nonces draws with
  | zero =>
    simp only [roundsFrom, pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
    simp
  | succ count ih =>
    rw [roundsFrom] at h
    obtain ⟨⟨next, x⟩, cs, hx, h⟩ := runReplay_bind_ok h
    have htail := ih h
    simp only [Sumcheck.round, FS.runReplay_bind, absorbMsg, checkGrind, FS.runReplay] at hx
    split at hx <;> try cases hx
    split at hx <;> cases hx
    rename_i a after ha
    have hdraw := one_draw ha
    split at a <;> cases a
    simpa [Vector.cast, Vector.toList, hdraw] using htail

/-- The round vector is the initial segment of the replay stream. -/
private theorem rounds_draws {n d : ℕ} [NeZero d] {initial final : F128}
    {messages : Vector (CompressedRound d) n} {nonces : NonceSchedule n d} {point : Vector F128 n}
    (h : (rounds (ε := String) n d initial messages nonces).runReplay draws =
      .ok ((final, point), unused)) : draws = point.toList ++ unused := by
  unfold rounds at h
  simpa using roundsFrom_draws h

/-- Transcript at any positive fixed degree, interleaving messages and challenges. -/
private def fixedTranscript {d : ℕ} : (n : ℕ) → (Fin n → CompressedRound d) →
    (Fin n → F128) → OracleTranscript ((Codec.omitCoeff (R := F128)
      (1 : Fin (d + 1))).sumcheckProtocolSpec n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    ⟨(fun i => (messages 0).coeffs[i]), challenges 0,
      fixedTranscript remaining (Fin.tail messages) (Fin.tail challenges)⟩

/-- Following the executable claim recurrence makes every interactive round check pass. -/
private theorem fixed_recurrence {d : ℕ} [NeZero d] (summand : Summand F128 d) {n : ℕ}
    (statement : summand.Stmt n) (tables : (summand.Oracle n).Data)
    (messages : Fin n → CompressedRound d) (challenges : Fin n → F128)
    (claims : Fin (n + 1) → F128)
    (hUpdate : ∀ i : Fin n, claims i.succ =
      eval (decompress (claims i.castSucc) (messages i)) (challenges i)) :
    let evaluation := (summand.sumcheckWith ![0, 1] (Codec.omitCoeff (R := F128) (1 : Fin (d + 1))) n Unit (claims 0, statement)).eval
      tables (fixedTranscript n messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((claims (Fin.last n), summand.fixStmts challenges statement),
        (summand.fixOracles challenges).f tables) := by
  induction n with
  | zero => exact ⟨fun _ hMember => (nomatch hMember), rfl⟩
  | succ remaining inductionHypothesis =>
    let first : OracleTranscript (Codec.omitCoeff (R := F128) (1 : Fin (d + 1))).roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := summand.roundWith ![0, 1] (Codec.omitCoeff (R := F128) (1 : Fin (d + 1))) remaining Unit (claims 0, statement)
    have hDetermines : (Codec.omitCoeff (R := F128) (1 : Fin (d + 1))).Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr
        (Rule.coeffWeight_boolean_of_ne_zero (by cases d; exact (NeZero.ne 0 rfl).elim; exact one_ne_zero))
    have hStep : ∃ checks : List Choreo.VerifierCheck,
        round.eval tables first = (checks,
          (Fin.tail claims 0, summand.fixStmt (challenges 0) statement),
          (summand.fixOracle (challenges 0)).f tables) ∧
        ∀ check ∈ checks, check.holds = true := by
      refine ⟨_, Prod.ext (summand.check_roundWith_of_determines ![0, 1] (Codec.omitCoeff (R := F128) (1 : Fin (d + 1)))
        hDetermines remaining Unit (claims 0) statement tables
        (fun i => (messages 0).coeffs[i]) (challenges 0)) ?_, ?_⟩
      · unfold round first
        rw [Summand.eval_roundWith, Summand.eval_round,
          ← decompress_eq_decode (claims 0) (messages 0), evaluate_coefficients]
        exact congrArg (fun nextClaim => ((nextClaim, summand.fixStmt (challenges 0) statement),
          (summand.fixOracle (challenges 0)).f tables)) (hUpdate 0).symm
      · intro check hMember
        obtain rfl := List.mem_singleton.mp hMember
        rfl
    obtain ⟨checks, hStep, hPass⟩ := hStep
    have hFirst := Choreo.eval_bind round (summand.sumcheckWith ![0, 1] (Codec.omitCoeff (R := F128) (1 : Fin (d + 1))) remaining Unit)
      tables first (fixedTranscript remaining (Fin.tail messages) (Fin.tail challenges))
    rw [hStep] at hFirst
    have hTail := inductionHypothesis (summand.fixStmt (challenges 0) statement)
      ((summand.fixOracle (challenges 0)).f tables) (Fin.tail messages) (Fin.tail challenges)
      (Fin.tail claims) (fun i => hUpdate i.succ)
    dsimp only
    erw [hFirst]
    exact ⟨List.forall_mem_append.mpr ⟨hPass, hTail.1⟩, hTail.2⟩

/-- Accepted fixed-degree replay determines the round checks, statement and oracles. -/
private theorem fixed_rounds {n d : ℕ} [NeZero d] {initial final : F128}
    {messages : Vector (CompressedRound d) n} {nonces : NonceSchedule n d} {point : Vector F128 n}
    (h : (rounds (ε := String) n d initial messages nonces).runReplay draws =
      .ok ((final, point), unused)) (summand : Summand F128 d)
    (statement : summand.Stmt n) (tables : (summand.Oracle n).Data) :
    let r := fun i : Fin n => point[i]
    let evaluation := (summand.sumcheckWith ![0, 1] (Codec.omitCoeff (R := F128) (1 : Fin (d + 1))) n
      Unit (initial, statement)).eval tables (fixedTranscript n (fun i => messages[i]) r)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((final, summand.fixStmts r statement), (summand.fixOracles r).f tables) := by
  obtain ⟨claims, hinit, hfinal, hchain⟩ := rounds_chain h
  have hr := fixed_recurrence summand statement tables (fun i => messages[i])
    (fun i => point[i]) claims (fun i => (hchain i).2)
  rw [hinit, hfinal] at hr
  exact hr

/-- The cycle serializer is the fixed-degree transcript at degree five. -/
private theorem cycle_transcript (n : ℕ) (messages : Fin n → CompressedRound 5)
    (point : Fin n → F128) :
    Cycles.quinticRoundTranscriptOfFunctions n messages point = fixedTranscript n messages point := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Cycles.quinticRoundTranscriptOfFunctions, fixedTranscript, ih]

/-- Each cycle member appends the same point in the same order and retains the data. -/
theorem cycle_fix (member : Cycles.CycleMember admitted O) {n : ℕ}
    (point : Fin n → F128) (fixed : Cycles.FixedCycleCoordinates admitted n) (data : O.Data) :
    (member.toSummand.fixStmts point fixed).val = fixed.val ++ List.ofFn point ∧
      (member.toSummand.fixOracles point).f data = data := by
  induction n with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ n ih =>
    have h := ih (Fin.tail point) (member.toSummand.fixStmt (point 0) fixed)
    refine ⟨h.1.trans ?_, h.2⟩
    simp only [Cycles.CycleMember.toSummand, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- Expose the output of an evaluation while retaining its checks. -/
private theorem eval_result {α β : Type} {p : α × β} {b : β} (h : p.2 = b) :
    p = (p.1, b) := Prod.ext rfl h

/-- The common cycle point determines the terminal and the oracle projection. -/
theorem cycle_replay_refines : CycleReplayRefines := by
  intro O Statement adm batch lead serialize stmt msg cs tail weights point output data h
  simp only [replayCycles, FS.runReplay_bind, replay_absorb] at h
  split at h
  case h_2 => cases h
  rename_i w afterWeights hw
  split at h
  case h_2 => cases h
  rename_i result afterRounds hr
  obtain ⟨last, r⟩ := result
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hlast
  simp only [FS.runReplay_bind, replay_absorb, pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
  obtain ⟨⟨rfl, rfl, rfl⟩, rfl⟩ := h
  refine ⟨?_, ?_⟩
  · rw [scalar_draws hw, rounds_draws hr, List.append_assoc]
  let members := fun i => (batch.member stmt i).toSummand
  let x := fun i : Fin adm.logT => r[i]
  let start := Cycles.FixedCycleCoordinates.initial adm
  have hrnd := fixed_rounds hr (Summand.sumOf members) (w, fun _ => start) (fun _ => data)
  dsimp only at hrnd ⊢
  erw [Summand.sumOf_fixStmts members x w (fun _ => start), Summand.fixOracles_sumOf] at hrnd
  have hpoint : Cycles.FixedCycleCoordinates.toPoint ((members lead).fixStmts x start) = x := by
    have hf := (cycle_fix (batch.member stmt lead) x start data).1
    funext i
    unfold Cycles.FixedCycleCoordinates.toPoint
    dsimp only [members]
    simp only [hf]
    simp [start, Cycles.FixedCycleCoordinates.initial]
  have hdata := (cycle_fix (batch.member stmt lead) x start data).2
  obtain ⟨hchecks, hresult⟩ := hrnd
  have heval := eval_result hresult
  rw [Cycles.configuredCore, cycleTranscript, Cycles.quinticRoundTranscript, cycle_transcript]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator, dotProduct]
  erw [Choreo.eval_bind, Choreo.eval_mapBundle, heval]
  dsimp only
  erw [hpoint]
  rw [List.nil_append]
  refine ⟨List.forall_mem_append.mpr ⟨hchecks, ?_⟩, Prod.ext rfl hdata⟩
  intro check hmem
  obtain rfl := List.mem_singleton.mp hmem
  exact decide_eq_true hlast

/-- The gather uses the cycle core with its first router as the leading member.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem gather_replay_refines : GatherReplayRefines := by
  intro O host ports linked msg cs tail weights point output data h
  simp only [CycleHost.replay, FS.runReplay_bind, replay_absorb] at h
  exact cycle_replay_refines host.view.admitted host.batch.toMemberBatch
    (host.batch.firstRouter host.view.admitted none) (host.openingValues ports)
    linked msg cs tail weights point output data h

/-- Relabeling stage failures preserves the result and suffix of a successful replay. -/
private theorem replay_of_mapError {α : Type} {p : FS String α} {out : α}
    (h : (p.mapError ReplayFailure.check).runReplay draws = .ok (out, unused)) :
    p.runReplay draws = .ok (out, unused) := by
  induction p generalizing draws with
  | pure => simpa only [FS.mapError, FS.runReplay, Except.ok.injEq] using h
  | fail => cases h
  | absorb _ _ ih => exact ih h
  | draw _ _ ih =>
    simp only [FS.mapError, FS.runReplay] at h ⊢
    split_ifs at h ⊢ <;> first | exact ih _ h | cases h
  | grind _ _ _ ih =>
    simp only [FS.mapError, FS.runReplay] at h ⊢
    split_ifs at h ⊢ <;> first | exact ih h | cases h

/-- The link phase prepends its challenges and supplies the linked statement to the core.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem linked_cycle_replay_refines : LinkedCycleReplayRefines := by
  intro adm oracles Statement reg checked geometry phase _ native hosted batch serialize stmt
    nonce claims msg cs tail links weights point output data h
  unfold replayLinkedCycles at h
  obtain ⟨⟨⟩, afterPhase, hn, h⟩ := runReplay_bind_ok h
  obtain ⟨l, afterLinks, hl, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨⟩, afterInputs, hi, h⟩ := runReplay_bind_ok h
  rw [replay_absorb] at hi
  cases hi
  obtain ⟨⟨w, p, out⟩, rest, hr, h⟩ := runReplay_bind_ok h
  cases h
  obtain ⟨hd, hc, ho⟩ := cycle_replay_refines adm batch (native.batch.firstRouter adm hosted)
    serialize ⟨stmt, links, claims⟩ msg afterLinks tail weights point output data (replay_of_mapError hr)
  refine ⟨?_, ?_⟩
  · rw [nonce_draws hn, grouped_draws hl, hd, List.append_assoc, List.append_assoc, List.append_assoc]
  dsimp only [Cycles.configuredProtocol, linkedCycleTranscript]
  erw [Choreo.eval_bind]
  dsimp only [Cycles.linkPhase, Choreo.eval]
  exact ⟨hc, ho⟩

open Memory.Bytecode in
/-- Fixing an address coordinate records the draw and keeps the trace unchanged. -/
private theorem address_fix (native : Memory.Bytecode.NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coeffs : Fin (17 + addedDraws native occupancy) → F128) (weight : F128)
    {n : ℕ} (point : Fin n → F128) (fixed : AddressCoordinates admitted n)
    (data : BitTable admitted) :
    let member := configuredSummand admitted native occupancy points coeffs weight
    (member.fixStmts point fixed).val = fixed.val ++ List.ofFn point ∧
      (member.fixOracles point).f data = data := by
  induction n with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ n ih =>
    let member := configuredSummand admitted native occupancy points coeffs weight
    have h := ih (Fin.tail point) (member.fixStmt (point 0) fixed)
    refine ⟨h.1.trans ?_, h.2⟩
    simp only [member, configuredSummand, productSummand, List.ofFn_succ, List.append_assoc,
      List.singleton_append]
    rfl

/-- The native address serializer uses the fixed quadratic transcript. -/
private theorem address_transcript (n : ℕ) (messages : Fin n → CompressedRound 2)
    (point : Fin n → F128) :
    Memory.Bytecode.quadraticRoundTranscript n messages point =
      fixedTranscript n messages point := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Memory.Bytecode.quadraticRoundTranscript, fixedTranscript, ih]

open Memory.Bytecode in
/-- With no hosted members, replay samples a single weight and the address point. -/
theorem empty_bytecode_replay_refines : EmptyBytecodeReplayRefines := by
  intro adm native occupancy input msg cs tail weight output data h
  by_cases hhalt : configuredHaltCheck adm native = true
  case neg =>
    simp only [replayEmptyBytecode, hhalt, failWith] at h
    cases h
  simp only [replayEmptyBytecode, hhalt, ite_true, FS.runReplay_bind, absorbMsg, FS.runReplay] at h
  split at h
  case h_2 => cases h
  rename_i γ afterCoeff hcoeff
  split at h
  case h_2 => cases h
  rename_i β afterWeight hw
  split at h
  case h_2 => cases h
  rename_i result afterRounds hr
  obtain ⟨last, r⟩ := result
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hlast
  simp only [FS.runReplay_bind, replay_absorb, pure, FS.runReplay, Except.ok.injEq,
    Prod.mk.injEq] at h
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
  refine ⟨?_, ?_⟩
  · rw [scalar_draws hcoeff, one_draw hw, rounds_draws hr, List.append_assoc, List.append_assoc]
    simp only [ofFn_getElem_eq_toList, List.singleton_append]
  let member := configuredSummand adm native occupancy input.base.points γ β
  let x := fun i : Fin adm.logKBytecode => r[i]
  let start := initialCoordinates adm
  have hrnd := fixed_rounds hr member start data
  have hf := address_fix native occupancy input.base.points γ β x start data
  have hpoint : addressPoint (member.fixStmts x start) = x := by
    funext i
    have hfix := hf.1
    simp only [addressPoint, List.get_eq_getElem, Fin.val_cast, member, hfix]
    simp [start, initialCoordinates]
  obtain ⟨hchecks, hresult⟩ := hrnd
  have heval := eval_result hresult
  dsimp only [configuredProtocol, emptyBytecodeTranscript, Choreo.eval_check, Choreo.eval]
  rw [address_transcript]
  erw [Choreo.eval_bind, heval]
  dsimp only
  erw [hpoint]
  refine ⟨?_, Prod.ext rfl hf.2⟩
  rw [List.forall_mem_cons]
  refine ⟨decide_eq_true hhalt, List.forall_mem_append.mpr ⟨hchecks, ?_⟩⟩
  intro check hmem
  obtain rfl := List.mem_singleton.mp hmem
  exact decide_eq_true hlast

/-- The native slot serializer uses the fixed quadratic transcript. -/
private theorem slot_transcript (n : ℕ) (messages : Fin n → CompressedRound 2)
    (point : Fin n → F128) :
    Slots.quadraticRoundTranscript n messages point = fixedTranscript n messages point := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Slots.quadraticRoundTranscript, fixedTranscript, ih]

/-- The native slot statement records each challenged slot coordinate in draw order. -/
private theorem slots_fix (routing : Slots.NativeRouting ⟨admitted.logT⟩ (bitsOracle admitted))
    {n : ℕ}
    (point : Fin n → F128) (fixed : Slots.SlotStatement ⟨admitted.logT⟩ n) (data : BitTable admitted) :
    ((Slots.slotSummand routing).fixStmts point fixed).fixed = fixed.fixed ++ List.ofFn point ∧
      ((Slots.slotSummand routing).fixOracles point).f data = data := by
  induction n with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ n ih =>
    have h := ih (Fin.tail point) (fixed.fix (point 0))
    refine ⟨h.1.trans ?_, h.2⟩
    simp only [Slots.SlotStatement.fix, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

-- Reducing the fixed 17-round transcript requires more elaboration than a symbolic length.
set_option maxHeartbeats 500000 in
/-- Without gathers the two lanes and the single batching draw precede the slot rounds. -/
theorem slots_replay_refines : SlotsReplayRefines := by
  intro adm routing input msg cs tail sampled output data h
  simp only [replaySlots, FS.runReplay_bind, absorbMsg, FS.runReplay] at h
  split at h
  case h_2 => cases h
  rename_i a afterA ha
  split at h
  case h_2 => cases h
  rename_i b afterB hb
  split at h
  case h_2 => cases h
  rename_i β afterWeight hw
  split at h
  case h_2 => cases h
  rename_i result afterRounds hr
  obtain ⟨last, r⟩ := result
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hlast
  simp only [FS.runReplay_bind, replay_absorb, pure, FS.runReplay, Except.ok.injEq,
    Prod.mk.injEq] at h
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
  refine ⟨?_, ?_⟩
  · rw [one_draw ha, one_draw hb, one_draw hw, rounds_draws hr]
    simp
  let member := Slots.slotSummand routing
  let x := fun i : Fin Slots.slotCount => r[i]
  let start := Slots.initialStatement (Slots.protocolInput adm input) ![a,b] β
  have hrnd := fixed_rounds hr member start data
  have hf := slots_fix routing x start data
  have hpoint : Slots.SlotStatement.point (member.fixStmts x start) = x := by
    funext i
    have hfix := hf.1
    simp only [Slots.SlotStatement.point, member, hfix]
    simp only [start, Slots.initialStatement, List.nil_append, List.getElem_ofFn, Fin.eta]
  obtain ⟨hchecks, hresult⟩ := hrnd
  have heval := eval_result hresult
  dsimp only [emptySlots, Slots.configuredProtocol, Slots.nativeProtocol, Slots.routerSlotsTranscript,
    Slots.protocolOutput]
  rw [slot_transcript]
  erw [Choreo.eval.eq_6, Choreo.eval.eq_6]
  dsimp only [OracleProtocolSpec.done, PFunctor.FreeM.PathAlong.append]
  erw [Choreo.eval_bind, heval]
  dsimp only
  erw [hpoint]
  refine ⟨List.forall_mem_append.mpr ⟨hchecks, ?_⟩, Prod.ext rfl hf.2⟩
  intro check hmem
  obtain rfl := List.mem_singleton.mp hmem
  exact decide_eq_true hlast

/-- Padding the omitted-coefficient message with zeros preserves the decompressed polynomial. -/
private theorem scheduled_evaluation {bound d : ℕ} [NeZero d] (hle : d ≤ bound)
    (claim : F128) (msg : CompressedRound d) (r : F128) :
    evaluate F128 bound ((scheduledCodec bound d).decode (Rule.grid ![0, 1]) claim
      (fun i => msg.coeffs[i])) r = eval (decompress claim msg) r := by
  cases d with
  | zero => exact (NeZero.ne 0 rfl).elim
  | succ d =>
    cases bound with
    | zero => omega
    | succ b =>
      let q := Message.ofFn (deg := d + 1) (fun i => (decompress claim msg)[i])
      let p : Message F128 (b + 1) := ⟨q.val, q.property.trans (by exact_mod_cast hle)⟩
      have heval (x : F128) : evaluate F128 (b + 1) p x = eval (decompress claim msg) x :=
        evaluate_coefficients _ _
      have hsum : (Rule.grid ![(0 : F128), 1]).apply p = claim := by
        rw [Rule.apply_grid, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
          Matrix.cons_val_zero, heval, heval, decompress_endpoints]
      have hencode : (Codec.omitCoeff 1).encode p =
          (fun i : Fin (b + 1) => if hi : i.val < d + 1 then msg.coeffs[(⟨i.val, hi⟩ : Fin (d + 1))]
            else 0) := by
        funext i
        rw [Codec.omitCoeff_encode]
        refine Fin.cases ?_ (fun j => ?_) i
        · rw [Fin.succAbove_ne_zero_zero (show (1 : Fin (b + 2)) ≠ 0 from one_ne_zero)]
          simp only [p, q, Message.coeff_ofFn, Fin.val_zero]
          erw [dite_eq_left (by omega)]
        · rw [Fin.succAbove_of_le_castSucc (1 : Fin (b + 2)) j.succ (by
            rw [Fin.le_iff_val_le_val, Fin.val_one, Fin.val_castSucc, Fin.val_succ]; omega)]
          simp only [p, q, Message.coeff_ofFn, Fin.val_succ]
          split
          · rw [dite_eq_left (by omega)]
            simp [decompress, CompressedRound.higher]
          · rw [dite_eq_right (by omega)]
      have hlaw : (Codec.omitCoeff (1 : Fin (b + 2))).Lawful (Rule.grid ![(0 : F128), 1]) :=
        (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
      have hdecode := hlaw p
      rw [hsum, hencode] at hdecode
      exact (congrArg (fun g => evaluate F128 (b + 1) g r) hdecode).trans (heval r)

/-- A scheduled round checks the Boolean sum and passes on the executable evaluation. -/
private theorem scheduled_step {bound d : ℕ} [NeZero d] (hle : d ≤ bound)
    (member : Summand F128 bound) (n : ℕ) (claim : F128) (msg : CompressedRound d)
    (r : F128) (stmt : member.Stmt (n + 1)) (data : (member.Oracle (n + 1)).Data) :
    (member.roundWith ![0, 1] (scheduledCodec bound d) n Unit (claim, stmt)).eval data
        ⟨(fun i => msg.coeffs[i]), r, ⟨⟩⟩ =
      ([⟨"sum", true⟩], (eval (decompress claim msg) r, member.fixStmt r stmt),
        (member.fixOracle r).f data) := by
  erw [Summand.eval_roundWith, Summand.eval_round, Fin.sum_univ_two,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_zero]
  simp only [scheduled_evaluation hle, decompress_endpoints, decide_true]

/-- Each successful scheduled round fixes the next coordinate and consumes exactly one draw. -/
private theorem scheduled_rounds {bound n : ℕ} {degrees : ℕ → ℕ}
    (hle : ∀ i < n, degrees i ≤ bound) {messages : RoundMessages degrees n}
    {initial final : F128} {point : Fin n → F128}
    (h : (replayRounds n messages initial).runReplay draws = .ok ((final, point), unused))
    (member : Summand F128 bound) (stmt : member.Stmt n) (data : (member.Oracle n).Data) :
    let result := (scheduledSumcheck member degrees n Unit (initial, stmt)).eval data
      (scheduledTranscript n messages point)
    draws = List.ofFn point ++ unused ∧ (∀ check ∈ result.1, check.holds = true) ∧
      result.2 = ((final, member.fixStmts point stmt), (member.fixOracles point).f data) := by
  induction n generalizing draws initial with
  | zero =>
    rw [replayRounds] at h
    cases h
    exact ⟨rfl, fun _ hm => (nomatch hm), rfl⟩
  | succ n ih =>
    rw [replayRounds] at h
    split at h
    case isTrue => cases h
    rename_i hpos
    let : NeZero (degrees n) := ⟨hpos⟩
    let : NeZero (degrees (Fin.last n)) := ⟨hpos⟩
    obtain ⟨⟨next, xs⟩, cs, hx, h⟩ := runReplay_bind_ok h
    obtain ⟨⟨last, rest⟩, after, hr, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
    obtain ⟨claims, hi, hf, hc⟩ := rounds_chain hx
    have hnext : next = eval (decompress (d := degrees n) initial (messages.polynomial (Fin.last n))) xs[0] := by
      rw [← hf, ← hi]
      exact (hc 0).2
    let g := member.roundWith ![0, 1] (scheduledCodec bound (degrees n)) n Unit (initial, stmt)
    let first : OracleTranscript (scheduledCodec bound (degrees n)).roundProtocolSpec :=
      ⟨fun i => (messages.polynomial (Fin.last n)).coeffs[i], xs[0], ⟨⟩⟩
    have step := scheduled_step (hle n (by omega)) member n initial
      (messages.polynomial (Fin.last n)) xs[0] stmt data
    rw [← hnext] at step
    have hbind := Choreo.eval_bind g (scheduledSumcheck member degrees n Unit) data first
      (scheduledTranscript n messages.tail rest)
    erw [step] at hbind
    obtain ⟨hstream, hchecks, hresult⟩ := ih (fun i hi => hle i (by omega)) hr
      (member.fixStmt xs[0] stmt) ((member.fixOracle xs[0]).f data)
    dsimp only
    refine ⟨?_, ?_⟩
    · rw [rounds_draws hx, hstream]
      rw [← ofFn_getElem_eq_toList xs, List.ofFn_succ, List.ofFn_succ]
      simp
    rw [scheduledTranscript]
    simp only [Fin.cons_zero, Fin.tail_cons]
    erw [hbind]
    refine ⟨List.forall_mem_append.mpr ⟨?_, hchecks⟩, ?_⟩
    · simp
    · simpa only [Summand.fixStmts, Summand.fixOracles, Fin.cons_zero, Fin.tail_cons,
        OracleMap.comp, Function.comp_apply] using hresult

/-- A symbolic host appends all draws, without changing the input oracle. -/
private theorem symbolic_fix {bound n : ℕ} (pt : Fin n → F128)
    (stmt : (symbolicSummand O bound).Stmt n) (data : O.Data) (acc : List F128) :
    let member := (symbolicSummand O bound).recordChallenges
    (member.fixStmts pt (stmt, acc)).2 = acc ++ List.ofFn pt ∧
      (member.fixOracles pt).f data = data := by
  induction n generalizing acc with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ n ih =>
    have h := ih (Fin.tail pt) ((symbolicSummand O bound).fixStmt (pt 0) stmt) (acc ++ [pt 0])
    refine ⟨h.1.trans ?_, h.2⟩
    simp only [List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- The scheduled symbolic rounds expose the draw list at the output point. -/
private theorem symbolic_rounds {bound n : ℕ} {degrees : ℕ → ℕ}
    (hle : ∀ i < n, degrees i ≤ bound) {messages : RoundMessages degrees n}
    {initial final : F128} {point : Fin n → F128}
    (h : (replayRounds n messages initial).runReplay draws = .ok ((final, point), unused))
    (stmt : (symbolicSummand O bound).Stmt n) (data : O.Data) :
    let member := (symbolicSummand O bound).recordChallenges
    let result := (scheduledSumcheck member degrees n Unit (initial, (stmt, []))).eval data
      (scheduledTranscript n messages point)
    draws = List.ofFn point ++ unused ∧ (∀ check ∈ result.1, check.holds = true) ∧
      ∃ fixed, result.2 = ((final, fixed, List.ofFn point), data) := by
  obtain ⟨hd, hc, hr⟩ := scheduled_rounds hle h (symbolicSummand O bound).recordChallenges
    (stmt, []) data
  have hf := symbolic_fix (O := O) (bound := bound) point stmt data []
  exact ⟨hd, hc, _, hr.trans (Prod.ext (Prod.ext rfl (Prod.ext rfl hf.1)) hf.2)⟩

/-- Each scheduled round has degree at most the maximum assigned by the host. -/
private theorem scheduled_bound {n : ℕ} (degrees : Fin n → ℕ) :
    ∀ i < n, degreeLeftOf degrees i ≤ Finset.univ.sup degrees := by
  intro i hi
  rw [degreeLeftOf, dite_eq_left hi]
  exact Finset.le_sup (f := degrees) (Finset.mem_univ _)

/-- Indexing the recorded challenges recovers the host point. -/
private theorem read_point {n : ℕ} (pt : Fin n → F128) :
    pointOfChallenges n (List.ofFn pt) = pt := by
  funext i
  simp [pointOfChallenges, List.getD, i.isLt]

/-- Hosting checks the same final value or passes on the same deferred residual as replay.
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin` -/
private theorem replay_host {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart O shape) (members : HostedMembers O shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128) (msg : HostMessages shape shapes)
    (out : HostOutput shape shapes) (data : O.Data)
    (h : (replayHost native members claims msg).runReplay draws = .ok (out, unused)) :
    let result := (hostProtocol native members claims).eval data (hostTranscript msg out)
    draws = List.ofFn out.2.1 ++ List.ofFn out.1 ++ unused ∧
      (∀ check ∈ result.1, check.holds = true) ∧ result.2 = (out, data) := by
  simp only [replayHost, FS.runReplay_bind, replay_absorb] at h
  split at h
  case h_2 => cases h
  rename_i w afterWeights hw
  split at h
  case h_2 => cases h
  rename_i result afterRounds hr
  obtain ⟨last, r⟩ := result
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hcount
  split at h
  case isFalse => cases h
  rename_i hlast
  simp only [FS.runReplay_bind, replay_absorb, pure, FS.runReplay, Except.ok.injEq,
    Prod.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  obtain ⟨hd, hc, fixed, ho⟩ := symbolic_rounds (O := O)
    (scheduled_bound (degreeSchedule shape shapes)) hr
    (hostInitialStatement native members w).1 data
  refine ⟨?_, ?_⟩
  · rw [scalar_draws hw, hd, List.append_assoc]
  dsimp only [hostProtocol, hostTranscript]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator, dotProduct]
  erw [Choreo.eval_bind, eval_result ho]
  dsimp only
  erw [read_point]
  rw [List.nil_append]
  refine ⟨List.forall_mem_append.mpr ⟨hc, ?_⟩, rfl⟩
  intro check hmem
  rcases List.mem_cons.mp hmem with rfl | hmem
  · exact decide_eq_true hcount
  obtain rfl := List.mem_singleton.mp hmem
  exact decide_eq_true hlast

/-- Grouping consecutive draws by length preserves the flattened challenge list. -/
private theorem group_draws {α : Type} (f : α → FS String (List F128))
    (hf : ∀ a {cs tail values}, (f a).runReplay cs = .ok (values, tail) → cs = values ++ tail)
    (items : List α) {out : List (List F128)}
    (h : (items.mapM f).runReplay draws = .ok (out, unused)) :
    draws = out.flatten ++ unused := by
  suffices aux : ∀ (xs : List α) (acc : List (List F128)) (cs : List F128),
      (List.mapM.loop f xs acc).runReplay cs = .ok (out, unused) →
      acc.reverse.flatten ++ cs = out.flatten ++ unused by
    exact aux items [] draws h
  intro xs
  induction xs with
  | nil =>
    intro acc cs hloop
    rw [List.mapM.loop] at hloop
    cases hloop
    rfl
  | cons a xs ih =>
    intro acc cs hloop
    rw [List.mapM.loop] at hloop
    obtain ⟨values, rest, hx, hr⟩ := runReplay_bind_ok hloop
    rw [hf a hx]
    simpa [List.append_assoc] using ih (values :: acc) rest hr

/-- Replay uses exactly the group of field elements returned by a vector draw. -/
private theorem vector_draws (n : ℕ) {values : List F128}
    (h : (do let xs ← drawF (ε := String) n; pure xs.toList).runReplay draws =
      .ok (values, unused)) : draws = values ++ unused := by
  simp only [FS.runReplay_bind, drawF, FS.runReplay] at h
  split at h
  case h_2 => cases h
  rename_i xs tail hx
  cases h
  split at hx
  case isFalse => cases hx
  split at hx <;> cases hx
  simp [Vector.toList]

open Reduce.Ports in
/-- Each family returns its occupied groups in transcript order. -/
private theorem family_draws (geometry : PortGeometry) (family : StraddleFamily)
    {values : List F128}
    (h : (drawPortFamily geometry family).runReplay draws = .ok (values, unused)) :
    draws = values ++ unused := by
  unfold drawPortFamily at h
  obtain ⟨xs, tail, hg, h⟩ := runReplay_bind_ok h
  cases h
  exact group_draws _ (fun i => vector_draws i) _ hg

/-- Listing a vector read from a list of the advertised length recovers that list. -/
private theorem list_cast {n : ℕ} (xs : List F128) (hlen : xs.length = n) :
    List.ofFn (fun i => xs.get (Fin.cast hlen.symm i)) = xs := by
  subst n
  simp

/-- Casting the script and its transcript to the same protocol preserves the evaluation. -/
private theorem port_eval_cast {A B : Type} {p q : OracleProtocolSpec} (same : p = q)
    {scriptEq : Choreo.OracleScript A O B O p Unit Unit = Choreo.OracleScript A O B O q Unit Unit}
    {transcriptEq : OracleTranscript p = OracleTranscript q}
    {script : Choreo.OracleScript A O B O q Unit Unit} {transcript : OracleTranscript q}
    {input : A} {data : O.Data} {output : B}
    (evaluation : (script input).eval data transcript = ([], output, data)) :
    ((scriptEq.mpr script) input).eval data (transcriptEq.mpr transcript) = ([], output, data) := by
  subst q
  exact evaluation

open Reduce.Ports in
/-- The optional phase replays exactly the occupied families and leaves earlier claims intact.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
private theorem port_draws (schedule : PortSchedule O) (input : PortInput schedule.geometry)
    (nonce : Option UInt64) (parameters : ParameterOutput schedule.geometry) (data : O.Data)
    (h : (replayPortPhase schedule input nonce).runReplay draws = .ok (parameters, unused)) :
    draws = List.ofFn parameters.2 ++ unused ∧ parameters.1 = input ∧
      (portPhase (O := O) schedule.geometry schedule.occupied input).eval data
        (portPhaseTranscript schedule.geometry parameters.2 schedule.occupied) =
      ([], parameters, data) := by
  cases hoc : schedule.occupied
  · simp only [replayPortPhase, hoc, Bool.false_eq_true, ite_false] at h
    split at h <;> cases h
    have hempty : occupiedFamilies schedule.geometry = [] := by
      simpa [PortSchedule.occupied] using hoc
    have hz : parameterCount schedule.geometry = 0 := by simp [parameterCount, hempty]
    refine ⟨?_, rfl, rfl⟩
    have hnil : List.ofFn (0 : ParameterDraws schedule.geometry) = [] :=
      List.eq_nil_of_length_eq_zero (by simpa using hz)
    simp only [hnil, List.nil_append]
  · simp only [replayPortPhase, hoc, ite_true] at h
    obtain ⟨⟨⟩, afterNonce, hn, h⟩ := runReplay_bind_ok h
    obtain ⟨xs, afterGroups, hg, h⟩ := runReplay_bind_ok h
    split at h
    case isFalse => cases h
    rename_i hlen
    cases h
    refine ⟨?_, rfl, ?_⟩
    · rw [phase_draws hn, group_draws _ (fun f => family_draws schedule.geometry f) _ hg,
        list_cast _ hlen]
    simp only [portPhase, portPhaseSpec, parameterProtocol, portPhaseTranscript, id_eq]
    split
    · rename_i empty
      simp [PortSchedule.occupied, empty] at hoc
    · rename_i occupied
      apply port_eval_cast (p := parameterProtocolSpec schedule.geometry)
        (q := OracleProtocolSpec.challenge (ParameterDraws schedule.geometry) OracleProtocolSpec.done)
        (by simp [parameterProtocolSpec, occupied])
      rfl

/-- Native coefficients, occupied port groups, batching and rounds appear in that order.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem bytecode_replay_refines : BytecodeReplayRefines := by
  intro O schedule batch input nonce msg cs tail output data h
  by_cases hhalt : Memory.Bytecode.configuredHaltCheck batch.admitted batch.bytecode = true
  case neg =>
    simp only [replayBytecode, hhalt, failWith] at h
    cases h
  simp only [replayBytecode, hhalt, ite_true] at h
  obtain ⟨coeffs, afterCoeff, hc, h⟩ := runReplay_bind_ok h
  obtain ⟨params, afterParams, hp, h⟩ := runReplay_bind_ok h
  obtain ⟨out, afterHost, hh, h⟩ := runReplay_bind_ok h
  cases h
  obtain ⟨hparams, hinput, heval⟩ := port_draws batch.schedule input.ports nonce params data hp
  obtain ⟨hd, hchecks, ho⟩ := replay_host (batch.native input coeffs) (batch.members input params)
    (batch.claims input coeffs params) msg out data hh
  refine ⟨?_, hinput, ?_⟩
  · rw [scalar_draws hc, hparams, hd]
    simp only [List.append_assoc]
  dsimp only [BytecodeBatch.run, recordTranscript, Choreo.eval_check, Choreo.eval]
  erw [Choreo.eval_bind, heval]
  dsimp only
  erw [Choreo.eval_bind, eval_result ho]
  dsimp only
  rw [List.forall_mem_cons]
  rw [List.nil_append]
  exact ⟨⟨decide_eq_true hhalt, List.forall_mem_append.mpr ⟨hchecks, fun _ hm => (nomatch hm)⟩⟩, rfl⟩

/-- All gather windows end after the six word-bit rounds. -/
private theorem prefix_shape {count : ℕ} (nonempty : 0 < (gatherShapes count).length) :
    PrefixShape Slots.slotsShape (gatherShapes count) wordBits := by
  refine ⟨nonempty, ?_, by decide, by decide⟩
  intro member hm
  have heq : member = prefixGatherShape := (List.mem_replicate.mp hm).2
  rw [heq]
  rfl

/-- The registered vector splits into the single slot claim and the ordered gathers. -/
theorem prefix_claims (view : BridgeView O) (input : Slots.Input ⟨view.logT⟩)
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (lanes : Fin 2 → F128) :
    let registered : RegisteredSlots view Slots.slotsShape :=
      ⟨![Slots.slotClaim input lanes], coverage⟩
    let gathered : Slots.GatheredInput ⟨view.logT⟩ (gatherShapes view.sourceCount).length :=
      ⟨input, coverage.gatherValues ∘ Fin.cast (by simp [gatherShapes])⟩
    registered.projectInput = Slots.prefixClaims gathered lanes := by
  dsimp only [RegisteredSlots.projectInput, slotsPrefixInput, Slots.prefixClaims]
  have hclaims : (![Slots.slotClaim input lanes] : Fin 1 → F128) =
      (fun _ => Slots.slotClaim input lanes) := by
    funext i
    rw [Fin.eq_zero i]
    rfl
  rw [hclaims]
  rfl

/-- The native term of the prefix uses exactly the five folds in the continued check. -/
private theorem prefix_term (view : BridgeView O)
    (routing : Slots.NativeRouting ⟨view.logT⟩ (bitsOracle view.admitted))
    (input : Slots.Input ⟨view.logT⟩) (lanes : Fin 2 → F128)
    (point : Fin Slots.slotCount → F128) (folds : Fin 5 → F128)
    {n : ℕ} (weights : Fin (1 + n) → F128) :
    (∑ i : Fin 1, weights (Fin.castAdd n i) *
      (slotsNativeOnTrace view routing input lanes).term point folds i) =
      weights (Fin.castAdd n (0 : Fin 1)) * Slots.sumRouters fun router =>
        routing.routeWeight input.rowPoint lanes point router * folds (Slots.routerIndex router) := by
  rw [Fin.sum_univ_one]
  dsimp only [slotsNativeOnTrace, Slots.slotsNative]
  rw [Slots.nativeTerm_def]

/-- Name the completed check list before replaying a second scheduled check. -/
private theorem checks_result {β : Type} {result : List Choreo.VerifierCheck × β} {output : β}
    (hchecks : ∀ check ∈ result.1, check.holds = true) (hout : result.2 = output) :
    ∃ checks : List Choreo.VerifierCheck, (∀ check ∈ checks, check.holds = true) ∧
      result = (checks, output) :=
  ⟨result.1, hchecks, eval_result hout⟩

/-- The scheduled transcripts flank the announced exit value in a prefix. -/
private def prefix_transcript {shape : NativeShape} {shapes : List MemberShape} {exit : ℕ}
    (messages : RoundMessages (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit)
    (tailMessages : RoundMessages (degreeLeftOf (prefixTailDegreeSchedule shape exit))
      (shape.rounds - exit)) (exitValue : F128) (folds : Fin shape.valueCount → F128)
    (w : Fin (shape.claimCount + shapes.length) → F128)
    (head : Fin exit → F128) (rest : Fin (shape.rounds - exit) → F128) :
    OracleTranscript (prefixProtocolSpec shape shapes exit) :=
  let continuation := OracleProtocolSpec.message F128 fun _ =>
    PFunctor.FreeM.append (prefixTailProtocolSpec shape exit) fun _ =>
      OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ => OracleProtocolSpec.done
  let tail := Generic.Transcript.append (prefixTailProtocolSpec shape exit)
    (fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ => OracleProtocolSpec.done)
    (scheduledTranscript _ tailMessages rest) ⟨folds, ⟨⟩⟩
  let first := Generic.Transcript.append (prefixHeadProtocolSpec shape shapes exit)
    (fun _ => continuation) (scheduledTranscript _ messages head)
    ⟨exitValue, tail⟩
  Generic.Transcript.append
    (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128))
    (fun _ => PFunctor.FreeM.append (prefixHeadProtocolSpec shape shapes exit)
      fun _ => continuation) ⟨w, ⟨⟩⟩ first

/-- The two scheduled checks compose across the announced native exit. -/
private theorem prefix_body {shape : NativeShape} {shapes : List MemberShape} {exit : ℕ}
    (native : NativePart O shape) (members : HostedMembers O shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128)
    (messages : RoundMessages (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit)
    (tailMessages : RoundMessages (degreeLeftOf (prefixTailDegreeSchedule shape exit))
      (shape.rounds - exit)) (exitValue : F128) (folds : Fin shape.valueCount → F128)
    (w : Fin (shape.claimCount + shapes.length) → F128)
    (head : Fin exit → F128) (rest : Fin (shape.rounds - exit) → F128) (data : O.Data)
    {pre last : F128} {cs mid tail : List F128}
    (hh : (replayRounds exit messages (∑ i, w i * claims i)).runReplay cs =
      .ok ((pre, head), mid))
    (ht : (replayRounds (shape.rounds - exit) tailMessages exitValue).runReplay mid =
      .ok ((last, rest), tail))
    (hshape : PrefixShape shape shapes exit)
    (hlast : last = ∑ i : Fin shape.claimCount, nativeWeight (shape := shape) (shapes := shapes) w i *
      native.term (prefixPoint exit head rest) folds i) :
    let result := (prefixProtocol native members exit claims).eval data
      (prefix_transcript (shape := shape) (shapes := shapes) messages tailMessages exitValue folds w head rest)
    cs = List.ofFn head ++ List.ofFn rest ++ tail ∧
      (∀ check ∈ result.1, check.holds = true) ∧ result.2 =
        ((prefixPoint exit head rest, w, folds, exitValue, pre - exitValue), data) := by
  let hd := prefixDegreeSchedule shape shapes exit
  let td := prefixTailDegreeSchedule shape exit
  have hb : ∀ i < shape.rounds - exit,
      degreeLeftOf td i ≤ nativeMaxDegree shape := by
    intro i hi
    rw [degreeLeftOf, dite_eq_left hi]
    exact le_rfl
  obtain ⟨hhd, hhc, headFixed, hho⟩ := symbolic_rounds (O := O) (scheduled_bound hd) hh
    (fun d => boundedInput _ (prefixHeadPolynomial native members exit w d)) data
  obtain ⟨htd, htc, tailFixed, hto⟩ := symbolic_rounds (O := O) hb ht
    (fun d => boundedInput _ (prefixTailPolynomial native shapes exit w head d)) data
  refine ⟨by rw [hhd, htd, List.append_assoc], ?_⟩
  dsimp only [prefixProtocol, prefix_transcript]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator, dotProduct]
  obtain ⟨headChecks, hhc, hho⟩ := checks_result hhc hho
  obtain ⟨tailChecks, htc, hto⟩ := checks_result htc hto
  erw [Choreo.eval_bind, hho]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval.eq_3]
  rw [read_point]
  erw [Choreo.eval_bind]
  erw [hto]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval.eq_3]
  rw [read_point rest]
  rw [List.nil_append]
  refine ⟨List.forall_mem_append.mpr ⟨hhc,
    List.forall_mem_append.mpr ⟨htc, ?_⟩⟩, rfl⟩
  intro check hm
  rcases List.mem_cons.mp hm with rfl | hm
  · exact decide_eq_true hshape
  obtain rfl := List.mem_singleton.mp hm
  exact decide_eq_true hlast

/-- Replay keeps the native exit between the two schedules and returns their difference. -/
theorem prefix_replay_refines : PrefixReplayRefines := by
  intro O view routing coverage input msg cs tail replay data gathered h
  have hpos : 0 < (gatherShapes view.sourceCount).length := by
    by_contra hn
    simp only [replayPrefix, hn, ite_false, FS.runReplay_bind, failWith, FS.runReplay] at h
    cases h
  simp only [replayPrefix, hpos, ite_true, FS.runReplay_bind, absorbMsg, FS.runReplay] at h
  split at h
  case h_2 => cases h
  rename_i lanes afterLanes hl
  split at h
  case h_2 => cases h
  rename_i w afterWeights hw
  split at h
  case h_2 => cases h
  rename_i first afterHead hh
  obtain ⟨pre, head⟩ := first
  dsimp only at h
  split at h
  case h_2 => cases h
  rename_i second afterTail ht
  obtain ⟨last, rest⟩ := second
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hlast
  simp only [FS.runReplay_bind, replay_absorb, pure, FS.runReplay, Except.ok.injEq,
    Prod.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  let registered : RegisteredSlots view Slots.slotsShape := ⟨![Slots.slotClaim input lanes], coverage⟩
  let native := slotsNativeOnTrace view routing input lanes
  let members := gatherMembers view registered.weights
  have hfinal := hlast.trans (prefix_term view routing input lanes _ msg.folds w).symm
  obtain ⟨hd, hc, ho⟩ := prefix_body native members (Slots.prefixClaims gathered lanes)
    msg.head msg.tail msg.exitValue msg.folds w head rest data hh ht (prefix_shape hpos) hfinal
  refine ⟨?_, ?_⟩
  · rw [scalar_draws hl, scalar_draws hw, hd]
    simp only [List.append_assoc]
    rfl
  dsimp only [registeredSlots, registeredTranscript]
  erw [Choreo.eval.eq_6, Choreo.eval_bind]
  rw [prefix_claims view input coverage lanes]
  obtain ⟨checks, hc, ho⟩ := checks_result hc ho
  erw [ho]
  exact ⟨List.forall_mem_append.mpr ⟨hc, fun _ hm => (nomatch hm)⟩, rfl⟩

end BinaryJoltQed.Piop.Integer.Bridge.ReplayProofs
