import BinaryJoltQed.Piop.Integer.HostedReplayStatements
import BinaryJoltQed.Piop.CubicRounds

/-!
# Proofs of replay agreement for the shared batches

The statements compare accepted replays with the host and prefix protocols.

## Main definitions

See `Piop/Integer/Defs/HostedReplay.lean` and `Piop/Integer/HostedReplayStatements.lean`.

## Main results

* `host_replay_refines` covers an ordinary host.
* `prefix_replay_refines` covers a prefix with a deferred claim.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction Hosted Sumcheck Verifier.Transcript
open Verifier.Stages (runReplay_bind_ok absorbValues)
open Verifier.Sumcheck (CompressedRound decompress decompress_endpoints eval evalList)
open Sumcheck.Impl.Representation (Message evaluate evaluate_ofFn)

/-- Horner evaluation of coefficients in increasing order agrees with the monomial sum. -/
private theorem evalList_ofFn {n : ℕ} (coefficients : Fin n → F128) (x : F128) :
    evalList (List.ofFn coefficients) x = ∑ i, coefficients i * x ^ (i : ℕ) := by
  induction n with
  | zero => simp [evalList]
  | succ n ih =>
    rw [List.ofFn_succ, Fin.sum_univ_succ]
    change coefficients 0 + x * evalList (List.ofFn (fun i : Fin n => coefficients i.succ)) x = _
    rw [ih, Finset.mul_sum]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ']
    exact congrArg (coefficients 0 + ·) (Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _)

/-- Padding a compressed round to the schedule bound preserves its decompressed polynomial. -/
private theorem evaluate_scheduled_decode {degree bound : ℕ} [NeZero degree]
    (fits : degree ≤ bound) (claim : F128) (message : CompressedRound degree) (x : F128) :
    evaluate F128 bound ((scheduledCodec bound degree).decode (Rule.grid ![0, 1]) claim
      (fun i => message.coeffs[i])) x = eval (decompress claim message) x := by
  cases bound with
  | zero => exact (NeZero.ne degree (Nat.eq_zero_of_le_zero fits)).elim
  | succ bound =>
    let small := Message.ofFn (deg := degree) (fun i => (decompress claim message)[i])
    let padded : Message F128 (bound + 1) :=
      ⟨small.val, small.property.trans (by exact_mod_cast fits)⟩
    have evaluates (r : F128) : evaluate F128 (bound + 1) padded r =
        eval (decompress claim message) r := by
      change evaluate F128 degree small r = _
      unfold small
      rw [evaluate_ofFn, eval, ← ofFn_getElem_eq_toList, evalList_ofFn]
    have endpoints : (Rule.grid ![(0 : F128), 1]).apply padded = claim := by
      rw [Rule.apply_grid, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_zero, evaluates, evaluates, decompress_endpoints]
    have linear : (1 : Fin (bound + 2)) ≠ 0 := by
      intro h
      have := congrArg Fin.val h
      simp only [Fin.val_one, Fin.val_zero] at this
      contradiction
    have encoded : (Codec.omitCoeff 1).encode padded = fun i : Fin (bound + 1) =>
        if h : i.val < degree then message.coeffs[i.val]'h else 0 := by
      funext i
      rw [Codec.omitCoeff_encode]
      change small.val.coeff _ = _
      refine Fin.cases ?_ (fun j => ?_) i
      · rw [Fin.succAbove_ne_zero_zero linear]
        have positive := Nat.pos_of_neZero degree
        simp only [small, Message.coeff_ofFn, Fin.val_zero, dite_eq_left (Nat.succ_pos _),
          Fin.getElem_fin, decompress, Vector.getElem_mk, List.getElem_toArray,
          List.getElem_cons_zero, CompressedRound.constant]
        erw [dite_eq_left positive]
      · rw [Fin.succAbove_of_le_castSucc (1 : Fin (bound + 2)) j.succ (by
          rw [Fin.le_iff_val_le_val, Fin.val_one, Fin.val_castSucc, Fin.val_succ]
          omega)]
        simp only [small, Message.coeff_ofFn, Fin.val_succ, Nat.succ_lt_succ_iff]
        split
        · simp only [Fin.getElem_fin, decompress, Vector.getElem_mk, List.getElem_toArray,
            List.getElem_cons_succ, CompressedRound.higher, List.getElem_tail, Vector.getElem_toList]
        · rfl
    have lawful : (Codec.omitCoeff (1 : Fin (bound + 2))).Lawful (Rule.grid ![(0 : F128), 1]) :=
      (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero linear)
    have decoded := lawful padded
    rw [endpoints, encoded] at decoded
    exact (congrArg (fun p => evaluate F128 (bound + 1) p x) decoded).trans (evaluates x)

/-- Replay of a point consumes precisely its coordinates in increasing order. -/
private theorem drawRoundPoint_consumes {count : ℕ} {point : Fin count → F128}
    {challenges unused : List F128}
    (accepted : (drawRoundPoint count).runReplay challenges = .ok (point, unused)) :
    challenges = List.ofFn point ++ unused := by
  induction count generalizing challenges with
  | zero =>
    cases accepted
    simp
  | succ count ih =>
    rw [drawRoundPoint] at accepted
    obtain ⟨first, rest, draw, accepted⟩ := runReplay_bind_ok accepted
    cases challenges with
    | nil => cases draw
    | cons head tail =>
      cases draw
      obtain ⟨remaining, unused', drawn, returned⟩ := runReplay_bind_ok accepted
      cases returned
      rw [List.ofFn_cons, List.cons_append, ← ih drawn]
      rfl

/-- A successful round sequence consumes its point and appends it to the recorded draws. -/
private theorem scheduled_replay {oracles : OracleBundle} {bound count : ℕ}
    {degrees : ℕ → ℕ} (fits : ∀ k < count, degrees k ≤ bound)
    {messages : ScheduledMessages degrees count} {claim finalClaim : F128}
    {point : Fin count → F128} {challenges unused : List F128}
    (accepted : (runScheduledRounds degrees count messages claim).runReplay challenges =
      .ok ((finalClaim, point), unused))
    (statement : (symbolicSummand oracles bound).Stmt count) (prior : List F128)
    (data : oracles.Data) :
    challenges = List.ofFn point ++ unused ∧
    ∃ checks : List Choreo.VerifierCheck, ∃ last : (symbolicSummand oracles bound).Stmt 0,
      (scheduledSumcheck (symbolicSummand oracles bound).recordChallenges degrees count Unit
        (claim, statement, prior)).eval data (scheduledTranscript bound degrees count messages point) =
        (checks, (finalClaim, last, prior ++ List.ofFn point), data) ∧
      ∀ check ∈ checks, check.holds = true := by
  induction count generalizing challenges claim prior with
  | zero =>
    cases accepted
    rw [List.ofFn_zero, List.append_nil]
    exact ⟨rfl, [], statement, rfl, fun _ h => nomatch h⟩
  | succ count ih =>
    rw [runScheduledRounds] at accepted
    split at accepted
    · cases accepted
    rename_i positive
    let _ : NeZero (degrees count) := ⟨positive⟩
    dsimp only at accepted
    split at accepted
    case h_2 => cases accepted
    split at accepted
    case isFalse => cases accepted
    obtain ⟨_, _, absorb, accepted⟩ := runReplay_bind_ok accepted
    cases absorb
    obtain ⟨_, _, grind, accepted⟩ := runReplay_bind_ok accepted
    simp only [checkGrind, FS.runReplay] at grind
    split at grind <;> cases grind
    obtain ⟨_, _, drawn, accepted⟩ := runReplay_bind_ok accepted
    cases challenges with
    | nil => cases drawn
    | cons draw rest =>
      cases drawn
      let message : CompressedRound (degrees count) := (messages (Fin.last count)).1
      let next := eval (decompress claim message) draw
      let remaining : ScheduledMessages degrees count := fun i => messages i.castSucc
      obtain ⟨⟨lastClaim, draws⟩, _, replay, returned⟩ := runReplay_bind_ok accepted
      cases returned
      change (runScheduledRounds degrees count remaining next).runReplay rest =
        .ok ((lastClaim, draws), unused) at replay

      let summand := (symbolicSummand oracles bound).recordChallenges
      let codec := scheduledCodec bound (degrees count)
      let first : OracleTranscript codec.roundProtocolSpec :=
        ⟨(fun i => message.coeffs[i]), draw, ⟨⟩⟩
      let round := summand.roundWith ![0, 1] codec count Unit (claim, statement, prior)
      have step : round.eval data first = ([⟨"sum", true⟩],
          (next, (symbolicSummand oracles bound).fixStmt draw statement, prior ++ [draw]), data) := by
        unfold round first codec
        erw [Summand.eval_roundWith, Summand.eval_round, Fin.sum_univ_two,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_zero]
        simp only [evaluate_scheduled_decode (fits count (by omega)), decompress_endpoints,
          decide_true]
        rfl

      obtain ⟨consumed, checks, last, evaluated, passed⟩ :=
        ih (fun k hk => fits k (by omega)) replay
          ((symbolicSummand oracles bound).fixStmt draw statement) (prior ++ [draw])
      have combined := Choreo.eval_bind round (scheduledSumcheck summand degrees count Unit)
        data first (scheduledTranscript bound degrees count remaining draws)
      rw [step] at combined
      dsimp only at combined
      erw [evaluated] at combined
      rw [List.ofFn_cons]
      refine ⟨congrArg (draw :: ·) consumed, ⟨"sum", true⟩ :: checks, last, ?_, ?_⟩
      · rw [List.append_assoc] at combined
        simp only [scheduledTranscript, Fin.cons_zero, Fin.cons_succ]
        exact combined
      · exact List.forall_mem_cons.mpr ⟨rfl, passed⟩

/-- Reading a fully recorded point never needs the default coordinate. -/
private theorem pointOfChallenges_ofFn {n : ℕ} (point : Fin n → F128) :
    pointOfChallenges n (List.ofFn point) = point := by
  funext i
  simp [pointOfChallenges, List.getD, i.isLt]

/-- Indexing a schedule by rounds left preserves its uniform degree bound. -/
private theorem degreeLeftOf_le {n bound : ℕ} (schedule : Fin n → ℕ)
    (fits : ∀ i, schedule i ≤ bound) (k : ℕ) (hk : k < n) :
    degreeLeftOf schedule k ≤ bound := by
  rw [degreeLeftOf, dite_eq_left hk]
  exact fits _

/-- Absorbing outputs one field at a time leaves the challenge stream untouched.
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
private theorem replay_absorb_outputs (values stream : List F128) :
    (absorbValues (ε := ReplayFailure) values).runReplay stream = .ok ((), stream) := by
  induction values with
  | nil => rfl
  | cons _ _ ih =>
    rw [absorbValues, FS.runReplay_bind]
    exact ih

/-- The coefficient draw starts the continuation at the weighted sum with unchanged data. -/
private theorem eval_batch {oracles : OracleBundle} {n : ℕ} {p : OracleProtocolSpec}
    {Out : Type} (claims weights : Fin n → F128) (data : oracles.Data)
    (next : F128 × (Fin n → F128) × (Fin n → Unit) →
      Choreo .oracle (.base oracles) oracles Unit Unit Out p) (tr : OracleTranscript p) :
    ((Batching.combineClaims (Stmt := fun _ => Unit) (B := oracles)
        (CoreDefinitions.independentGenerator (Fin n) F128) Unit (fun i => (claims i, ()))).bind
      next).eval data ⟨weights, tr⟩ =
      (next (∑ i, weights i * claims i, weights, fun _ => ())).eval data tr := by
  have combined := Choreo.eval_bind (Batching.combineClaims (Stmt := fun _ => Unit) (B := oracles)
    (CoreDefinitions.independentGenerator (Fin n) F128) Unit (fun i => (claims i, ())))
    next data ⟨weights, ⟨⟩⟩ tr
  rw [Batching.eval_combineClaims] at combined
  exact combined

/-- The joined point projects to its two blocks and lists the shared rounds first. -/
private theorem prefixPoint_blocks {n exit : ℕ} (inside : exit < n)
    (head : Fin exit → F128) (tail : Fin (n - exit) → F128) :
    prefixHead exit (prefixPoint exit head tail) = head ∧
    tailPoint (n - exit) (prefixPoint exit head tail) = tail ∧
    List.ofFn (prefixPoint exit head tail) = List.ofFn head ++ List.ofFn tail := by
  refine ⟨?_, ?_, ?_⟩
  · funext i
    simp [prefixHead, prefixPoint, i.isLt.trans inside, i.isLt]
  · funext i
    have offset : n - (n - exit) = exit := by omega
    simp [tailPoint, prefixPoint, offset, show exit + i.val < n by omega]
  · apply List.ext_getElem
    · simp only [List.length_ofFn, List.length_append]
      omega
    · intro i hi _
      rw [List.getElem_ofFn]
      by_cases early : i < exit
      · rw [List.getElem_append_left (by simpa), List.getElem_ofFn]
        exact dite_eq_left early
      · rw [List.getElem_append_right (by simp; omega), List.getElem_ofFn]
        simp [prefixPoint, early]

/-- Every accepted host replay passes the interactive checks with the same output.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
theorem host_replay_refines : HostReplayRefines := by
  intro oracles shape shapes native members claims messages challenges unused output data accepted
  unfold runHost at accepted
  obtain ⟨weights, rest, drawn, accepted⟩ := runReplay_bind_ok accepted
  obtain ⟨⟨finalClaim, point⟩, afterRounds, replay, accepted⟩ := runReplay_bind_ok accepted
  obtain ⟨consumed, checks, last, evaluated, passed⟩ := scheduled_replay
    (bound := hostDegreeBound shape shapes)
    (degreeLeftOf_le _ (fun i => Finset.le_sup (Finset.mem_univ i))) replay
    (hostInitialStatement native members weights).1 [] data

  dsimp only at accepted
  split at accepted
  case isFalse => cases accepted
  rename_i deferrals
  split at accepted
  case isFalse => cases accepted
  rename_i terminal
  obtain ⟨_, _, absorb, accepted⟩ := runReplay_bind_ok accepted
  rw [replay_absorb_outputs] at absorb
  cases absorb
  obtain ⟨_, _, outputs, returned⟩ := runReplay_bind_ok accepted
  rw [replay_absorb_outputs] at outputs
  cases outputs
  cases returned

  refine ⟨by rw [drawRoundPoint_consumes drawn, consumed, List.append_assoc], ?_⟩
  dsimp only [hostProtocol, hostTranscript]
  erw [eval_batch claims weights data]
  dsimp only
  erw [Choreo.eval_bind, evaluated]
  dsimp only
  rw [List.nil_append, pointOfChallenges_ofFn]
  refine ⟨List.forall_mem_append.mpr ⟨passed, ?_⟩, rfl⟩
  refine List.forall_mem_cons.mpr ⟨decide_eq_true deferrals, ?_⟩
  exact List.forall_mem_cons.mpr ⟨decide_eq_true terminal, fun _ h => nomatch h⟩

/-- Every accepted prefix replay leaves the same pending claim as the interactive protocol.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
theorem prefix_replay_refines : PrefixReplayRefines := by
  intro oracles shape shapes native members exit claims messages challenges unused output data accepted
  unfold runPrefix at accepted
  dsimp only at accepted
  split at accepted
  case isFalse => cases accepted
  rename_i valid
  obtain ⟨weights, rest, drawn, accepted⟩ := runReplay_bind_ok accepted
  obtain ⟨⟨prefixClaim, head⟩, afterHead, headReplay, accepted⟩ := runReplay_bind_ok accepted
  dsimp only at accepted
  obtain ⟨_, _, absorb, accepted⟩ := runReplay_bind_ok accepted
  cases absorb
  obtain ⟨⟨finalClaim, tail⟩, afterTail, tailReplay, accepted⟩ := runReplay_bind_ok accepted
  dsimp only at accepted
  split at accepted
  case isFalse => cases accepted
  rename_i terminal
  obtain ⟨_, _, outputs, returned⟩ := runReplay_bind_ok accepted
  rw [replay_absorb_outputs] at outputs
  cases outputs
  cases returned

  obtain ⟨consumedHead, headChecks, headLast, headEval, headPassed⟩ := scheduled_replay
    (bound := Finset.univ.sup (prefixDegreeSchedule shape shapes exit))
    (degreeLeftOf_le _ (fun i => Finset.le_sup (Finset.mem_univ i))) headReplay
    (fun d => boundedInput _ (prefixHeadPolynomial native members exit weights d)) [] data
  obtain ⟨consumedTail, tailChecks, tailLast, tailEval, tailPassed⟩ := scheduled_replay
    (bound := nativeMaxDegree shape) (degreeLeftOf_le _ (fun _ => le_rfl)) tailReplay
    (fun d => boundedInput _ (prefixTailPolynomial native shapes exit weights head d)) [] data
  obtain ⟨first, second, joined⟩ := prefixPoint_blocks valid.2.2.2.2 head tail

  refine ⟨valid.1, rfl, ?_, ?_⟩
  · rw [drawRoundPoint_consumes drawn, consumedHead, consumedTail, joined,
      List.append_assoc, List.append_assoc]
  · dsimp only [prefixProtocol, prefixTranscript]
    erw [first, second, eval_batch claims weights data]
    dsimp only
    erw [Choreo.eval_bind, headEval]
    dsimp only
    rw [List.nil_append, pointOfChallenges_ofFn]
    simp only [Choreo.withInputOracles, Choreo.eval]
    erw [Choreo.eval_bind, tailEval]
    dsimp only
    rw [List.nil_append, pointOfChallenges_ofFn]
    refine ⟨List.forall_mem_append.mpr ⟨headPassed, List.forall_mem_append.mpr
      ⟨tailPassed, ?_⟩⟩, rfl⟩
    refine List.forall_mem_cons.mpr ⟨decide_eq_true valid.2, ?_⟩
    exact List.forall_mem_cons.mpr ⟨decide_eq_true terminal, fun _ h => nomatch h⟩

end BinaryJoltQed.Piop.Integer
