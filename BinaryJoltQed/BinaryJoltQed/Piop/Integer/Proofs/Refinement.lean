import BinaryJoltQed.Piop.Integer.Proofs.ReplayBytes
import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Prefix
import BinaryJoltQed.Piop.Integer.Statements

/-!
# Proofs of the refinement statements of the integer front

Rust's front and the ideal front run the same modular script after choosing the same prime.
The replay and the script check the same words and claims. Replay consumes exactly the
sampler's prefix and the four vectors of wide draws. Without Xbigint, the proof carries
a front precisely when the M capacity is positive.

## Main statements

* `bitzFront_eval_agrees_ideal`: `BitzFrontEvalAgreesIdeal`.
* `arithmeticFront_present_iff_reserved`: `ArithmeticFrontPresentIffReserved`.
* `bitzFront_replay_refines`: `BitzFrontReplayRefines`.
* `bitzFront_replay_complete`: `BitzFrontReplayComplete`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction Verifier Verifier.Stages.Arithmetic
open Choreo (VerifierCheck)

/-- A loop with one check per round evaluates along the given states, then runs its tail. -/
private theorem evalRounds {T : ℕ → Type} {B : OracleBundle} {O : Type}
    {p : OracleProtocolSpec} {n : ℕ} (data : B.Data)
    (states : (k : ℕ) → k ≤ n → T k) (checks : Fin n → VerifierCheck)
    (body : (i : Fin n) → Choreo.OracleScript (T i) B (T (i + 1)) B p)
    (trs : Fin n → OracleTranscript p)
    (step : ∀ i : Fin n, (body i (states i i.isLt.le)).eval data (trs i) =
      ([checks i], states (i + 1) i.isLt, data))
    {q : OracleProtocolSpec} (tail : Choreo.OracleScript (T n) B O B q) (tr : OracleTranscript q) :
    (Choreo.repeatUp (T := T) (B := fun _ => B) (W := fun _ => Unit)
      (p := fun _ => p) n body tail (states 0 (Nat.zero_le _))).eval data
        (repeatTranscript (fun _ => p) n trs tr) =
      let result := (tail (states n le_rfl)).eval data tr
      (List.ofFn checks ++ result.1, result.2) := by
  induction n generalizing q with
  | zero => rfl
  | succ n ih =>
    rw [Choreo.repeatUp_succ, repeatTranscript]
    erw [ih (fun k hk => states k (Nat.le_succ_of_le hk)) (fun i => checks i.castSucc)
        _ _ (fun i => step i.castSucc)]
    dsimp only
    erw [Choreo.eval_bind, step (Fin.last n)]
    rw [List.ofFn_succ' checks, List.concat_eq_append, List.append_assoc]
    rfl

/-- The joint draw also returns its supplied vector when the transcript has no moves. -/
private theorem evalJoint (bundle : OracleBundle) (data : bundle.Data) (prime n : ℕ)
    (joint : Fin n → WideDraw) :
    (drawJointOn bundle n prime).eval data (jointTranscript n joint) =
      ([], (prime, joint), data) := by
  cases n with
  | zero =>
    rw [show joint = Fin.elim0 by funext i; exact Fin.elim0 i]
    rfl
  | succ => rfl

/-- The sampled source records its success flag before passing the modulus to the front. -/
private theorem evalSampled (B : OracleBundle) (data : B.Data) (interval : SamplingInterval)
    (work : SamplerWork) (draws : RawDraws) :
    (choosePrimeOn B (.sampled interval work) ()).eval data ⟨draws, ⟨⟩⟩ =
      ([⟨"prime sampled", (drawPrime interval work draws).toOption.isSome⟩],
        sampledPrime interval work draws, data) := by
  rfl

/-- An ideal draw passes the prime to the modular front without a check. -/
private theorem evalIdeal (B : OracleBundle) (data : B.Data) (interval : SamplingInterval)
    (prime : AllowedPrime interval) :
    (chooseIdealPrimeOn B interval ()).eval data ⟨prime, ⟨⟩⟩ = ([], prime.val, data) := rfl

/-- Rust's front and the ideal front agree once the prime is fixed. -/
theorem bitzFront_eval_agrees_ideal : BitzFrontEvalAgreesIdeal := by
  intro system interval work draws prime sampled bits rest
  dsimp only [bitzFront, bitzFrontOn, idealBitzFront, idealBitzFrontOn]
  erw [Choreo.eval_bind, Choreo.eval_bind]
  erw [evalSampled, evalIdeal]
  simp only [sampledPrime, sampled, Except.toOption, Option.getD, Option.isSome,
    List.nil_append, List.singleton_append, List.forall_mem_cons, true_and, iff_self, and_self]

/-- The M capacity determines whether the verifier reads a front.
`crates/binary-jolt-verifier/src/bitz/front.rs::plan` -/
theorem arithmeticFront_present_iff_reserved : ArithmeticFrontPresentIffReserved := by
  intro reserved front
  unfold ReservedFront.toOption When.toOption
  split <;> simp_all

/-- The claim after the first `k` steps of an indexed left fold. -/
private def foldPrefix {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α)
    (k : ℕ) (hk : k ≤ n) : α :=
  (List.ofFn (Fin.castLE hk)).foldl step initial

/-- Extending a prefix by one applies the next step to the previous claim. -/
private theorem foldPrefix_step {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α)
    (i : Fin n) :
    foldPrefix initial step (i + 1) i.isLt = step (foldPrefix initial step i i.isLt.le) i := by
  unfold foldPrefix
  rw [List.ofFn_succ', List.concat_eq_append, List.foldl_append]
  rfl

/-- At full length the prefix fold visits every index in order. -/
private theorem foldPrefix_full {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α) :
    foldPrefix initial step n le_rfl = (List.finRange n).foldl step initial := by
  rw [← List.ofFn_id]
  rfl

/-- Appending the next challenge extends the restriction of the challenge vector. -/
private theorem snocPrefix {n : ℕ} {α : Type} (f : Fin n → α) (i : Fin n) :
    Fin.snoc (fun j : Fin i => f (j.castLE i.isLt.le)) (f i) =
      fun j : Fin (i + 1) => f (j.castLE i.isLt) :=
  Fin.snoc_init_self (α := fun _ => α) (fun j : Fin (i + 1) => f (j.castLE i.isLt))

section Modular

variable {system : IntegerSystem} (prime : ℕ) (messages : FrontMessages system)
  (draws : FrontDraws system)

/-- The check performed on the two words before each round challenge. -/
private def wordCheck (name : String) (words : Word × Word) : VerifierCheck :=
  ⟨name, decide ((decodeWord prime words.1).isSome ∧ (decodeWord prime words.2).isSome)⟩

/-- The replay's record claim and challenges restricted to the first `k` rounds. -/
private def recordStateAt (k : ℕ) (hk : k ≤ system.logRecords) : RecordRoundState system prime k :=
  let start := initialRecordState system prime draws.joint
  let step := fun claim (i : Fin system.logRecords) =>
    let a := decodeWordOrZero prime (messages.recordRounds i).1
    let b := decodeWordOrZero prime (messages.recordRounds i).2
    let r := decodeWide prime (draws.recordRounds i)
    claim - start.recordPoint i * (a + b) + a * r + b * r ^ 2
  ⟨start.recordPoint, start.equationWeight, foldPrefix 0 step k hk,
    fun i => decodeWide prime (draws.recordRounds (i.castLE hk))⟩

/-- The replay's bit claim and challenges restricted to the first `k` rounds. -/
private def bitStateAt (k : ℕ) (hk : k ≤ system.logBits) : BitRoundState system prime k :=
  let start := initialBitState system (fun i => decodeWide prime (draws.recordRounds i))
    (fun e side => decodeWordOrZero prime (messages.claims e side)) draws.weights
  let step := fun claim (i : Fin system.logBits) =>
    let a := decodeWordOrZero prime (messages.bitRounds i).1
    let b := decodeWordOrZero prime (messages.bitRounds i).2
    let r := decodeWide prime (draws.bitRounds i)
    a + (claim - 2 * a - b) * r + b * r ^ 2
  ⟨start.recordPoint, start.claimWeight, foldPrefix start.claim step k hk,
    fun i => decodeWide prime (draws.bitRounds (i.castLE hk))⟩

/-- The record round checks its two words and extends the replay state by one step. -/
private theorem recordStep (bits : (integerBitsOracle system).Data) (i : Fin system.logRecords) :
    (recordRound system prime i (recordStateAt prime messages draws i i.isLt.le)).eval bits
      ⟨(messages.recordRounds i).1, (messages.recordRounds i).2, draws.recordRounds i, ⟨⟩⟩ =
      ([wordCheck prime "canonical record round words" (messages.recordRounds i)],
        recordStateAt prime messages draws (i + 1) i.isLt, bits) := by
  suffices nextRecordState system i (recordStateAt prime messages draws i i.isLt.le)
      (messages.recordRounds i).1 (messages.recordRounds i).2 (draws.recordRounds i) =
      recordStateAt prime messages draws (i + 1) i.isLt by rw [← this]; rfl
  dsimp only [nextRecordState, recordStateAt]
  rw [foldPrefix_step, snocPrefix (fun j => decodeWide prime (draws.recordRounds j)) i]

/-- The bit round checks its two words and extends the replay state by one step. -/
private theorem bitStep (bits : (integerBitsOracle system).Data) (i : Fin system.logBits) :
    (bitRound system prime i (bitStateAt prime messages draws i i.isLt.le)).eval bits
      ⟨(messages.bitRounds i).1, (messages.bitRounds i).2, draws.bitRounds i, ⟨⟩⟩ =
      ([wordCheck prime "canonical bit round words" (messages.bitRounds i)],
        bitStateAt prime messages draws (i + 1) i.isLt, bits) := by
  suffices nextBitState system i (bitStateAt prime messages draws i i.isLt.le)
      (messages.bitRounds i).1 (messages.bitRounds i).2 (draws.bitRounds i) =
      bitStateAt prime messages draws (i + 1) i.isLt by rw [← this]; rfl
  dsimp only [nextBitState, bitStateAt]
  rw [foldPrefix_step, snocPrefix (fun j => decodeWide prime (draws.bitRounds j)) i]

/-- The two terminal equations and the four groups of canonical word checks. -/
private def modularChecks : Prop :=
  let outer := recordStateAt prime messages draws _ le_rfl
  let inner := bitStateAt prime messages draws _ le_rfl
  let claims := fun e side => decodeWordOrZero prime (messages.claims e side)
  (∀ i, (wordCheck prime "canonical record round words" (messages.recordRounds i)).holds) ∧
  (∀ e side, (decodeWord prime (messages.claims e side)).isSome) ∧
  outer.claim = ∑ e, outer.equationWeight e *
    (claims e .left * claims e .right - claims e .output) ∧
  (∀ i, (wordCheck prime "canonical bit round words" (messages.bitRounds i)).holds) ∧
  (decodeWord prime messages.value).isSome ∧
  inner.claim = queryWeightAt system inner inner.challenges * decodeWordOrZero prime messages.value

/-- The final query consists of the decoded bit challenges and the prover's value. -/
private def finalQuery : BitQuery system :=
  ⟨prime, fun i => decodeWide prime (draws.bitRounds i), decodeWordOrZero prime messages.value⟩

/-- Evaluating the transcript checks both prefix folds and returns the bit query. -/
private theorem evalModular (bits : (integerBitsOracle system).Data) :
    let out := (modularFront system prime).eval bits (modularFrontTranscript system messages draws)
    ((∀ check ∈ out.1, check.holds = true) ↔ modularChecks prime messages draws) ∧
      out.2 = (finalQuery prime messages draws, bits) := by
  have recordStart : initialRecordState system prime draws.joint =
      recordStateAt prime messages draws 0 (Nat.zero_le _) := by
    unfold initialRecordState recordStateAt
    congr 1
    exact Subsingleton.elim _ _
  have bitStart : initialBitState system
      (recordStateAt prime messages draws _ le_rfl).challenges
      (fun e side => decodeWordOrZero prime (messages.claims e side)) draws.weights =
      bitStateAt prime messages draws 0 (Nat.zero_le _) := by
    dsimp only [bitStateAt, initialBitState]
    congr 1
    exact Subsingleton.elim _ _
  dsimp only [modularFront, modularFrontOn, modularFrontTranscript]
  erw [Choreo.eval_bind, evalJoint]
  dsimp only
  erw [recordStart, evalRounds (B := integerBitsOracle system) bits
    (recordStateAt prime messages draws) _ (recordRound system prime) _
    (recordStep prime messages draws bits)]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval, Choreo.eval_check, Choreo.eval_check, Choreo.eval]
  erw [bitStart, evalRounds (B := integerBitsOracle system) bits
    (bitStateAt prime messages draws) _ (bitRound system prime) _
    (bitStep prime messages draws bits)]
  refine ⟨?_, rfl⟩
  simp only [List.nil_append, List.forall_mem_append, List.forall_mem_ofFn_iff,
    List.forall_mem_cons, decide_eq_true_eq, modularChecks]
  iterate 4 apply and_congr_right'
  let inner := bitStateAt prime messages draws _ le_rfl
  change (∀ check ∈ ([⟨"canonical value word", decide ((decodeWord prime messages.value).isSome = true)⟩,
    ⟨"inner check", decide (inner.claim = queryWeightAt system inner inner.challenges *
      decodeWordOrZero prime messages.value)⟩] : List VerifierCheck), check.holds = true) ↔ _
  simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true,
    decide_eq_true_eq, inner]

/-- Each successful check leaves the byte stream intact for the remaining replay. -/
private theorem check_bind_iff {α : Type} (name : ReplayFailure) (condition : Prop) [Decidable condition]
    (next : Unit → Replay α) (stream rest : List (Fin 256)) (result : α) :
    (checkReplay name condition >>= next).run stream = .ok (result, rest) ↔
      condition ∧ (next ()).run stream = .ok (result, rest) := by
  unfold checkReplay
  split
  · rename_i holds
    rw [and_iff_right holds]
    rfl
  · rename_i fails
    exact ⟨(fun h => nomatch h), fun h => (fails h.1).elim⟩

/-- The next vector and the suffix determine the complete input to a vector squeeze. -/
private theorem vector_bind_iff {α : Type} (n : ℕ) (next : (Fin n → WideDraw) → Replay α)
    (stream rest : List (Fin 256)) (result : α) :
    (squeezeWideVector n >>= next).run stream = .ok (result, rest) ↔
      ∃ v remaining, stream = encodeWideDraws (List.ofFn v) ++ remaining ∧
        (next v).run remaining = .ok (result, rest) := by
  simp only [replay_bind_ok_iff, squeezeWideVector_ok]

/-- The round checks leave the suffix after the accepted challenge vector.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
private theorem rounds_bind_iff {α : Type} (q : ℕ) (name : ReplayFailure) (n : ℕ)
    (words : Fin n → Word × Word) (next : (Fin n → WideDraw) → Replay α)
    (stream rest : List (Fin 256)) (result : α) :
    (replayRoundDraws q name n words (fun _ => true) >>= next).run stream = .ok (result, rest) ↔
      ∃ v remaining, ((∀ i, (decodeWord q (words i).1).isSome ∧
        (decodeWord q (words i).2).isSome) ∧ stream = encodeWideDraws (List.ofFn v) ++ remaining) ∧
        (next v).run remaining = .ok (result, rest) := by
  simp only [replay_bind_ok_iff, replayRoundDraws_ok, and_true]

/-- A successful modular replay consumes exactly the four vectors and checks both folds.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
private theorem replayModular_iff (stream unused : List (Fin 256)) (output : BitQuery system) :
    (replayModularFront system prime messages).run stream = .ok ((draws, output), unused) ↔
      stream = encodeWideDraws draws.toList ++ unused ∧ modularChecks prime messages draws ∧
      output = finalQuery prime messages draws := by
  unfold replayModularFront replayModularWith
  simp only [check_bind_iff, vector_bind_iff, rounds_bind_iff]
  simp only [modularChecks, wordCheck, decide_eq_true_eq, recordStateAt, bitStateAt, foldPrefix_full]
  constructor
  · rintro ⟨joint, s₁, h₁, rounds, s₂, ⟨records, h₂⟩, claims, outer, weights, s₃, h₃,
      bitDraws, s₄, ⟨bits, h₄⟩, value, inner, returned⟩
    cases returned
    refine ⟨?_, ⟨records, claims, outer, bits, value, inner⟩, rfl⟩
    simp only [h₁, h₂, h₃, h₄, FrontDraws.toList, encodeWideDraws, List.flatMap_append,
      List.append_assoc]
  · rintro ⟨encoded, ⟨records, claims, outer, bits, value, inner⟩, rfl⟩
    refine ⟨draws.joint, _, ?_, draws.recordRounds, _, ⟨records, rfl⟩, claims, outer,
      draws.weights, _, rfl, draws.bitRounds, unused, ⟨bits, rfl⟩, value, inner, rfl⟩
    simp only [encoded, FrontDraws.toList, encodeWideDraws, List.flatMap_append, List.append_assoc]

end Modular

/-- The prime choice as an outcome, including the case with no draws. -/
private def primeOutcome (source : PrimeSource) (raw : RawDraws) : Except SamplerAbort ℕ :=
  match source with
  | .fixed prime .. => .ok prime
  | .sampled interval work => drawPrime interval work raw

/-- Reading the current stream passes it unchanged to the continuation. -/
private theorem get_bind_run {α : Type} (next : List (Fin 256) → Replay α)
    (stream : List (Fin 256)) :
    (get >>= next).run stream = (next stream).run stream := rfl

/-- Successful sampling in replay consumes exactly the number of draws the sampler reports. -/
private theorem replaySampled_iff (interval : SamplingInterval) (work : SamplerWork)
    (stream unused : List (Fin 256)) (prime : ℕ) (ds : List (Fin (2 ^ 128))) :
    (replayPrime (.sampled interval work)).run stream = .ok ((prime, ds), unused) ↔
      let sample := runSampler interval work (rawDrawsOfStream stream)
      sample.1 = .ok prime ∧ ds.length = sample.2.drawsUsed ∧
        stream = encodeRawDraws ds ++ unused := by
  rw [replayPrime, get_bind_run]
  generalize runSampler interval work (rawDrawsOfStream stream) = sample
  obtain ⟨result, state⟩ := sample
  dsimp only
  rw [replay_bind_ok_iff]
  constructor
  · rintro ⟨consumed, rest, squeezed, returned⟩
    cases result <;> cases returned
    exact ⟨rfl, (squeezeRawDraws_ok _ _ _ _).mp squeezed⟩
  · rintro ⟨rfl, len, bytes⟩
    exact ⟨ds, unused, (squeezeRawDraws_ok _ _ _ _).mpr ⟨len, bytes⟩, rfl⟩

/-- Any padding after the raw draws of a successful replay gives the same prime. -/
private theorem replayPrime_refines (source : PrimeSource) (stream unused : List (Fin 256))
    (prime : ℕ) (ds : List (Fin (2 ^ 128))) (padding : RawDraws)
    (accepted : (replayPrime source).run stream = .ok ((prime, ds), unused)) :
    stream = encodeRawDraws ds ++ unused ∧ primeOutcome source (padRawDraws ds padding) = .ok prime := by
  cases source with
  | fixed => cases accepted; exact ⟨rfl, rfl⟩
  | sampled interval work =>
    obtain ⟨sampled, len, bytes⟩ := (replaySampled_iff interval work stream unused prime ds).mp accepted
    subst stream
    refine ⟨rfl, ?_⟩
    change (runSampler interval work (padRawDraws ds padding)).1 = .ok prime
    rw [runSampler_eq_of_prefix interval work (rawDrawsOfStream (encodeRawDraws ds ++ unused))
      (padRawDraws ds padding) ?_]
    · exact sampled
    · intro i hi
      have inBounds := hi.trans_eq len.symm
      rw [rawDrawsOfStream_encode ds unused i inBounds, padRawDraws, List.getD_eq_getElem _ _ inBounds]

/-- Replaying just the requested prefix of a successful tape leaves any suffix unread. -/
private theorem replayPrime_complete (source : PrimeSource) (raw : RawDraws) (prime : ℕ)
    (sampled : primeOutcome source raw = .ok prime) (rest : List (Fin 256)) :
    ∃ ds : List (Fin (2 ^ 128)), padRawDraws ds raw = raw ∧
      (replayPrime source).run (encodeRawDraws ds ++ rest) = .ok ((prime, ds), rest) := by
  cases source with
  | fixed => cases sampled; exact ⟨[], rfl, rfl⟩
  | sampled interval work =>
    let n := (runSampler interval work raw).2.drawsUsed
    let ds := List.ofFn fun j : Fin n =>
      if h : j.val < rawDrawCap then raw ⟨j.val, h⟩ else 0
    have len : ds.length = n := List.length_ofFn
    have atIndex (i : Fin rawDrawCap) (hi : i.val < ds.length) : ds[i.val] = raw i := by
      simp only [ds, List.getElem_ofFn, i.isLt, dite_true]
    refine ⟨ds, ?_, ?_⟩
    · funext i
      unfold padRawDraws
      by_cases hi : i.val < ds.length
      · rw [List.getD_eq_getElem _ _ hi, atIndex i hi]
      · rw [List.getD_eq_default _ _ (le_of_not_gt hi)]
    · have same := runSampler_eq_of_prefix interval work raw
        (rawDrawsOfStream (encodeRawDraws ds ++ rest)) (by
          intro i hi
          have live := hi.trans_eq len.symm
          rw [rawDrawsOfStream_encode ds rest i live, atIndex i live])
      rw [replaySampled_iff]
      dsimp only
      rw [same]
      exact ⟨sampled, len, rfl⟩

/-- The front accepts precisely when the prime choice succeeds and the modular checks pass. -/
private theorem evalFront (system : IntegerSystem) (source : PrimeSource) (raw : RawDraws)
    (messages : FrontMessages system) (draws : FrontDraws system)
    (bits : (integerBitsOracle system).Data) :
    let out := (bitzFront system source ()).eval bits
      (bitzFrontTranscript system source raw messages draws)
    ((∀ check ∈ out.1, check.holds = true) ↔
      ∃ prime, primeOutcome source raw = .ok prime ∧ modularChecks prime messages draws) ∧
      ∀ prime, primeOutcome source raw = .ok prime → out.2 = (finalQuery prime messages draws, bits) := by
  dsimp only [bitzFront, bitzFrontOn, bitzFrontTranscript]
  erw [Choreo.eval_bind]
  cases source with
  | fixed prime _ _ _ =>
    obtain ⟨checks, result⟩ := evalModular prime messages draws bits
    simp only [primeOutcome, Except.ok.injEq, exists_eq_left']
    exact ⟨checks, fun _ h => by cases h; exact result⟩
  | sampled interval work =>
    erw [evalSampled]
    dsimp only [sampledPrime, primeOutcome]
    cases sampled : drawPrime interval work raw with
    | error => simp [Except.toOption]
    | ok prime =>
      obtain ⟨checks, result⟩ := evalModular prime messages draws bits
      simp only [Except.ok.injEq, exists_eq_left', Except.toOption, Option.getD, Option.isSome,
        List.singleton_append, List.forall_mem_cons, true_and]
      exact ⟨checks, fun _ h => by cases h; exact result⟩

/-- The replay of the front refines the `protocol` script. -/
theorem bitzFront_replay_refines : BitzFrontReplayRefines := by
  intro system source messages stream unused result padding bits accepted
  unfold replayBitzFront at accepted
  obtain ⟨⟨prime, ds⟩, remaining, sampled, afterPrime⟩ := replay_bind_ok_iff.mp accepted
  obtain ⟨⟨draws, query⟩, rest, modular, returned⟩ := replay_bind_ok_iff.mp afterPrime
  cases returned
  obtain ⟨rawBytes, choice⟩ := replayPrime_refines source stream remaining prime ds padding sampled
  obtain ⟨wideBytes, checks, rfl⟩ := (replayModular_iff prime messages draws _ _ _).mp modular
  obtain ⟨decision, output⟩ := evalFront system source (padRawDraws ds padding) messages draws bits
  have resultEq := output prime choice
  refine ⟨?_, decision.mpr ⟨prime, choice, checks⟩, congrArg Prod.fst resultEq, congrArg Prod.snd resultEq⟩
  rw [rawBytes, wideBytes, List.append_assoc]

/-- The replay of the front accepts what the `protocol` script accepts. -/
theorem bitzFront_replay_complete : BitzFrontReplayComplete := by
  intro system source messages raw draws unused bits evaluation accepted
  obtain ⟨decision, output⟩ := evalFront system source raw messages draws bits
  obtain ⟨prime, choice, checks⟩ := decision.mp accepted
  obtain ⟨ds, padded, sampled⟩ := replayPrime_complete source raw prime choice
    (encodeWideDraws draws.toList ++ unused)
  have query : evaluation.2.1 = finalQuery prime messages draws := congrArg Prod.fst (output prime choice)
  refine ⟨ds, padded, ?_⟩
  rw [List.append_assoc, replayBitzFront, replay_bind_ok_iff]
  refine ⟨(prime, ds), _, sampled, replay_bind_ok_iff.mpr ?_⟩
  exact ⟨(draws, evaluation.2.1), unused,
    (replayModular_iff prime messages draws _ _ _).mpr ⟨rfl, checks, query⟩, rfl⟩

end BinaryJoltQed.Piop.Integer
