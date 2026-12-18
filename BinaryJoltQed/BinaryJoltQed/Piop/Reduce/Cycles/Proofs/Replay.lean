import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Reduce.Cycles.Statements
import BinaryJoltQed.Piop.CubicRounds

/-!
# Replay of a constant-degree host without additional members

With a constant round degree and no hosted members, replay reduces the terminal check to the
weighted sum of the native terms.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive Interaction Sumcheck Hosted
open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages
open private decompress_eq_decode evaluate_coefficients from BinaryJoltQed.Piop.CubicRounds

/-- At full degree the scheduled decoder reads every transmitted coefficient. -/
private theorem scheduled_decode {D bound d : ℕ} [NeZero D] (hb : bound = D) (hd : d = D)
    (claim : F128) (message : CompressedRound D) (r : F128) :
    Impl.Representation.evaluate F128 bound
      ((scheduledCodec bound d).decode (Rule.grid ![0, 1]) claim
        (fun i => message.coeffs.toArray.getD i.val 0)) r =
      eval (decompress claim message) r := by
  subst bound d
  have hcoeff : (fun i : Fin D =>
      if _ : i.val < D then message.coeffs.toArray.getD i.val 0 else 0) =
      (fun i : Fin D => message.coeffs[i]) := by
    funext i
    simp [Array.getD_eq_getD_getElem?, i.isLt]
  change Impl.Representation.evaluate F128 D ((Codec.omitCoeff 1).decode
    (Rule.grid ![0, 1]) claim (fun i : Fin D =>
      if _ : i.val < D then message.coeffs.toArray.getD i.val 0 else 0)) r = _
  rw [hcoeff, ← decompress_eq_decode, evaluate_coefficients]

/-- The executable recurrence gives every check and the recorded point of the host loop. -/
private theorem scheduled_replay {D bound n : ℕ} [NeZero D] (O : OracleBundle)
    (hb : bound = D) (schedule : ℕ → ℕ) (hd : ∀ k < n, schedule k = D)
    (statement : (symbolicSummand O bound).Stmt n) (prior : List F128) (data : O.Data)
    (messages : Fin n → CompressedRound D) (challenges : Fin n → F128)
    (chain : Fin (n + 1) → F128)
    (step : ∀ i : Fin n, chain i.succ =
      eval (decompress (chain i.castSucc) (messages i)) (challenges i)) :
    ∃ finalStatement : (symbolicSummand O bound).Stmt 0,
      (scheduledSumcheck (symbolicSummand O bound).recordChallenges schedule n Unit
        (chain 0, statement, prior)).eval data
          (scheduledRoundsTranscript schedule n messages challenges) =
        (List.replicate n ⟨"sum", true⟩,
          (chain (Fin.last n), finalStatement, prior ++ List.ofFn challenges), data) := by
  induction n generalizing prior with
  | zero => exact ⟨statement, by simp only [List.ofFn_zero, List.append_nil]; rfl⟩
  | succ n ih =>
    let S := (symbolicSummand O bound).recordChallenges
    let round := S.roundWith ![0, 1] (scheduledCodec bound (schedule n)) n Unit
      (chain 0, statement, prior)
    let first : OracleTranscript (scheduledCodec bound (schedule n)).roundProtocolSpec :=
      ⟨fun i => (messages 0).coeffs.toArray.getD i.val 0, challenges 0, ⟨⟩⟩
    have hround : round.eval data first =
        ([⟨"sum", true⟩], (Fin.tail chain 0, (symbolicSummand O bound).fixStmt
          (challenges 0) statement, prior ++ [challenges 0]), data) := by
      unfold round first
      erw [Summand.eval_roundWith, Summand.eval_round]
      simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
        scheduled_decode hb (hd n (by omega)), decompress_endpoints, decide_true]
      erw [← step 0]
      rfl
    have hbind := Choreo.eval_bind round (scheduledSumcheck S schedule n Unit) data first
      (scheduledRoundsTranscript schedule n (Fin.tail messages) (Fin.tail challenges))
    rw [hround] at hbind
    obtain ⟨last, htail⟩ := ih (fun k hk => hd k (by omega))
      ((symbolicSummand O bound).fixStmt (challenges 0) statement) (prior ++ [challenges 0])
      (Fin.tail messages) (Fin.tail challenges) (Fin.tail chain) (fun i => step i.succ)
    refine ⟨last, ?_⟩
    erw [hbind]
    dsimp only
    erw [htail]
    simp only [List.replicate_succ, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

variable {O : OracleBundle} {shape : NativeShape}

/-- A full native window has no idle coordinates. -/
theorem tailPoint_self {n : ℕ} (r : Fin n → F128) : tailPoint n r = r := by
  funext i
  simp [tailPoint, i.isLt]

/-- The native terms have scale one and use the whole round point. -/
private theorem native_terminal (native : NativePart O shape) (members : HostedMembers O [])
    (β : Fin (shape.claimCount + 0) → F128) (r : Fin shape.rounds → F128)
    (C : Fin shape.valueCount → F128) :
    expectedFinalValue native members β r C (fun i => i.elim0) =
      ∑ i, nativeWeight (shape := shape) (shapes := []) β i * native.term r C i := by
  have : IsEmpty (Fin ([] : List MemberShape).length) := inferInstanceAs (IsEmpty (Fin 0))
  unfold expectedFinalValue
  rw [Finset.sum_of_isEmpty (ι := Fin ([] : List MemberShape).length), add_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  change nativeWeight (shape := shape) (shapes := []) β i *
    idleScale (shape.rounds - shape.rounds) r * native.term (tailPoint shape.rounds r) C i = _
  simp [idleScale, tailPoint_self]

/-- Without members, the only nontrivial check is the native weighted terminal. -/
theorem replay_host {D : ℕ} [NeZero D] (native : NativePart O shape)
    (members : HostedMembers O []) (hd : ∀ i, shape.degrees i = D)
    (claims β : Fin (shape.claimCount + 0) → F128) (data : O.Data)
    (messages : Vector (CompressedRound D) shape.rounds) (rs : Vector F128 shape.rounds)
    (C : Fin shape.valueCount → F128) :
    let transcript : OracleTranscript (hostProtocolSpec shape []) := Generic.Transcript.append
        (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + ([] : List MemberShape).length) → F128))
        (fun _ => PFunctor.FreeM.append (hostRoundsProtocolSpec shape []) fun _ =>
          hostTerminalProtocolSpec shape [])
        ⟨β, ⟨⟩⟩
        (Generic.Transcript.append (hostRoundsProtocolSpec shape [])
          (fun _ => hostTerminalProtocolSpec shape [])
          (scheduledRoundsTranscript _ shape.rounds (fun i => messages[i]) (fun i => rs[i]))
          ⟨C, fun member => member.elim0, ⟨⟩⟩)
    let result := (hostProtocol native members claims).eval data transcript
    ((∀ check ∈ result.1, check.holds = true) ↔
      claimChain (β ⬝ᵥ claims) messages rs (Fin.last _) =
        ∑ i, nativeWeight (shape := shape) (shapes := []) β i * native.term (pointOf rs) C i) ∧
      result.2 = ((pointOf rs, β, C, fun member => member.elim0, none), data) := by
  have hdeg (i : Fin (hostRounds shape [])) : degreeSchedule shape [] i = D := by
    have hi : i.val < shape.rounds := i.isLt
    simp [degreeSchedule, paddedDegree, hostRounds, hi, hd]
  have hbound : hostDegreeBound shape [] = D := by
    have : Nonempty (Fin (hostRounds shape [])) := ⟨⟨0, shape.rounds_pos⟩⟩
    unfold hostDegreeBound
    rw [show degreeSchedule shape [] = fun _ => D from funext hdeg, Finset.sup_const Finset.univ_nonempty]
  have hleft (k : ℕ) (hk : k < shape.rounds) :
      degreeLeftOf (degreeSchedule shape []) k = D := by
    rw [degreeLeftOf, dite_eq_left (show k < hostRounds shape [] from hk), hdeg]
  obtain ⟨last, hrounds⟩ := scheduled_replay O hbound _ hleft
    (hostInitialStatement native members β).1 [] data (fun i => messages[i]) (pointOf rs)
    (claimChain (β ⬝ᵥ claims) messages rs) (claimChain_succ _ _ _)
  rw [claimChain_zero, List.nil_append] at hrounds
  have hpoint : pointOfChallenges (hostRounds shape []) (List.ofFn (pointOf rs)) = pointOf rs := by
    funext i
    have hi : i.val < shape.rounds := i.isLt
    simp [pointOfChallenges, List.getD_eq_getElem?_getD, hi]
    rfl
  dsimp only [hostProtocol]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind, hrounds]
  dsimp only
  rw [hpoint]
  refine ⟨?_, rfl⟩
  let finalClaim := claimChain (β ⬝ᵥ claims) messages rs (Fin.last _)
  let terminal := expectedFinalValue native members β (pointOf rs) C (fun i => i.elim0)
  change (∀ check ∈ (List.replicate shape.rounds ⟨"sum", true⟩ ++
    [⟨"at most one deferral", true⟩,
      ⟨"hosted terminal", decide ((none : Option (Fin 0)).isSome ∨ finalClaim = terminal)⟩] :
        List Choreo.VerifierCheck), check.holds = true) ↔ _
  have hterminal : terminal = ∑ i, nativeWeight (shape := shape) (shapes := []) β i *
      native.term (pointOf rs) C i := by
    exact native_terminal native members β (pointOf rs) C
  rw [List.forall_mem_append, List.forall_mem_cons, List.forall_mem_singleton]
  simp [List.mem_replicate, hterminal, finalClaim]

end BinaryJoltQed.Piop.Reduce.Cycles
