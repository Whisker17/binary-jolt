import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Host

/-!
# Preservation of the host oracles and interpretation of the residual

The host preserves the oracle data, and its output claims are equivalent to the projected cycle
claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive Interaction Hosted Sumcheck PFunctor FreeM
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {O : OracleBundle} {admitted : Admitted} {view : TableView admitted O}
  {shape : BatchShape admitted}

/-- Each symbolic round fixes a variable in the statement and preserves the oracle bundle. -/
private theorem scheduled_data (bound : ℕ) (schedule : ℕ → ℕ) (n : ℕ)
    (claim : F128 × (symbolicSummand O bound).recordChallenges.Stmt n)
    (data : O.Data) (tr : OracleTranscript (scheduledSumcheckProtocolSpec bound schedule n)) :
    ((scheduledSumcheck (symbolicSummand O bound).recordChallenges schedule n Unit claim).eval
      data tr).2.2 = data := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨msg, r, tail⟩ := tr
    let S := (symbolicSummand O bound).recordChallenges
    let round := S.roundWith ![0, 1] (scheduledCodec bound (schedule n)) n Unit claim
    let first : OracleTranscript (scheduledCodec bound (schedule n)).roundProtocolSpec :=
      ⟨msg, r, ⟨⟩⟩
    have step := Choreo.eval_bind round (scheduledSumcheck S schedule n Unit) data first tail
    erw [step]
    exact ih (round.eval data first).2.1 tail

/-- A host returns its input oracles unchanged, including the attached public context. -/
theorem host_data {s : NativeShape} {ss : List MemberShape} (native : NativePart O s)
    (members : HostedMembers O ss) (claims : Fin (s.claimCount + ss.length) → F128)
    (data : O.Data) (tr : OracleTranscript (hostProtocolSpec s ss)) :
    ((hostProtocol native members claims).eval data tr).2.2 = data := by
  let p := Batching.combineClaimsProtocolSpec (Fin (s.claimCount + ss.length) → F128)
  let q := FreeM.append (hostRoundsProtocolSpec s ss) fun _ => hostTerminalProtocolSpec s ss
  obtain ⟨first, rest, rfl⟩ : ∃ first : OracleTranscript p, ∃ rest : OracleTranscript q,
      tr = Generic.Transcript.append p (fun _ => q) first rest :=
    ⟨_, _, (Generic.Transcript.append_split p (fun _ => q) tr).symm⟩
  obtain ⟨weights, ⟨⟩⟩ := first
  obtain ⟨loop, last, rfl⟩ : ∃ loop : OracleTranscript (hostRoundsProtocolSpec s ss),
      ∃ last : OracleTranscript (hostTerminalProtocolSpec s ss),
      rest = Generic.Transcript.append (hostRoundsProtocolSpec s ss)
        (fun _ => hostTerminalProtocolSpec s ss) loop last :=
    ⟨_, _, (Generic.Transcript.append_split _ _ rest).symm⟩
  obtain ⟨cols, reports, ⟨⟩⟩ := last
  dsimp only [hostProtocol]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind]
  exact scheduled_data (O := O) (hostDegreeBound s ss) (degreeLeftOf (degreeSchedule s ss))
    (hostRounds s ss) (weights ⬝ᵥ claims, hostInitialStatement native members weights) data loop

/-- Expose the Boolean choice before eliminating the dependent list of members. -/
private def membersFor (view : TableView admitted O) (count : ℕ) (b : Bool) :
    HostedMembers (HostOracle view count) (if b then [familyShape admitted] else []) := by
  split
  · exact Integer.Bridge.singleMember (familyMember view count)
  · exact noMembers

/-- The configured members specialize the two possible lists. -/
private theorem members_eq (view : TableView admitted O) (shape : BatchShape admitted) :
    familyMembers view shape = membersFor view (familySize shape) (familyDeferred view shape) := rfl

/-- The final projection drops the empty member reports and attaches the residual's weight. -/
def cycleOutput (input : ConfiguredInput view shape) (c : MemberCoefficients shape)
    (host : HostOutput (nativeShape view shape) (familyShapes view shape)) :
    CyclesOutput view shape :=
  ⟨tailPoint admitted.logT host.1, host.2.2.1,
    familyEndpointOf (input.family, c.2.2.2.2) host.2.1 host.1 host.2.2.2.2⟩

/-- With its public context attached, the host asserts exactly the projected cycle claims. -/
theorem output_iff (input : ConfiguredInput view shape) (c : MemberCoefficients shape)
    (data : O.Data) (host : HostOutput (nativeShape view shape) (familyShapes view shape)) :
    (host, data, input.family, c.2.2.2.2) ∈
      hostOutputLanguage (nativePart view shape input c) (familyMembers view shape) ↔
    (cycleOutput input c host, data) ∈ outputLanguage view shape := by
  simp only [hostOutputLanguage, outputLanguage, Set.mem_ofPred_eq, cycleOutput, familyEndpointOf]
  revert host
  rw [members_eq]
  unfold familyShapes
  generalize familyDeferred view shape = b
  cases b
  · intro host
    refine and_congr_right fun _ => ?_
    have hempty : IsEmpty (Fin ([] : List MemberShape).length) := inferInstanceAs (IsEmpty (Fin 0))
    change (_ ∧ host.2.2.2.2 = none) ↔ _
    cases h : host.2.2.2.2 <;> simp
  · intro host
    refine and_congr_right fun _ => ?_
    have hdef : deferredMember [familyShape admitted] = some (0 : Fin 1) := rfl
    erw [hdef]
    have hreports : ∀ i : Fin [familyShape admitted].length,
        Subsingleton (Fin ([familyShape admitted].get i).outputCount → F128) := by
      intro i
      rw [Fin.eq_zero i]
      exact inferInstanceAs (Subsingleton (Fin 0 → F128))
    refine (and_iff_right (fun i => (hreports i).allEq _ _)).trans ?_
    cases h : host.2.2.2.2 with
    | none => simp
    | some u =>
      simp only [Option.map_some, Option.isSome_some, true_and, Option.getD_some,
        Option.some.injEq, Option.mem_def, forall_eq']
      change u = _ * MvPolynomial.eval (tailPoint admitted.logT host.1)
        (Integer.Bridge.boundedPolynomial 2
          (familyPolynomial view input.family c.2.2.2.2 data)) ↔ _
      rw [bounded_family _ _ _ le_rfl, eval_family]

/-- A hosted family supplies one cube identity precisely when it defers. -/
theorem deferred_input_iff (input : ConfiguredInput view shape) (c : MemberCoefficients shape)
    (data : O.Data) :
    (∀ i, familyInput input.family c.2.2.2.2 = cubeSum
      (((familyMembers view shape) i).summand (data, input.family, c.2.2.2.2))) ↔
    (familyDeferred view shape = true →
      familyInput input.family c.2.2.2.2 =
        cubeSum (familyPolynomial view input.family c.2.2.2.2 data)) := by
  rw [members_eq]
  unfold familyShapes
  generalize familyDeferred view shape = b
  cases b
  · exact iff_of_true (fun i => Fin.elim0 i) (by simp)
  · simp only [true_implies]
    have h (i : Fin 1) :
        cubeSum ((Integer.Bridge.singleMember (familyMember view (familySize shape)) i).summand
          (data, input.family, c.2.2.2.2)) =
        cubeSum (familyPolynomial view input.family c.2.2.2.2 data) := by
      rw [Fin.eq_zero i]
      exact congrArg cubeSum (bounded_family _ _ _ le_rfl)
    exact ⟨fun ha => (ha (0 : Fin 1)).trans (h 0), fun ha i => ha.trans (h i).symm⟩

end BinaryJoltQed.Piop.Reduce.Cycles
