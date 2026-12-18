import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Mirror

/-!
# Restricting mirror polynomials along the host's scheduled challenges

The degree bound for each host round bounds the probability that its challenge makes a nonzero
bytecode mirror polynomial vanish.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction OracleComp MvPolynomial Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open HostComposition Hosted
open scoped ENNReal NNReal

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {B : OracleBundle} {bound n : ℕ}

/-- A single scheduled round can kill a nonzero polynomial only at a root in its head variable. -/
private theorem restrict_sound (degree : ℕ) (p : MvPolynomial (Fin (n + 1)) F128)
    (hdeg : p.degreeOf 0 ≤ degree) :
    SoundAt (p := (scheduledCodec bound degree).roundProtocolSpec)
      (fun _ => (((degree : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞))
      (p = 0) (fun tr =>
        Polynomial.eval (C (show F128 from tr.2.1)) (finSuccEquiv F128 n p) = 0) := by
  classical
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn => .messageKeep fun _ =>
    .oracleChallenge (fun x : F128 => Polynomial.eval (C x) (finSuccEquiv F128 n p) = 0)
      (fun _ => ?_) fun _ => .done fun h => h
  change Pr{let x ← $ᵗ F128}[Polynomial.eval (C x) (finSuccEquiv F128 n p) = 0] ≤
    (((degree : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)
  rw [ENNReal.coe_div (by exact_mod_cast Fintype.card_ne_zero), ENNReal.coe_natCast,
    ENNReal.coe_natCast, SampleableType.prEvent_uniformSample_le_div_iff]
  by_contra! hcard
  exact hn (eq_zero_of_degreeOf_zero_lt_card_of_eval_C_eq_zero _ (hdeg.trans_lt hcard)
    fun _ hx => (Finset.mem_filter.mp hx).2)

/-- The host records each challenge while fixing the symbolic summand on the unchanged data. -/
private abbrev Recorded (B : OracleBundle) (bound n : ℕ) :=
  F128 × (B.Data → Input F128 bound n) × List F128

/-- The scheduled loop of a symbolic summand, with the challenge list in its statement. -/
private noncomputable abbrev recordedLoop (B : OracleBundle) (bound : ℕ) (degree : ℕ → ℕ)
    (n : ℕ) : Recorded B bound n → Stage B (Recorded B bound 0)
      (scheduledSumcheckProtocolSpec bound degree n) :=
  scheduledSumcheck (symbolicSummand B bound).recordChallenges degree n Unit

/-- A vanishing test on the recorded challenges costs at most the scheduled degree per round. -/
private theorem loop_sound (degree : ℕ → ℕ) (d : B.Data) (post : List F128 → Prop)
    (x : Recorded B bound n) (p : MvPolynomial (Fin n) F128)
    (hdeg : ∀ i, p.degreeOf i ≤ degree (n - 1 - i.val))
    (hpost : ∀ y : Fin n → F128, post (x.2.2 ++ List.ofFn y) → eval y p = 0) :
    SoundAt (scheduledRbrError bound degree n) (p = 0)
      (fun tr => post (((recordedLoop B bound degree n x).eval d tr).2.1.2.2)) := by
  induction n with
  | zero =>
    refine SoundAt.direct fun tr h => ?_
    have he := hpost Fin.elim0 (by simpa using (show post x.2.2 from h))
    rw [p.eq_C_of_isEmpty, eval_C] at he
    rw [p.eq_C_of_isEmpty, he, map_zero]
  | succ k ih =>
    let round := (symbolicSummand B bound).recordChallenges.roundWith ![0, 1]
      (scheduledCodec bound (degree k)) k Unit x
    have hfirst := restrict_sound (bound := bound) (degree k) p (by simpa using hdeg 0)
    change SoundAt (errors (p := (scheduledCodec bound (degree k)).roundProtocolSpec)
      (fun _ => (((degree k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞))
      (scheduledRbrError bound degree k)) (p = 0)
      (fun tr => post (((round.bind (recordedLoop B bound degree k)).eval d tr).2.1.2.2))
    refine hfirst.append ?_
    rintro ⟨msg, r, _⟩
    change F128 at r
    let next : Recorded B bound k := (round.eval d ⟨msg, r, ()⟩).2.1
    have htail := ih next (Polynomial.eval (C r) (finSuccEquiv F128 k p))
      (fun i => (degreeOf_eval_C_finSuccEquiv p i r).trans (by
        rw [show k - 1 - i.val = k + 1 - 1 - i.succ.val by rw [Fin.val_succ]; omega]
        exact hdeg i.succ))
      (fun y hy => by
        rw [eval_comp_eval_C_finSuccEquiv]
        apply hpost
        change post ((x.2.2 ++ [r]) ++ List.ofFn y) at hy
        simpa [List.ofFn_succ] using hy)
    refine htail.mono id fun tr h => ?_
    erw [Choreo.eval_bind] at h
    exact h

/-- The scheduled rounds never replace the oracle data, even on a rejecting transcript. -/
private theorem loop_data (degree : ℕ → ℕ) (d : B.Data) (x : Recorded B bound n)
    (tr : OracleTranscript (scheduledSumcheckProtocolSpec bound degree n)) :
    ((recordedLoop B bound degree n x).eval d tr).2.2 = d := by
  induction n with
  | zero => rfl
  | succ k ih =>
    let round := (symbolicSummand B bound).recordChallenges.roundWith ![0, 1]
      (scheduledCodec bound (degree k)) k Unit x
    change ((round.bind (recordedLoop B bound degree k)).eval d tr).2.2 = d
    erw [← Generic.Transcript.append_split (scheduledCodec bound (degree k)).roundProtocolSpec
      (fun _ => scheduledSumcheckProtocolSpec bound degree k) tr, Choreo.eval_bind]
    exact ih _ _

variable {admitted : Admitted}

/-- Specializing the cycle variables and then evaluating the digit variables is joint evaluation. -/
theorem eval_mirror (bits : BitTable admitted)
    (c : Fin (Layout.constraintChunks admitted.widths).length) (r : Fin admitted.logT → F128)
    (x : Fin admitted.logKBytecode → F128) :
    eval (fun h => addressCoordinate x (chunkOffset admitted.widths c + h.val))
      (mirrorResidualAtCycle admitted bits c r) = mirrorResidualAt admitted bits c r x := by
  unfold mirrorResidualAtCycle mirrorResidualAt
  rw [map_aeval]
  have hC (z : Fin ((Layout.constraintChunks admitted.widths)[c]).2 → F128) :
      (eval z).comp (algebraMap F128 (MvPolynomial _ F128)) = RingHom.id F128 := by
    ext a : 1
    change eval z (C a) = a
    simp
  rw [hC]
  congr 2
  funext i
  cases i <;> simp

/-- The digit interval of a covered chunk fits into the bytecode address. -/
private theorem chunk_fits {w : Layout.ChunkWidths}
    (c : Fin (Layout.constraintChunks w).length) (hc : MirroredBytecodeChunk w c) :
    chunkOffset w c + ((Layout.constraintChunks w)[c]).2 ≤ w.bytecode.sum := by
  have hlen : c.val < (Layout.bytecodeChunks w).length := by
    simpa [Layout.bytecodeChunks] using hc.1
  have hwidths : (Layout.bytecodeChunks w).map Prod.snd = w.bytecode := by
    simp [Layout.bytecodeChunks, Function.comp_def]
  have hsum := congrArg List.sum hwidths
  rw [← hsum, ← List.take_append_drop (c.val + 1) (Layout.bytecodeChunks w),
    List.map_append, List.sum_append, List.take_succ_eq_append_getElem hlen,
    List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]
  change ((List.take c.val (Layout.constraintChunks w)).map Prod.snd).sum +
    (Layout.constraintChunks w)[c.val].2 ≤ _
  have hlen' : c.val < (Layout.bytecodeChunks w ++ Layout.ramChunks w).length :=
    by simp; omega
  unfold Layout.constraintChunks
  rw [List.take_append_of_le_length hlen'.le, List.take_append_of_le_length hlen.le,
    List.getElem_append_left hlen', List.getElem_append_left hlen]
  exact Nat.le_add_right _ _

section Host

variable {shape : NativeShape} {shapes : List MemberShape}
  (part : NativePart B shape) (members : HostedMembers B shapes)
  (claims : Fin (shape.claimCount + shapes.length) → F128) (data : B.Data)

/-- Neither batching nor the scheduled rounds nor the final reports change the shared oracles. -/
theorem host_data (tr : OracleTranscript (hostProtocolSpec shape shapes)) :
    ((hostProtocol part members claims).eval data tr).2.2 = data := by
  let batch := Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128)
  let rounds := hostRoundsProtocolSpec shape shapes
  let terminal := hostTerminalProtocolSpec shape shapes
  let rest := PFunctor.FreeM.append rounds fun _ => terminal
  rw [← Generic.Transcript.append_split batch (fun _ => rest) tr]
  unfold hostProtocol
  erw [Choreo.eval_bind]
  generalize (Generic.Transcript.split batch (fun _ => rest) tr).2 = tr'
  generalize (Generic.Transcript.split batch (fun _ => rest) tr).1 = tr₁
  obtain ⟨weights, ⟨⟩⟩ := tr₁
  dsimp only [Batching.eval_combineClaims]
  erw [← Generic.Transcript.append_split rounds (fun _ => terminal) tr', Choreo.eval_bind]
  generalize (Generic.Transcript.split rounds (fun _ => terminal) tr').2 = tr₂
  obtain ⟨_, _, ⟨⟩⟩ := tr₂
  exact loop_data (degreeLeftOf (degreeSchedule shape shapes)) data
    (bound := hostDegreeBound shape shapes) (n := hostRounds shape shapes)
    (_, hostInitialStatement part members weights) _

/-- Test one extra polynomial on the host point at the same per-round costs as Sum-check. -/
private theorem host_polynomial_sound (p : MvPolynomial (Fin (hostRounds shape shapes)) F128)
    (hdeg : ∀ i, p.degreeOf i ≤ degreeSchedule shape shapes i) :
    SoundAt (hostRbrError shape shapes) (p = 0)
      (Valid (hostProtocol part members claims) data (fun out _ => eval out.1 p = 0)) := by
  unfold hostProtocol hostRbrError
  refine sound_bind (mid := fun _ _ => p = 0) (SoundAt.direct (fun _ h => h.2)) ?_
  intro batch
  refine sound_bind (mid := fun out _ =>
    eval (pointOfChallenges (hostRounds shape shapes) out.2.2) p = 0) ?_ ?_
  · let weights : Fin (shape.claimCount + shapes.length) → F128 := batch.1
    let x : Recorded B (hostDegreeBound shape shapes) (hostRounds shape shapes) :=
      (weights ⬝ᵥ claims, hostInitialStatement part members weights)
    have hloop := loop_sound (degreeLeftOf (degreeSchedule shape shapes)) data
      (fun cs => eval (pointOfChallenges (hostRounds shape shapes) cs) p = 0) x p
      (fun i => by
        unfold degreeLeftOf
        rw [dite_eq_left (by omega)]
        have hi : hostRounds shape shapes - 1 - (hostRounds shape shapes - 1 - i.val) =
            i.val := by omega
        simpa only [hi] using hdeg i)
      (fun y hy => by
        have hpoint : pointOfChallenges (hostRounds shape shapes) (List.ofFn y) = y := by
          funext i
          simp [pointOfChallenges, List.getD_eq_getElem?_getD, i.isLt]
        change eval (pointOfChallenges _ ([] ++ List.ofFn y)) p = 0 at hy
        rwa [List.nil_append, hpoint] at hy)
    exact hloop.mono id fun _ h => h.2
  · intro tr
    exact SoundAt.direct fun _ h => h.2

end Host

/-- Folding maxima over more windows can only increase the native bound. -/
private theorem foldr_max_le {α : Type} (f : α → ℕ) (a : ℕ) (xs : List α) :
    a ≤ xs.foldr (fun i b => max (f i) b) a := by
  induction xs with
  | nil => exact le_rfl
  | cons _ _ ih => exact ih.trans (le_max_right _ _)

/-- A failed mirror identity gives a nonzero polynomial supported on its chunk in the tail. -/
theorem host_mirrors_sound {shapes : List MemberShape}
    (part : NativePart B (bytecodeShape admitted)) (members : HostedMembers B shapes)
    (claims : Fin ((bytecodeShape admitted).claimCount + shapes.length) → F128)
    (data : B.Data) (bits : BitTable admitted) (r : Fin admitted.logT → F128) :
    SoundAt (hostRbrError (bytecodeShape admitted) shapes)
      (BytecodeMirrorsVanish admitted bits r)
      (Valid (hostProtocol part members claims) data fun out _ =>
        BytecodeMirrorsVanishAt admitted bits r (tailPoint admitted.logKBytecode out.1)) := by
  classical
  by_cases hv : BytecodeMirrorsVanish admitted bits r
  · exact SoundAt.direct fun _ _ => hv
  unfold BytecodeMirrorsVanish at hv
  push Not at hv
  obtain ⟨c, hc, hne⟩ := hv
  let total := hostRounds (bytecodeShape admitted) shapes
  let start := total - admitted.logKBytecode
  let width := ((Layout.constraintChunks admitted.widths)[c]).2
  let offset := chunkOffset admitted.widths c
  have hfits : offset + width ≤ admitted.logKBytecode := chunk_fits c hc
  have htotal : admitted.logKBytecode ≤ total :=
    foldr_max_le MemberShape.windowLength admitted.logKBytecode shapes
  let index : Fin width → Fin total := fun i => ⟨start + (offset + i.val), by
    unfold start; omega⟩
  have hinj : Function.Injective index := by
    intro i j hij
    exact Fin.ext (Nat.add_left_cancel (Nat.add_left_cancel (congrArg Fin.val hij)))
  let p := mirrorResidualAtCycle admitted bits c r
  have hdeg : ∀ j, (rename index p).degreeOf j ≤ degreeSchedule (bytecodeShape admitted)
      shapes j := by
    intro j
    by_cases hz : (rename index p).degreeOf j = 0
    · exact hz.le.trans (Nat.zero_le _)
    obtain ⟨i, _, rfl⟩ := mem_vars_rename index p (mem_vars_iff_degreeOf_ne_zero.mpr hz)
    rw [degreeOf_rename_of_injective hinj]
    refine (bytecode_mirror_degree_le admitted bits c r i).trans ?_
    unfold degreeSchedule
    refine le_trans ?_ (foldr_max_le _ _ _)
    unfold paddedDegree
    rw [dite_eq_left ⟨Nat.le_add_right start _, (index i).isLt⟩]
    exact le_rfl
  refine (host_polynomial_sound part members claims data (rename index p) hdeg).mono
    (fun hz => (hne (rename_eq_zero_of_injective hinj hz)).elim) ?_
  intro tr h
  refine ⟨h.1, ?_⟩
  have hat := h.2 c hc
  rw [← eval_mirror] at hat
  dsimp only
  erw [eval_rename]
  have he (point : Fin total → F128) : point ∘ index =
      fun i => addressCoordinate (tailPoint admitted.logKBytecode point) (offset + i.val) := by
    funext i
    unfold addressCoordinate tailPoint
    rw [dite_eq_left (by omega), dite_eq_left (by omega)]
    rfl
  rw [he]
  exact hat

end BinaryJoltQed.Piop.Memory.Bytecode
