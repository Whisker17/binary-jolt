import BinaryJoltQed.Piop.Reduce.Ports.Proofs.RowDecode
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DegreeBounds

/-!
# From hosted record checks to slotwise decoding

Specializing the record point to a Boolean vertex selects one slot. The coefficients of the
group, mirror, padding and bounds checks can then be varied independently. Their vanishing
is exactly the row predicate that characterizes a decoding.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {bits : ℕ}

/-- A Boolean record point selects one slot in any equality-weighted sum. -/
private theorem select_slot {n : ℕ} (s : Vertex n) (v : Vertex n → F128) :
    ∑ j, equalityWeight (vertexPoint s) (vertexPoint j) * v j = v s := by
  simp only [equalityWeight, ← vertex_bits, Protocol.eq_bits, EmbeddingLike.apply_eq_iff_eq]
  simp

/-- Only digits with more than one possible nonzero indicator are certified. -/
private def needsMirror (n : ℕ) (i : Fin (pointerChunks n)) : Bool :=
  digitWidth n i != 1

/-- The two coefficient families fold the mirror identities and inactive padding independently. -/
private def certificate (a : Fin (pointerWidth bits) → Bool) (selector : F128)
    (p : Fin bits → F128) (w : {i // needsMirror bits i = true} → F128)
    (b : Fin (pointerChunks bits) → F128) : F128 :=
  (∑ i ∈ certifiedChunks (needsMirror bits), certifiedWeight w i *
    ((directRead p i).apply a * (directRead (fun j => 1 + p j) i).apply a +
      Protocol.mirrorTarget (digitPoint p i))) +
  (∑ i, b i * (paddingRead i).apply a) * (1 + selector)

/-- Testing each coefficient separately recovers the unfurled digit checks. -/
private theorem certificate_iff (a : Fin (pointerWidth bits) → Bool) (selector : F128) :
    (∀ p w b, certificate a selector p w b = 0) ↔ CheckedPointer a selector := by
  constructor
  · intro h
    constructor
    · intro p i hi
      have hc : needsMirror bits i = true := by simp [needsMirror, hi]
      have hMem : i ∈ certifiedChunks (needsMirror bits) := by simp [certifiedChunks, hc]
      specialize h p (fun j => if j.val = i then 1 else 0) 0
      unfold certificate at h
      rw [Finset.sum_eq_single_of_mem i hMem] at h
      · apply CharTwo.add_eq_zero.mp
        simpa [certifiedWeight, hc] using h
      · intro j hJ hne
        simp [certifiedWeight, (Finset.mem_filter.mp hJ).2, hne]
    · intro i
      specialize h 0 0 (fun j => if j = i then 1 else 0)
      simpa [certificate, certifiedWeight] using h
  · rintro ⟨hMirror, hPad⟩ p w b
    unfold certificate
    rw [Finset.sum_mul]
    refine (congrArg₂ (· + ·) ?_ ?_).trans (zero_add (0 : F128))
    · refine Finset.sum_eq_zero fun i hi => ?_
      have hne : digitWidth bits i ≠ 1 := by
        simpa [certifiedChunks, needsMirror] using hi
      rw [hMirror p i hne, CharTwo.add_self_eq_zero, mul_zero]
    · exact Finset.sum_eq_zero fun i _ => by rw [mul_assoc, hPad, mul_zero]

/-- At each later flag, the group check tests the product with the sum of preceding flags. -/
private def groupTerm (row : RecordRow f (g.shape f)) (j : Fin f.flagCount) : F128 :=
  row.flagValue j * ∑ i ∈ Finset.univ.filter (· < j), row.flagValue i

/-- A single active fold isolates one group term. The zeroth term has no earlier flags. -/
private theorem group_iff (row : RecordRow f (g.shape f)) :
    (∀ p : FamilyParameters g f, ∑ j, groupWeight g f p j * groupTerm (g := g) row j = 0) ↔
    ∀ j, groupTerm (g := g) row j = 0 := by
  constructor
  · intro h j
    have zero (k : Fin f.flagCount) (hk : k.val = 0) : groupTerm (g := g) row k = 0 := by
      have hn (i : Fin f.flagCount) : ¬i < k := by omega
      simp [groupTerm, hn]
    by_cases hj : j.val = 0
    · exact zero j hj
    specialize h ⟨fun i => if i.val = j.val - 1 then 1 else 0, 0, 0, none, 0, 0, 0, 0⟩
    rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)] at h
    · simpa [groupWeight, show j.val - 1 < f.flagCount - 1 by omega] using h
    · intro k _ hne
      by_cases hk : k.val = 0
      · rw [zero k hk, mul_zero]
      · simp [groupWeight, show k.val - 1 < f.flagCount - 1 by omega,
          show k.val - 1 ≠ j.val - 1 by omega]
  · intro h p
    simp [h]

local macro "evalRecordChecks" : tactic => `(tactic|
  simp only [formulaPolynomial, map_sum, map_prod, map_mul, map_add,
    public_subst, read_subst, aeval_C, algebraMap_eq, eval_C, eval_column, eval_equality])

variable (g : PortGeometry) (f : StraddleFamily) (view : O.Data → PortTables g)
  (data : O.Data) (u : PortInput g) (p : FamilyParameters g f)

/-- GroupFlags is the weighted sum of the local group terms. -/
private theorem sum_group :
    Hosted.cubeSum ((groupFlagsMember g f view u p).summand data) =
      ∑ s, equalityWeight (u.family f).linkPoint (vertexPoint s) *
        ∑ j, groupWeight g f p j * groupTerm (g := g) (view data f s) j := by
  rw [(boundedGroup g f view u p data).raw]
  unfold groupFlagsMember
  simp only [columnMember]
  rw [cube_eval]
  evalRecordChecks
  simp only [groupTerm, Finset.mul_sum, mul_assoc, mul_left_comm]

/-- The cycle mirror and padding checks are folded at the router record point. -/
private theorem sum_cycle :
    Hosted.cubeSum ((oneHotMember g f (pointerReads g f) view u p).summand data) =
      ∑ s, equalityWeight (u.family f).linkPoint (vertexPoint s) *
        certificate (view data f s).cycleAux (view data f s).selectorSum
          u.shared.link p.cycleMirror p.cyclePadding := by
  rw [(boundedCycle g f (pointerReads g f) view u p data).raw]
  unfold oneHotMember mirrorFormula
  simp only [columnMember]
  rw [cube_eval]
  evalRecordChecks
  simp only [certificate, RecordRow.selectorSum, mul_add, Finset.sum_add_distrib, mul_one,
    Finset.mul_sum, mul_assoc, add_assoc]
  rfl

/-- The base mirror and padding checks use the late record point. -/
private theorem sum_base :
    Hosted.cubeSum ((portOneHotMember g f (pointerReads g f) view u p).summand data) =
      ∑ s, equalityWeight p.recordPoint (vertexPoint s) *
        certificate (view data f s).baseAux (view data f s).selectorSum
          u.shared.address p.baseMirror p.basePadding := by
  rw [(boundedBase g f (pointerReads g f) view u p data).raw]
  unfold portOneHotMember mirrorFormula
  simp only [columnMember]
  rw [cube_eval]
  evalRecordChecks
  simp only [certificate, RecordRow.selectorSum, mul_add, Finset.sum_add_distrib, mul_one,
    Finset.mul_sum, mul_assoc, add_assoc]
  rfl

/-- The bounds member tests the overflow product of each selected slot. -/
private theorem sum_bounds :
    Hosted.cubeSum ((portBoundsMember g f (pointerReads g f) view p).summand data) =
      ∑ s, equalityWeight p.recordPoint (vertexPoint s) *
        (p.boundWeight * ((view data f s).selectorSum *
          ∏ i, ((pointerReads g f).carryFactor 0 i).apply (view data f s).baseAux)) := by
  rw [(boundedBounds g f (pointerReads g f) view p data).raw]
  unfold portBoundsMember
  simp only [columnMember]
  rw [cube_eval]
  evalRecordChecks
  simp only [PointerReads.carryProductCount, Fin.sum_univ_one, RecordRow.selectorSum,
    Finset.sum_mul, Finset.mul_sum, mul_assoc, mul_left_comm]

/-- An arbitrary pair of pointer points and a chosen record point define a valid test input. -/
private def checkingInput (link : Fin g.logCycles → F128) (address : Fin g.logRamWords → F128)
    (point : Fin (g.recordBits f) → F128) : PortInput g :=
  let base (family : StraddleFamily) : FamilyUpstream g family :=
    ⟨⟨0, 0, 0, 0, 0, by cases family; exact (); exact ⟨0, 0⟩⟩, ⟨0, 0, 0⟩, 0, 0, 0, 0⟩
  ⟨⟨link, 0, 0, address, 0⟩, none, Function.update base f { (base f) with linkPoint := point }⟩

/-- The input fixes the record point for precisely the selected family. -/
private theorem checking_point (link : Fin g.logCycles → F128)
    (address : Fin g.logRamWords → F128) (point : Fin (g.recordBits f) → F128) :
    ((checkingInput g f link address point).family f).linkPoint = point := by
  simp only [checkingInput, Function.update_self]

/-- Individual draws isolate all four families of slot equations, in both directions. -/
theorem deriveDecode (ho : Overflow) : RecordsDecodeIff := by
  intro O geometry family v d
  dsimp only
  rw [← rows_iff ho]
  simp only [sum_group, sum_cycle, sum_base, sum_bounds]
  constructor
  · intro h s
    let input := checkingInput geometry family 0 0 (vertexPoint s)
    refine ⟨(group_iff (g := geometry) _).mp ?_, (certificate_iff _ _).mp ?_,
      (certificate_iff _ _).mp ?_, ?_⟩
    · intro params
      have hg := (h input params).1
      rw [show (input.family family).linkPoint = vertexPoint s from checking_point _ _ _ _ _,
        select_slot] at hg
      exact hg
    · intro q w b
      have hc := (h (checkingInput geometry family q 0 (vertexPoint s))
        ⟨0, w, b, none, 0, 0, 0, 0⟩).2.1
      rw [checking_point, select_slot] at hc
      exact hc
    · intro q w b
      have hb := (h (checkingInput geometry family 0 q (vertexPoint s))
        ⟨0, 0, 0, none, vertexPoint s, 0, w, b⟩).2.2.1
      dsimp only at hb
      rw [select_slot] at hb
      exact hb
    · have hb := (h input ⟨0, 0, 0, none, vertexPoint s, 1, 0, 0⟩).2.2.2
      dsimp only at hb
      rw [select_slot, one_mul] at hb
      exact hb
  · intro h input params
    refine ⟨Finset.sum_eq_zero fun s _ => ?_, Finset.sum_eq_zero fun s _ => ?_,
      Finset.sum_eq_zero fun s _ => ?_, Finset.sum_eq_zero fun s _ => ?_⟩
    · rw [(group_iff (g := geometry) _).mpr (h s).1 params, mul_zero]
    · exact mul_eq_zero_of_right _ ((certificate_iff _ _).mpr (h s).2.1
        input.shared.link params.cycleMirror params.cyclePadding)
    · exact mul_eq_zero_of_right _ ((certificate_iff _ _).mpr (h s).2.2.1
        input.shared.address params.baseMirror params.basePadding)
    · rw [(h s).2.2.2, mul_zero, mul_zero]

end BinaryJoltQed.Piop.Reduce.Ports
