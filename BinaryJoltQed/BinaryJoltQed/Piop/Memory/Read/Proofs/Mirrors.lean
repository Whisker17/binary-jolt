import ArkLib.Data.MvPolynomial.Interpolation
import ArkLib.Data.Polynomial.PointCollision
import ArkLib.ToMathlib.MvPolynomial.UnivariateSpecialization
import BinaryJoltQed.Piop.Memory.Read.Statements
import BinaryJoltQed.Verifier.Stages.Reduce.Chunks

/-!
# Mirror identities through the address rounds

A chunk's residual must vanish at every point extending its part of the challenges so far.
If the condition fails, one nonzero evaluation suffices to bound the next challenge for
the entire family of residuals.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive MvPolynomial
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

section Slice

variable {n : ℕ} (p : MvPolynomial (Fin n) F128) (offset : ℕ) (fixed : List F128)

/-- The polynomial vanishes on all completions of the coordinates drawn for this slice. -/
private def sliceVanishes : Prop :=
  ∀ x : Fin n → F128, (∀ i, offset + i.val < fixed.length →
    x i = fixed.getD (offset + i.val) 0) → eval x p = 0

/-- Before the first draw, vanishing everywhere tests polynomial identity at this degree. -/
private theorem sliceVanishes_nil (hDegree : ∀ i, p.degreeOf i ≤ 2) :
    sliceVanishes p offset [] ↔ p = 0 := by
  refine ⟨fun h => ?_, fun h _ _ => by rw [h, map_zero]⟩
  have hCard : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  apply eq_zero_of_degreeOf_lt_card_of_eval_eq_zero_of_fin (fun _ => Finset.univ)
  · intro i
    rw [Finset.card_univ, hCard]
    exact (hDegree i).trans_lt (by decide)
  · exact fun x _ => h x (by simp)

/-- When all slice coordinates are fixed, only the specified point remains. -/
private theorem sliceVanishes_full (x : Fin n → F128)
    (hBound : ∀ i : Fin n, offset + i.val < fixed.length)
    (hValue : ∀ i, x i = fixed.getD (offset + i.val) 0) :
    sliceVanishes p offset fixed ↔ eval x p = 0 := by
  refine ⟨fun h => h x (fun i _ => hValue i), ?_⟩
  intro h y hY
  have hEq : y = x := funext fun i => (hY i (hBound i)).trans (hValue i).symm
  exact hEq.symm ▸ h

/-- Every completion of the longer prefix also extends the shorter one. -/
private theorem sliceVanishes_append (h : sliceVanishes p offset fixed) (value : F128) :
    sliceVanishes p offset (fixed ++ [value]) := by
  intro x hX
  apply h x
  intro i hi
  rw [hX i (by simp; omega)]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left hi]

/-- One nonzero completion restricts every successful next draw to the roots of one quadratic. -/
private theorem sliceVanishes_card_le (hDegree : ∀ i, p.degreeOf i ≤ 2)
    (h : ¬ sliceVanishes p offset fixed) :
    {value | sliceVanishes p offset (fixed ++ [value])}.ncard ≤ 2 := by
  classical
  unfold sliceVanishes at h
  push Not at h
  obtain ⟨x, hX, hNonzero⟩ := h
  by_cases hNext : ∃ i : Fin n, offset + i.val = fixed.length
  · obtain ⟨i, hi⟩ := hNext
    have hPoly : p.univariateSpecialization i x ≠ 0 := by
      intro hZero
      have hAt := eval_univariateSpecialization p i x (x i)
      simp [hZero] at hAt
      exact hNonzero hAt.symm
    rw [Set.ncard_eq_toFinset_card]
    refine Polynomial.card_le_of_eval_eq hPoly
      ((natDegree_univariateSpecialization_le p i x).trans (hDegree i)) (by simp) _ ?_
    intro value hValue
    have hGood := (Set.Finite.mem_toFinset _).mp hValue
    rw [Polynomial.eval_zero, eval_univariateSpecialization]
    apply hGood
    intro j hj
    by_cases hji : j = i
    · subst j
      rw [Function.update_self, hi, List.getD_eq_getElem?_getD,
        List.getElem?_append_right le_rfl]
      simp
    · have hlt : offset + j.val < fixed.length := by
        simp only [List.length_append, List.length_singleton] at hj
        omega
      rw [Function.update_of_ne hji, hX j hlt]
      simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left hlt]
  · have hImpossible : ∀ value, ¬ sliceVanishes p offset (fixed ++ [value]) := by
      intro value hGood
      apply hNonzero
      apply hGood x
      intro j hj
      have hNe : offset + j.val ≠ fixed.length := fun he => hNext ⟨j, he⟩
      have hlt : offset + j.val < fixed.length := by
        simp only [List.length_append, List.length_singleton] at hj
        omega
      rw [hX j hlt]
      simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left hlt]
    simp [hImpossible]

end Slice

/-- Fixing all cycle variables leaves a weighted sum of quadratic digit residuals. -/
private theorem degreeOf_fixedMirror {m n : ℕ}
    (e : (Fin m → Fin 2) → (Fin n → Fin 2) → F128) (r : Fin m → F128) (i : Fin n) :
    (bind₁ (Sum.elim (C ∘ r) X) (OneHotMirror.batchedResidual e)).degreeOf i ≤ 2 := by
  simp only [← aeval_eq_bind₁, OneHotMirror.batchedResidual, map_sum, map_mul, aeval_rename,
    Sum.elim_comp_inl, Sum.elim_comp_inr, aeval_X_left_apply, aeval_C_comp_left]
  apply (degreeOf_sum_le i _ _).trans
  apply Finset.sup_le
  intro j _
  exact (degreeOf_C_mul_le _ _ _).trans (OneHotMirror.degreeOf_mirrorResidual_le _ _)

/-- Evaluating the digit variables after the cycles agrees with evaluating both at once. -/
private theorem eval_fixedMirror {m n : ℕ} (p : MvPolynomial (Fin m ⊕ Fin n) F128)
    (r : Fin m → F128) (x : Fin n → F128) :
    eval x (bind₁ (Sum.elim (C ∘ r) X) p) = eval (Sum.elim r x) p := by
  change aeval x (bind₁ _ p) = aeval (Sum.elim r x) p
  rw [aeval_bind₁]
  congr 2
  funext j
  cases j <;> simp

/-- The end of a chunk cannot lie past the sum of all chunk widths. -/
private theorem chunk_end_le (widths : List ℕ) (i : Fin widths.length) :
    (widths.take i.val).sum + widths.get i ≤ widths.sum := by
  induction widths with
  | nil => exact Fin.elim0 i
  | cons w ws ih =>
    cases i using Fin.cases with
    | zero => simp
    | succ j =>
      simp only [Fin.val_succ, List.take_succ_cons, List.sum_cons, Nat.add_assoc]
      exact Nat.add_le_add_left (ih j) _

variable {config : ReadConfig} {oracle : OracleBundle} {families : ℕ}

/-- The selected RAM chunks occupy slices of the first address coordinates. -/
private theorem ram_digit_lt (hSum : config.widths.ram.sum = config.logKRam)
    (chunk : Fin (Layout.constraintChunks config.widths).length) (hRam : IsRamChunk config chunk)
    (digit : Fin ((Layout.constraintChunks config.widths)[chunk]).2) :
    (config.widths.ram.take (chunk.val - config.widths.bytecode.length)).sum + digit.val <
      config.logKRam := by
  obtain ⟨hLo, hHi⟩ := hRam
  let j : Fin config.widths.ram.length := ⟨chunk.val - config.widths.bytecode.length, by omega⟩
  have hWidth : ((Layout.constraintChunks config.widths)[chunk]).2 = config.widths.ram.get j := by
    have hChunk := Stages.Reduce.getElem_constraintChunks_ram config.widths j.isLt
    rw [Exec.chunkWidth_ramChunk] at hChunk
    have hIndex : config.widths.bytecode.length + j.val = chunk.val := Nat.add_sub_of_le hLo
    simp only [hIndex] at hChunk
    exact congrArg Prod.snd hChunk
  exact (Nat.add_lt_add_left (hWidth ▸ digit.isLt) _).trans_le
    ((chunk_end_le _ j).trans hSum.le)

variable (selected : List (Fin (Layout.constraintChunks config.widths).length))
  (bases : Fin families → StraddleBase config oracle) (r₃ : Fin config.logT → F128)
  (bits : ReadBits config) (data : oracle.Data)

/-- All selected RAM and certified base residuals vanish on their remaining digit variables. -/
def mirrorHolds (fixed : List F128) : Prop :=
  (∀ chunk ∈ selected,
    sliceVanishes (bind₁ (Sum.elim (C ∘ r₃) X)
        (OneHotMirror.batchedResidual (mirrorFamily config.widths (readFieldTable bits) chunk)))
      (config.widths.ram.take (chunk.val - config.widths.bytecode.length)).sum fixed) ∧
  ∀ family record chunk, (bases family).widths.get chunk ≠ 1 →
    sliceVanishes ((bases family).residual data record chunk)
      ((bases family).widths.take chunk.val).sum fixed

/-- The empty prefix tests precisely the input mirror identities. -/
theorem mirrorHolds_initial :
    mirrorHolds selected bases r₃ bits data [] ↔
      RamMirrorRestricted config selected r₃ bits ∧ ∀ family, BaseMirrorsVanish (bases family) data := by
  apply and_congr
  · exact forall_congr' fun _ => forall_congr' fun _ =>
      sliceVanishes_nil _ _ (degreeOf_fixedMirror _ _)
  · exact forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ =>
      forall_congr' fun _ => sliceVanishes_nil _ _ (OneHotMirror.degreeOf_mirrorResidual_le _)

/-- At the last round, each residual is evaluated on its slice of the address point. -/
theorem mirrorHolds_final (hSum : config.widths.ram.sum = config.logKRam)
    (hRam : ∀ chunk ∈ selected, IsRamChunk config chunk)
    (point : FixedChallenges (config.logKRam + config.logT) 0) :
    mirrorHolds selected bases r₃ bits data point.val ↔
      RamMirrorPending config selected r₃ (pointAddress point) bits ∧
        ∀ family, BaseMirrorsVanishAt (bases family) data (pointAddress point) := by
  have hLength : config.logKRam ≤ point.val.length := by have := point.property; omega
  apply and_congr
  · refine forall_congr' fun chunk => forall_congr' fun hSelected => ?_
    have hBound := ram_digit_lt hSum chunk (hRam chunk hSelected)
    rw [sliceVanishes_full _ _ _ (ramAddressSlice config chunk (pointAddress point))
      (fun i => (hBound i).trans_le hLength) (by intro i; simp [ramAddressSlice, hBound i, pointAddress]),
      eval_fixedMirror]
  · refine forall_congr' fun family => forall_congr' fun record => forall_congr' fun chunk =>
      forall_congr' fun _ => ?_
    have hBound (i : Fin ((bases family).widths.get chunk)) :
        ((bases family).widths.take chunk.val).sum + i.val < config.logKRam :=
      (Nat.add_lt_add_left i.isLt _).trans_le
        ((chunk_end_le _ chunk).trans (bases family).covers.le)
    apply sliceVanishes_full _ _ _ _ (fun i => (hBound i).trans_le hLength)
    intro i
    simp [StraddleBase.addressSlice, hBound i, pointAddress]

/-- A true mirror claim stays true for every next draw. -/
theorem mirrorHolds_append (fixed : List F128) (h : mirrorHolds selected bases r₃ bits data fixed)
    (value : F128) : mirrorHolds selected bases r₃ bits data (fixed ++ [value]) :=
  ⟨fun chunk hc => sliceVanishes_append _ _ _ (h.1 chunk hc) value,
    fun family record chunk hc =>
      sliceVanishes_append _ _ _ (h.2 family record chunk hc) value⟩

/-- A false mirror claim becomes true on at most two values of the next challenge. -/
theorem mirrorHolds_card_le (fixed : List F128)
    (h : ¬ mirrorHolds selected bases r₃ bits data fixed) :
    {value | mirrorHolds selected bases r₃ bits data (fixed ++ [value])}.ncard ≤ 2 := by
  unfold mirrorHolds at h
  rcases not_and_or.mp h with hNative | hBase
  · push Not at hNative
    obtain ⟨chunk, hc, hFalse⟩ := hNative
    refine le_trans ?_ (sliceVanishes_card_le _ _ _ (degreeOf_fixedMirror _ _) hFalse)
    refine Set.ncard_le_ncard ?_
    exact fun _ hGood => hGood.1 chunk hc
  · push Not at hBase
    obtain ⟨family, record, chunk, hc, hFalse⟩ := hBase
    refine le_trans ?_ (sliceVanishes_card_le _ _ _ (OneHotMirror.degreeOf_mirrorResidual_le _) hFalse)
    refine Set.ncard_le_ncard ?_
    exact fun _ hGood => hGood.2 family record chunk hc

end BinaryJoltQed.Piop.Memory.Read
