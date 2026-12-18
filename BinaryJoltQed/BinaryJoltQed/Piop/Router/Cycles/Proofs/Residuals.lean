import BinaryJoltQed.Exec.Chunks
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Security
import BinaryJoltQed.Piop.Router.Cycles.Statements
import BinaryJoltQed.Protocol.Tables.Decoding

/-!
# The deferred residuals of the router cycle Sum-check

## Main statements

* `protectedWriteResidual_vanish_iff`: proof of `ProtectedWriteResidualVanishIff`.
* `mirrorResiduals_vanish_iff`: proof of `MirrorResidualsVanishIff`.
* `mirrorResiduals_vanishAt_iff`: proof of `MirrorResidualsVanishAtIff`.
* `oneBitMirrorResidual_vanishes`: proof of `OneBitMirrorResidualVanishes`.
* `certifiedMirrorResiduals_vanish_iff`: proof of `CertifiedMirrorResidualsVanishIff`.
* `routerCycles_carries_protected_and_mirror_residuals`: proof of
  `RouterCyclesCarriesProtectedAndMirrorResiduals`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open MvPolynomial
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- Every point occurs as a slice when the slice fits in the ambient coordinates. -/
private theorem exists_slice {R : Type} [CommRing R] {n start width : ℕ} (fits : start + width ≤ n)
    (point : Fin width → R) :
    ∃ x : Fin n → R, EvalContext.slice x start width = point := by
  let slot : Fin width → Fin n := fun i => ⟨start + i.val, by omega⟩
  have injective : Function.Injective slot := by
    intro i j h
    exact Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))
  refine ⟨Function.extend slot point 0, ?_⟩
  funext i
  rw [EvalContext.slice, EvalContext.coord, dite_eq_left (slot i).isLt]
  exact injective.extend_apply point 0 i

/-- The weighted protected-write equation holds exactly when the bound residual vanishes
at every cycle for every slot point. -/
theorem protectedWriteResidual_vanish_iff : ProtectedWriteResidualVanishIff := by
  intro admitted witness
  change (∀ i j, Slots.protectedWriteTable admitted witness i j = 0) ↔ _
  constructor
  · intro keep slotPoint _ j
    simp [protectedWriteResidual, EvalContext.mleAt, keep]
  · intro vanish i j
    obtain ⟨x, hx⟩ := exists_slice (n := 17) (start := 0) (width := 6) (by decide)
      (Protocol.bits i : Fin 6 → F128)
    simpa [protectedWriteResidual, hx, EvalContext.mleAt, eq_bits] using vanish x () j

variable {admitted : Admitted}

/-- Substitution preserves the equality-weighted sum of the individual cycle residuals. -/
private theorem mirrorAt_eq_sum (x : Fin 17 → F128) (witness : BitTable admitted)
    (c : ConstraintChunk admitted) (r : Fin admitted.logT → F128) :
    mirrorAt admitted x witness c r =
      ∑ j : Fin (2 ^ admitted.logT), C (Protocol.eq r (Protocol.bits j)) *
        bind₁ (boundDigits admitted x c) (OneHotMirror.mirrorResidual
          (mirrorFamily admitted.widths (fieldTable witness) c (finFunctionFinEquiv.symm j))) := by
  classical
  change aeval (Sum.elim (C ∘ r) (boundDigits admitted x c))
    (OneHotMirror.batchedResidual _) = _
  rw [← finFunctionFinEquiv.sum_comp]
  simp only [OneHotMirror.batchedResidual, map_sum, map_mul, aeval_rename,
    Sum.elim_comp_inl, Sum.elim_comp_inr, aeval_C_comp_left, aeval_eq_eval,
    Equiv.symm_apply_apply]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  have coords : (Protocol.bits (finFunctionFinEquiv vertex) : Fin admitted.logT → F128) =
      fun i => ((vertex i : ℕ) : F128) := funext (Exec.bits_finFunctionFinEquiv vertex)
  rw [coords, eq_eq_eqTilde, eqTilde, eqPolynomial_symm]
  rfl

/-- A Boolean cycle selects just its own mirror residual with the prescribed digit binding. -/
private theorem mirrorAt_bits (x : Fin 17 → F128) (witness : BitTable admitted)
    (c : ConstraintChunk admitted) (j : Fin (2 ^ admitted.logT)) :
    mirrorAt admitted x witness c (Protocol.bits j) =
      bind₁ (boundDigits admitted x c) (OneHotMirror.mirrorResidual
        (mirrorFamily admitted.widths (fieldTable witness) c (finFunctionFinEquiv.symm j))) := by
  rw [mirrorAt_eq_sum]
  simp [eq_bits, apply_ite C]

/-- Vanishing of all coefficient tables is polynomial vanishing at each Boolean cycle. -/
private theorem mirrorResiduals_iff {n : ℕ} (select : Fin n → ConstraintChunk admitted)
    (x : Fin 17 → F128) (witness : BitTable admitted) :
    ResidualsVanish (mirrorResidual select) x witness ↔
      ∀ i j, mirrorAt admitted x witness (select i) (Protocol.bits j) = 0 := by
  constructor
  · intro vanish i j
    exact MvPolynomial.ext _ _ fun m => vanish ⟨i, m⟩ j
  · rintro vanish ⟨i, m⟩ j
    simp [mirrorResidual, vanish]

/-- Binding the position digits at all slot points detects every nonzero quadratic residual. -/
private theorem eq_zero_of_boundDigits (c : ConstraintChunk admitted)
    (p : MvPolynomial (Fin (chunkWidth admitted c)) F128) (degree : ∀ i, p.degreeOf i ≤ 2)
    (vanish : ∀ x, bind₁ (boundDigits admitted x c) p = 0) : p = 0 := by
  cases hd : posDigitOf admitted c with
  | none =>
    simpa only [boundDigits, hd, bind₁_X_left, AlgHom.id_apply] using vanish 0
  | some digit =>
    have width : chunkWidth admitted c ≤ 6 :=
      Exec.snd_le_of_mem_constraintChunks admitted.widthsChecked (List.getElem_mem c.isLt)
    have card : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
    apply eq_zero_of_degreeOf_lt_card_of_eval_eq_zero_of_fin (fun _ => Finset.univ)
    · intro i
      exact lt_of_le_of_lt (degree i) (by rw [Finset.card_univ, card]; decide)
    · intro point _
      obtain ⟨x, hx⟩ := exists_slice (n := 17) (start := 6 + 3 * digit.val) (by omega) point
      have bound : boundDigits admitted x c = C ∘ point := by
        rw [← hx]
        simp only [boundDigits, hd]
        rfl
      have zero := vanish x
      rw [bound, bind₁, aeval_C_comp_left, aeval_eq_eval] at zero
      exact C_injective _ _ (zero.trans (map_zero C).symm)

/-- Every chunk is one-hot exactly when the mirror residual tables vanish at every slot point. -/
theorem mirrorResiduals_vanish_iff : MirrorResidualsVanishIff := by
  intro admitted witness
  rw [chunksOneHot_iff_mirrorResidual]
  constructor
  · intro hot x
    apply (mirrorResiduals_iff _ x witness).mpr
    intro c j
    simp only [id_eq, mirrorAt, hot, map_zero]
  · intro vanish c
    apply (OneHotMirror.batchedResidual_eq_zero_iff _).mpr
    intro vertex
    apply (OneHotMirror.mirror_iff _).mp
    apply sub_eq_zero.mp
    apply eq_zero_of_boundDigits c (OneHotMirror.mirrorResidual _)
      (OneHotMirror.degreeOf_mirrorResidual_le _)
    intro x
    have zero := (mirrorResiduals_iff _ x witness).mp (vanish x) c (finFunctionFinEquiv vertex)
    simpa only [id_eq, mirrorAt_bits, Equiv.symm_apply_apply] using zero

/-- Taking a digit coefficient commutes with multilinear extension in the cycle coordinates. -/
private theorem coeff_mirrorAt (x : Fin 17 → F128) (witness : BitTable admitted)
    (c : ConstraintChunk admitted) (r : Fin admitted.logT → F128)
    (m : Fin (chunkWidth admitted c) →₀ ℕ) :
    (mirrorAt admitted x witness c r).coeff m = EvalContext.mleAt r
      (fun j => (mirrorAt admitted x witness c (Protocol.bits j)).coeff m) := by
  rw [mirrorAt_eq_sum, coeff_sum, EvalContext.mleAt]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [coeff_C_mul, mirrorAt_bits]

/-- The mirror residual tables vanish at $r_3$ exactly when each $Q_c$ restricted to $r_3$ is
zero. -/
theorem mirrorResiduals_vanishAt_iff : MirrorResidualsVanishAtIff := by
  intro admitted n select x r witness
  constructor
  · intro vanish i
    refine MvPolynomial.ext _ _ fun m => ?_
    rw [coeff_mirrorAt]
    exact vanish ⟨i, m⟩
  · rintro vanish ⟨i, m⟩
    unfold mirrorResidual
    rw [← coeff_mirrorAt, vanish]
    rfl

/-- The batched mirror residual of a one-bit chunk is zero on every table. -/
theorem oneBitMirrorResidual_vanishes : OneBitMirrorResidualVanishes := by
  intro admitted witness c width
  apply (OneHotMirror.batchedResidual_eq_zero_iff _).mpr
  intro vertex
  let j := finFunctionFinEquiv vertex
  let start := ((Layout.constraintChunks admitted.widths)[c]).1
  have hot : Tables.OneHot (witness j) start (chunkWidth admitted c) := by
    rw [width]
    intro a b ha ha' hb hb' _ _
    omega
  let digit := (⟨_, Tables.digit_lt _ _ _ hot⟩ : Fin (2 ^ chunkWidth admitted c))
  refine ⟨finFunctionFinEquiv.symm digit, funext fun v => ?_⟩
  have entry := Tables.restoredEntry_oneHot (fieldTable witness) j (witness j)
    (Tables.column_ofBool witness j) start _ _ hot (finFunctionFinEquiv v).isLt
  simpa only [mirrorFamily, Tables.mirrorChunk, OneHotMirror.indicator, Equiv.eq_symm_apply,
    Fin.ext_iff, digit, start, j] using entry

/-- The certified mirror residuals vanish exactly when the mirror residuals of all chunks do. -/
theorem certifiedMirrorResiduals_vanish_iff : CertifiedMirrorResidualsVanishIff := by
  intro admitted x witness
  rw [mirrorResiduals_iff, mirrorResiduals_iff]
  constructor
  · intro certified c j
    by_cases width : chunkWidth admitted c = 1
    · simp only [id_eq, mirrorAt, oneBitMirrorResidual_vanishes admitted witness c width, map_zero]
    · have mem : c ∈ certifiedIndices (Layout.constraintChunks admitted.widths) := by
        simp [certifiedIndices, chunkWidth] at width ⊢
        exact width
      obtain ⟨i, hi⟩ := List.mem_iff_get.mp mem
      change certifiedChunk admitted i = c at hi
      subst c
      exact certified i j
  · intro all i j
    exact all (certifiedChunk admitted i) j

/-- The router cycle Sum-check carries the protected-write and mirror residuals. -/
theorem routerCycles_carries_protected_and_mirror_residuals :
    RouterCyclesCarriesProtectedAndMirrorResiduals := by
  intro admitted n select carried
  exact routerCycles_carries_deferred_claims admitted (deferredResidual select) carried

end BinaryJoltQed.Piop.Router.Cycles
