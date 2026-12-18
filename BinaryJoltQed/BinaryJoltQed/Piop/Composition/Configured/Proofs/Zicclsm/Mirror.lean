import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Digits
import BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors
import BinaryJoltQed.Piop.Memory.Read.Proofs.Rounds
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Residuals
import BinaryJoltQed.Piop.Router.Slots.Proofs.Residuals

/-!
# Native mirrors from the configured reduction

The memory rounds fix the RAM digit coordinates. The bytecode and position checks already
use points chosen outside those rounds. A failure of any one-hot constraint gives a nonzero
polynomial of individual degree at most two at the router slot and cycle points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Protocol EvalContext Reduce.Cycles Memory Verifier.Transcript MvPolynomial
open Router.Slots
open private points_layout from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Addresses
open private digitPointsOf_get from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Mirror
open private chunk_coords from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Digits
open private sliceVanishes sliceVanishes_nil sliceVanishes_card_le sliceVanishes_append
  sliceVanishes_full degreeOf_fixedMirror eval_fixedMirror chunk_end_le
  from BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors
open private posEmbedding_injective from BinaryJoltQed.Piop.Router.Slots.Proofs.Residuals

variable {a : Verifier.Admitted} {B : OracleBundle} {v : TableView a B}
  {g : Reduce.Ports.PortGeometry} {placement : Reduce.Ports.PortPlacement g v}
  {native : Bytecode.NativeConfiguration a} {occ : Bytecode.Occupancy}

def MirrorCarry (bits : BitTable a) (x : Fin 17 → F128) (r : Fin a.logT → F128)
    (fixed : List F128) : Prop :=
  (∀ c : Fin (Layout.constraintChunks a.widths).length,
    c.val < a.widths.bytecode.length + a.widths.ram.length →
    digitWidth a.widths c ≠ 1 →
    sliceVanishes (bind₁ (Sum.elim (C ∘ r) X)
      (OneHotMirror.batchedResidual (mirrorFamily a.widths (fieldTable bits) c)))
      (a.widths.ram.take (c.val - a.widths.bytecode.length)).sum
      (if c.val < a.widths.bytecode.length then [] else fixed)) ∧
  ∀ d, eval (Sum.elim x r) (posMirrorResidual a bits d) = 0

def RouterMirrors (bits : BitTable a) (x : Fin 17 → F128) (r : Fin a.logT → F128) :=
  MirrorCarry bits x r []

theorem mirror_initial {bits : BitTable a} {x : Fin 17 → F128} {r : Fin a.logT → F128}
    (h : MirrorCarry bits x r []) : RouterMirrors bits x r := h

theorem mirror_carry (bits : BitTable a) (x : Fin 17 → F128) (r : Fin a.logT → F128) :
    Read.CarriesThroughRounds (MirrorCarry bits x r) := by
  constructor
  · intro l h t
    refine ⟨fun c hlt hw => ?_, h.2⟩
    have ok := h.1 c hlt hw
    split <;> rename_i test
    · rwa [ite_eq_left test] at ok
    · rw [ite_eq_right test] at ok
      exact sliceVanishes_append _ _ _ ok t
  · intro l h
    by_cases existsGood : ∃ t, MirrorCarry bits x r (l ++ [t])
    · obtain ⟨t, good⟩ := existsGood
      have bad := mt (fun h₁ => And.intro h₁ good.2) h
      push Not at bad
      obtain ⟨c, hlt, hw, bad⟩ := bad
      have lo : ¬ c.val < a.widths.bytecode.length := by
        intro bc
        have ok := good.1 c hlt hw
        rw [ite_eq_left bc] at bad ok
        exact bad ok
      rw [ite_eq_right lo] at bad
      refine le_trans ?_ ((sliceVanishes_card_le _ _ _ (degreeOf_fixedMirror _ _) bad).trans
        (by decide : 2 ≤ 3))
      refine Set.ncard_le_ncard ?_
      intro t ht
      have ok := (show MirrorCarry bits x r (l ++ [t]) from ht).1 c hlt hw
      rw [ite_eq_right lo] at ok
      exact ok
    · simp [not_exists.mp existsGood]

private theorem witness_digit {m n : ℕ}
    (e : (Fin m → Fin 2) → (Fin n → Fin 2) → F128)
    (bad : OneHotMirror.batchedResidual e ≠ 0) :
    ∃ p : MvPolynomial (Fin m) F128, p ≠ 0 ∧ (∀ i, p.degreeOf i ≤ 2) ∧
      ∀ r : Fin m → F128, bind₁ (Sum.elim (C ∘ r) X) (OneHotMirror.batchedResidual e) = 0 →
        eval r p = 0 := by
  classical
  have ex : ∃ y, eval y (OneHotMirror.batchedResidual e) ≠ 0 := by
    by_contra! h
    apply bad
    apply eq_zero_of_degreeOf_lt_card_of_eval_eq_zero (fun _ => Finset.univ)
    · intro i
      rw [Finset.card_univ, field_card_eq_two_pow_128]
      cases i with
      | inl i => exact (OneHotMirror.degreeOf_batchedResidual_left_le e i).trans_lt (by decide)
      | inr i => exact (OneHotMirror.degreeOf_batchedResidual_right_le e i).trans_lt (by decide)
    · exact fun y _ => h y
  obtain ⟨y, hy⟩ := ex
  let u := y ∘ Sum.inr
  let p := ∑ j : Fin m → Fin 2, eqPolynomial (j : Fin m → F128) *
    C (eval u (OneHotMirror.mirrorResidual (e j)))
  have value (r : Fin m → F128) :
      eval r p = eval (Sum.elim r u) (OneHotMirror.batchedResidual e) := by
    simp only [p, OneHotMirror.batchedResidual, map_sum, map_mul, eval_C, eval_rename,
      Sum.elim_comp_inl, Sum.elim_comp_inr]
  refine ⟨p, ?_, ?_, ?_⟩
  · intro hp
    apply hy
    have eq : Sum.elim (y ∘ Sum.inl) u = y := by funext i; cases i <;> rfl
    rw [← eq, ← value, hp, map_zero]
  · intro i
    apply (degreeOf_sum_le i _ _).trans
    exact Finset.sup_le fun j _ => (degreeOf_mul_C_le _ _ _).trans
      ((eqPolynomial_degreeOf _ _).trans (by decide))
  · intro r h
    rw [value, ← eval_fixedMirror, h, map_zero]

theorem failed_hot_residual (bits : BitTable a) (bad : ¬ ChunksOneHot a.widths (fieldTable bits)) :
    ∃ p : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128, p ≠ 0 ∧ (∀ i, p.degreeOf i ≤ 2) ∧
      ∀ x r, RouterMirrors bits x r → eval (Sum.elim x r) p = 0 := by
  rw [chunksOneHot_iff_mirrorResidual] at bad
  obtain ⟨c, fail⟩ := not_forall.mp bad
  have hw : digitWidth a.widths c ≠ 1 :=
    fun h => fail (Router.Cycles.oneBitMirrorResidual_vanishes a bits c h)
  by_cases addr : c.val < a.widths.bytecode.length + a.widths.ram.length
  · obtain ⟨p, hp, hd, vanish⟩ := witness_digit _ fail
    refine ⟨rename Sum.inr p, fun hz => hp (rename_eq_zero_of_injective Sum.inr_injective hz),
      degree_rename_le Sum.inr_injective p hd, ?_⟩
    intro x r ok
    rw [eval_rename, Sum.elim_comp_inr]
    apply vanish
    have cond := ok.1 c addr hw
    rw [ite_self, sliceVanishes_nil _ _ (degreeOf_fixedMirror _ _)] at cond
    exact cond
  · have len := c.isLt
    simp [Layout.constraintChunks, Layout.bytecodeChunks, Layout.ramChunks] at len
    let d : Fin 2 := ⟨c.val - (a.widths.bytecode.length + a.widths.ram.length), by omega⟩
    have index : c = posChunk a.widths d := by
      ext
      simp [d, posChunk, Layout.bytecodeChunks, Layout.ramChunks]
      omega
    rw [index] at fail
    have inj := posEmbedding_injective (m := a.logT) d (posChunk_width a.widths d)
    refine ⟨posMirrorResidual a bits d, fun hz => fail (rename_eq_zero_of_injective inj hz),
      ?_, fun _ _ ok => ok.2 d⟩
    apply degree_rename_le inj
    rintro (i|i)
    · exact (OneHotMirror.degreeOf_batchedResidual_left_le _ i).trans (by decide)
    · exact OneHotMirror.degreeOf_batchedResidual_right_le _ i

private theorem ram_digit (i : StageInput a) (c : Fin (Layout.constraintChunks a.widths).length)
    (lo : a.widths.bytecode.length ≤ c.val)
    (hi : c.val < a.widths.bytecode.length + a.widths.ram.length)
    (j : Fin (digitWidth a.widths c)) :
    let k := (a.widths.ram.take (c.val - a.widths.bytecode.length)).sum + j.val
    k < a.logKRam ∧ digitPoint i c j = coord (pointOf i.aRam) k := by
  have points := digitPointsOf_get i c
  let idx : Fin a.widths.ram.length := ⟨c.val - a.widths.bytecode.length, by omega⟩
  rw [points_layout, layoutDigitPoints, List.append_assoc,
    List.getElem?_append_right (by rw [Exec.length_chunkPoints]; exact lo),
    Exec.length_chunkPoints,
    List.getElem?_append_left (by rw [Exec.length_chunkPoints]; exact idx.isLt),
    chunk_coords _ _ _ _ idx.isLt, Option.some.injEq] at points
  have len := congrArg List.length points
  simp only [List.length_map, List.length_range, List.length_ofFn] at len
  have hh : j.val < a.widths.ram[idx.val] := len.symm ▸ j.isLt
  refine ⟨(Nat.add_lt_add_left hh _).trans_le (chunk_end_le _ idx), ?_⟩
  have he := congrArg (fun l : List F128 => l[j.val]?) points
  simp [hh, j.isLt] at he
  exact he.symm

private theorem pos_digit (i : StageInput a) (d : Fin 2) :
    digitPoint i (posChunk a.widths d) =
      fun h => pointOf i.x (posSlot d (Fin.cast (posChunk_width a.widths d) h)) := by
  have points := digitPointsOf_get i (posChunk a.widths d)
  rw [points_layout, layoutDigitPoints,
    List.getElem?_append_right (by
      simp [List.length_append, Exec.length_chunkPoints, posChunk, Layout.bytecodeChunks,
        Layout.ramChunks])] at points
  have sub : (posChunk a.widths d).val -
      (chunkPoints (pointOf i.aBc) a.widths.bytecode 0 ++
        chunkPoints (pointOf i.aRam) a.widths.ram 0).length = d.val := by
    simp [Exec.length_chunkPoints, posChunk, Layout.bytecodeChunks, Layout.ramChunks]
  rw [sub] at points
  funext h
  have small : h.val < 3 := (posChunk_width a.widths d) ▸ h.isLt
  have he := congrArg (fun l : Option (List F128) => (l.getD [])[h.val]?) points
  fin_cases d <;>
    simp [-List.ofFn_succ, small, EvalContext.slice, coord, posSlot,
      show 6 + h.val < 17 by omega, show 9 + h.val < 17 by omega] at he ⊢ <;> exact he.symm

theorem Reduced.mirror_final {claims : MemoryClaims native placement}
    {out : Bytecode.ConfiguredOutput a native occ} {bridge integer ports opening d}
    (red : Reduced claims out bridge integer ports opening d)
    {bits : BitTable a} (rows : (fun j => sheetZero (v.traceRow d j)) = fieldTable bits)
    (bc : (claims.bytecode occ, bits) ∈ Bytecode.configuredInputLanguage a native occ) :
    MirrorCarry bits claims.router.slot claims.router.cycle
      (List.ofFn (Fin.append claims.reads.aRam claims.reads.r₄)) := by
  have mirrors := red.mirrors
  rw [rows] at mirrors
  have unpack {n : ℕ} (p : Fin n → F128) : pointOf (Vector.ofFn p) = p := by
    funext i
    simp [pointOf]
  constructor
  · intro c hi hw
    split
    next lo =>
      rw [sliceVanishes_nil _ _ (degreeOf_fixedMirror _ _)]
      have hz := bc.2.2 c ⟨lo, hw⟩
      rw [Bytecode.mirrorResidualAtCycle, aeval_eq_bind₁] at hz
      exact hz
    next lo =>
      have ram := ram_digit (claims.nativeInput out) c (le_of_not_gt lo) hi
      rw [List.ofFn_fin_append, sliceVanishes_full _ _ _ (digitPoint (claims.nativeInput out) c)
        (fun j => by rw [List.length_append, List.length_ofFn]
                     exact (ram j).1.trans_le (Nat.le_add_right _ _))
        (fun j => by
          rw [(ram j).2, List.getD_eq_getElem?_getD,
            List.getElem?_append_left (by rw [List.length_ofFn]; exact (ram j).1)]
          simp only [MemoryClaims.nativeInput]
          erw [unpack claims.reads.aRam]
          have lt : (a.widths.ram.take (c.val - a.widths.bytecode.length)).sum +
              j.val < (readConfig native).logKRam := (ram j).1
          simp [coord, lt, (ram j).1]
          rfl),
        eval_fixedMirror]
      have hz := mirrors c hw
      simp only [MemoryClaims.nativeInput, unpack] at hz
      exact hz
  · intro digit
    have hz := mirrors (posChunk a.widths digit) (by
      unfold digitWidth
      rw [posChunk_width]
      decide)
    rw [pos_digit] at hz
    simp only [MemoryClaims.nativeInput, unpack] at hz
    rw [posMirrorResidual, eval_rename]
    have point : Sum.elim claims.router.slot claims.router.cycle ∘
        Sum.elim Sum.inr (fun h => Sum.inl (posSlot digit
          (Fin.cast (posChunk_width a.widths digit) h))) =
        Sum.elim claims.router.cycle (fun h => claims.router.slot (posSlot digit
          (Fin.cast (posChunk_width a.widths digit) h))) := by
      funext i
      cases i <;> rfl
    rw [point]
    exact hz

end BinaryJoltQed.Piop.Composition.Configured
