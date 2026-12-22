import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LateParameters
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native

/-!
# The base checks at one read address

A late record point can select any row, including an inactive one. The base
coefficients separate the digit tests at the earlier address. Only the carry
and padding equations are independent of that address.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Verifier.Transcript (F128)
open Spec.Epoch1 (PlacedHeader)
open Reduce.Ports hiding portBoundsMember portOneHotMember
open Reduce.Ports.Epoch1
open private select_slot certificate needsMirror from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks
open private base_certificate from BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Certificates

/-- The mirror test at just one point, together with the inactive padding tests. -/
def BaseTestAt {bits : ℕ} (a : Fin (pointerWidth bits) → Bool) (s : F128)
    (p : Fin bits → F128) : Prop :=
  (∀ i : Fin (pointerChunks bits), digitWidth bits i ≠ 1 →
    (directRead p i).apply a * (directRead (fun j => 1 + p j) i).apply a =
      Protocol.mirrorTarget (digitPoint p i)) ∧
  ∀ i : Fin (pointerChunks bits), (paddingRead i).apply a * (1 + s) = 0

/-- The predicate for restriction in the read address. No other read input or
late draw occurs here. Occupancy is by reservation, even when the census is zero. -/
def BasePoint (frame : PlacedHeader) (bits : PlacedBits frame)
    (address : Fin frame.logKRam → F128) : Prop :=
  ∀ f ∈ occupiedFamilies (portGeometry frame),
    ∀ g : Vertex ((Geometry.ofPlaced frame).recordBits f),
      selector (.ofPlaced frame) f g * (placedRows frame bits f g).carryAt = 0 ∧
      BaseTestAt (placedRows frame bits f g).baseAux (selector (.ofPlaced frame) f g) address

private theorem coefficients_iff {bits : ℕ} (a : Fin (pointerWidth bits) → Bool)
    (s : F128) (p : Fin bits → F128) :
    (∀ w b, certificate a s p w b = 0) ↔ BaseTestAt a s p := by
  constructor
  · intro h
    constructor
    · intro i hi
      have hc : needsMirror bits i = true := by simp [needsMirror, hi]
      have hMem : i ∈ certifiedChunks (needsMirror bits) := by simp [certifiedChunks, hc]
      specialize h (fun j => if j.val = i then 1 else 0) 0
      unfold certificate at h
      rw [Finset.sum_eq_single_of_mem i hMem] at h
      · apply CharTwo.add_eq_zero.mp
        simpa [certifiedWeight, hc] using h
      · intro j hJ hne
        simp [certifiedWeight, (Finset.mem_filter.mp hJ).2, hne]
    · intro i
      specialize h 0 (fun j => if j = i then 1 else 0)
      simpa [certificate, certifiedWeight] using h
  · rintro ⟨hMirror, hPad⟩ w b
    unfold certificate
    rw [Finset.sum_mul]
    refine (congrArg₂ (· + ·) ?_ ?_).trans (zero_add (0 : F128))
    · refine Finset.sum_eq_zero fun i hi => ?_
      have hne : digitWidth bits i ≠ 1 := by
        simpa [certifiedChunks, needsMirror] using hi
      rw [hMirror i hne, CharTwo.add_self_eq_zero, mul_zero]
    · exact Finset.sum_eq_zero fun i _ => by rw [mul_assoc, hPad, mul_zero]

/-- Equivalent coefficient form for a restriction proof. Both vectors range
independently, with no coordinates for mirrors of one-bit digits. -/
theorem BaseTestAt.iff_coefficients {bits : ℕ} (a : Fin (pointerWidth bits) → Bool)
    (s : F128) (p : Fin bits → F128) :
    let mirrored := fun i : Fin (pointerChunks bits) => digitWidth bits i != 1
    BaseTestAt a s p ↔
      ∀ (w : {i // mirrored i = true} → F128) (b : Fin (pointerChunks bits) → F128),
        (∑ i ∈ certifiedChunks mirrored, certifiedWeight (mirrored := mirrored) w i *
          ((directRead p i).apply a * (directRead (fun j => 1 + p j) i).apply a +
            Protocol.mirrorTarget (digitPoint p i))) +
          (∑ i, b i * (paddingRead i).apply a) * (1 + s) = 0 :=
  (coefficients_iff a s p).symm

private theorem base_rows_iff {G : Geometry} (I : Input G) (T : Tables G) (f : StraddleFamily) :
    (∀ p : Parameters G f, (portOneHotMember G f I p).sum T = 0 ∧
      (portBoundsMember G f I p).sum T = 0) ↔
    ∀ g, selector G f g * (T f g).carryAt = 0 ∧
      BaseTestAt (T f g).baseAux (selector G f g) I.shared.address := by
  simp only [base_certificate, portBounds_sum, mul_assoc]
  constructor
  · intro h g
    constructor
    · have hb := (h ⟨0, 0, none, vertexPoint g, 1, 0, 0⟩).2
      simpa only [one_mul, select_slot] using hb
    · apply (coefficients_iff _ _ _).mp
      intro w b
      have hm := (h ⟨0, 0, none, vertexPoint g, 0, w, b⟩).1
      dsimp only at hm
      rw [select_slot] at hm
      exact hm
  · intro h p
    constructor
    · exact Finset.sum_eq_zero fun g _ => mul_eq_zero_of_right _
        ((coefficients_iff _ _ _).mpr (h g).2 p.baseMirror p.basePadding)
    · exact Finset.sum_eq_zero fun g _ => by rw [(h g).1, mul_zero, mul_zero]

variable {frame : PlacedHeader} {bits : PlacedBits frame} {f : StraddleFamily}
    {address : Fin frame.logKRam → F128}

/-- Exact specialization of the two member sums with every base coefficient
free, keeping the input (in particular the read address) fixed. -/
theorem BasePoint.iff_members (I : Input (.ofPlaced frame)) :
    BasePoint frame bits I.shared.address ↔
      ∀ f ∈ occupiedFamilies (portGeometry frame), ∀ p : Parameters (.ofPlaced frame) f,
        (portOneHotMember (.ofPlaced frame) f I p).sum (placedRows frame bits) = 0 ∧
        (portBoundsMember (.ofPlaced frame) f I p).sum (placedRows frame bits) = 0 :=
  ⟨fun h f occ => (base_rows_iff I (placedRows frame bits) f).mpr (h f occ),
   fun h f occ => (base_rows_iff I (placedRows frame bits) f).mp (h f occ)⟩

/-- At the actual read address, varying only the full late vector recovers
the row tests. Neither base member observes the store's protection weight. -/
theorem late_base_point {I : Input (.ofPlaced frame)}
    (all : ∀ z, EqAt I (placedRows frame bits) z) :
    BasePoint frame bits I.shared.address := by
  apply (BasePoint.iff_members I).mpr
  intro f occ p
  let G := Geometry.ofPlaced frame
  let q := {p with protectionWeight := if G.ports.protects f then some (0 : F128) else none}
  have hot : (portOneHotMember G f I q).sum (placedRows frame bits) = 0 :=
    LateParameters.family_checks all occ p 0 .portOneHot (by cases f <;> simp [kinds])
  have bounds : (portBoundsMember G f I q).sum (placedRows frame bits) = 0 :=
    LateParameters.family_checks all occ p 0 .portBounds (by cases f <;> simp [kinds])
  rw [base_certificate] at hot ⊢
  rw [portBounds_sum] at bounds ⊢
  exact ⟨hot, bounds⟩

/-- Requiring the pointwise predicate at every address supplies the two base
conjuncts of the placed certificates for every earlier input and parameter. -/
theorem BasePoint.all_members (all : ∀ p, BasePoint frame bits p)
    (occ : f ∈ occupiedFamilies (portGeometry frame)) (I : Input (.ofPlaced frame))
    (p : Parameters (.ofPlaced frame) f) :
    (portOneHotMember (.ofPlaced frame) f I p).sum (placedRows frame bits) = 0 ∧
    (portBoundsMember (.ofPlaced frame) f I p).sum (placedRows frame bits) = 0 :=
  (BasePoint.iff_members I).mp (all I.shared.address) f occ p

/-- Only universal address tests give the full mirror premise of a checked pointer. -/
theorem BasePoint.checked (all : ∀ p, BasePoint frame bits p)
    (occ : f ∈ occupiedFamilies (portGeometry frame))
    (g : Vertex ((Geometry.ofPlaced frame).recordBits f)) :
    CheckedPointer (bits := frame.logKRam) (placedRows frame bits f g).baseAux
      (selector (.ofPlaced frame) f g) :=
  ⟨fun p => (all p f occ g).2.1, (all 0 f occ g).2.2⟩

open private pointer_zero from BinaryJoltQed.Piop.Reduce.Ports.Proofs.RowDecode

/-- On inactive rows the universal tests force the base indicators to zero.
This says nothing about the store increment. -/
theorem BasePoint.inactive (all : ∀ p, BasePoint frame bits p)
    (occ : f ∈ occupiedFamilies (portGeometry frame))
    (g : Vertex ((Geometry.ofPlaced frame).recordBits f))
    (off : (frame.census f).live ≤ vertexIndex g) :
    ∀ j, (placedRows frame bits f g).baseAux j = false := by
  have checked := BasePoint.checked all occ g
  have high : ¬vertexIndex g < (Geometry.ofPlaced frame).live f := Nat.not_lt.mpr off
  have sel : selector (.ofPlaced frame) f g = 0 := by simp [selector, bitValue, high]
  rw [sel] at checked
  exact pointer_zero (bits := frame.logKRam) checked

/-- An allocated rank selects a vertex without any live-rank hypothesis. -/
theorem BasePoint.at_rank (h : BasePoint frame bits address) (i : ℕ) (hi : i < frame.ranks f) :
    ∃ g : Vertex ((Geometry.ofPlaced frame).recordBits f), vertexIndex g = i ∧
      selector (.ofPlaced frame) f g * (placedRows frame bits f g).carryAt = 0 ∧
      BaseTestAt (placedRows frame bits f g).baseAux (selector (.ofPlaced frame) f g) address := by
  let m := (Geometry.ofPlaced frame).recordBits f
  have bound : i < 2 ^ m := hi.trans_le (frame.ranks_le_pow f)
  let g : Vertex m := finFunctionFinEquiv.symm ⟨i, bound⟩
  have reserved : frame.ranks f ≠ 0 := by omega
  have active : (portGeometry frame).occupied f = true := by simp [portGeometry, reserved]
  exact ⟨g, congrArg Fin.val (finFunctionFinEquiv.apply_symm_apply (⟨i, bound⟩ : Fin (2 ^ m))),
    h f (List.mem_filter.mpr ⟨by cases f <;> simp, active⟩) g⟩

section Bounds

open private Native.digit Native.digit_bound Native.digits_bound from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native
open private indicator_at from BinaryJoltQed.Piop.Composition.Proofs.Honest.Indicators
open private indicator_length from BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization

private theorem indicator_name {n : ℕ} (i : Fin (pointerChunks n))
    (j : Fin (2 ^ digitWidth n i - 1)) :
    placedIndicator n (digitCell i j) = ⟨digitStart n i, digitWidth n i, j.val + 1⟩ := by
  have hit := indicator_at i j
  have inside : (digitCell i j).val < (Spec.pointerIndicators (pointerWidths n)).flatten.length := by
    change _ < (Spec.pointerIndicators (Spec.straddleWidths n)).flatten.length
    rw [indicator_length]
    exact (digitCell i j).isLt
  rw [List.getElem?_eq_getElem inside] at hit
  exact Option.some.inj hit

/-- The carry factor reads just the maximal indicator. Even if several
indicators are set, a zero factor precludes selecting the maximum. -/
private theorem strict_digit {n : ℕ} (read : Spec.PointerIndicator → Bool)
    (i : Fin (pointerChunks n))
    (stop : (digitRead (bits := n) i (fun d => if d + 1 = 2 ^ digitWidth n i then 1 else 0)).apply
      (fun j => read (placedIndicator n j)) = 0) :
    Native.digit read (digitStart n i) (digitWidth n i) + 2 ^ digitStart n i <
      2 ^ (digitStart n i + digitWidth n i) := by
  rw [digit_apply] at stop
  have zero_ne_max : 0 + 1 ≠ 2 ^ digitWidth n i := by
    intro eq
    rw [Finset.sum_eq_zero] at stop
    · simp only [ite_eq_left eq, add_zero] at stop
      exact one_ne_zero stop
    · intro j _
      have := j.isLt
      omega
  unfold Native.digit
  cases found : (Spec.digitChoices (digitStart n i) (digitWidth n i)).find? read with
  | none =>
    have pos : 0 < digitWidth n i := Nat.pos_of_ne_zero fun eq =>
      zero_ne_max (by rw [eq, pow_zero, Nat.zero_add])
    change 0 + 2 ^ digitStart n i < 2 ^ (digitStart n i + digitWidth n i)
    rw [Nat.zero_add]
    exact Nat.pow_lt_pow_right (by decide) (by omega)
  | some d =>
    have selected := List.find?_some found
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp (List.mem_of_find?_eq_some found)
    have inside : k < 2 ^ digitWidth n i - 1 := List.mem_range.mp hk
    change (k + 1) * 2 ^ digitStart n i + 2 ^ digitStart n i <
      2 ^ (digitStart n i + digitWidth n i)
    rw [← Nat.succ_mul, pow_add, Nat.mul_comm (2 ^ digitStart n i)]
    refine Nat.mul_lt_mul_of_pos_right ?_ (Nat.two_pow_pos _)
    by_contra high
    have maxDigit : k + 1 + 1 = 2 ^ digitWidth n i := by omega
    let j : Fin (2 ^ digitWidth n i - 1) := ⟨k, inside⟩
    have hit : read (placedIndicator n (digitCell i j)) = true := by
      rw [indicator_name]
      exact selected
    rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ j)] at stop
    · have last : j.val + 1 + 1 = 2 ^ digitWidth n i := maxDigit
      simp only [ite_eq_right zero_ne_max, ite_eq_left last, hit, show bitValue true = 1 from rfl,
        add_zero, zero_add, mul_one] at stop
      exact one_ne_zero stop
    · intro l _ ne
      have other : l.val + 1 + 1 ≠ 2 ^ digitWidth n i := by
        intro eq
        apply ne
        apply Fin.ext
        change l.val = k
        omega
      simp only [ite_eq_right zero_ne_max, ite_eq_right other, add_zero, zero_mul]

/-- One strict digit bound makes the telescoping bound strict, regardless of
the indicators in the other digits. -/
private theorem strict_digits (read : Spec.PointerIndicator → Bool) (widths : List ℕ)
    (shift i : ℕ) (inside : i < widths.length)
    (stop : let s := shift + (widths.take i).sum
            let w := widths[i]?.getD 0
            Native.digit read s w + 2 ^ s < 2 ^ (s + w)) :
    (widths.zipIdx.map fun wi =>
      Native.digit read (shift + (widths.take wi.2).sum) wi.1).sum + 2 ^ shift <
        2 ^ (shift + widths.sum) := by
  induction widths generalizing shift i with
  | nil => simp at inside
  | cons w ws ih =>
    simp only [List.zipIdx_cons, List.zipIdx_succ, List.map_cons, List.map_map,
      Function.comp_def, List.take_zero, List.sum_nil, List.sum_cons, Nat.add_zero,
      List.take_succ_cons, ← Nat.add_assoc]
    rw [Nat.add_comm (Native.digit read shift w), Nat.add_assoc]
    cases i with
    | zero =>
      simp only [List.take_zero, List.sum_nil, Nat.add_zero, List.getElem?_cons_zero,
        Option.getD_some] at stop
      exact lt_of_lt_of_le (Nat.add_lt_add_left stop _) (Native.digits_bound read ws (shift + w))
    | succ i =>
      apply lt_of_le_of_lt (Nat.add_le_add_left (Native.digit_bound read shift w) _)
      apply ih (shift + w) i (by simpa using inside)
      simpa only [List.take_succ_cons, List.sum_cons, List.getElem?_cons_succ,
        ← Nat.add_assoc] using stop

/-- A single address suffices for the numerical bound on both decoded RAM
words. This uses the masked carry equation alone, even on malformed digits. -/
theorem BasePoint.two_word_bound (h : BasePoint frame bits address) (i : ℕ)
    (live : i < (frame.census f).live) :
    (frame.decodeRow (placedSheets frame bits) f i).baseWord + 1 < 2 ^ frame.logKRam := by
  obtain ⟨g, index, noCarry, _⟩ := h.at_rank i (live.trans_le (frame.census_live_le_ranks f))
  have sel : selector (.ofPlaced frame) f g = 1 := by
    have low : vertexIndex g < (Geometry.ofPlaced frame).live f := by rw [index]; exact live
    simp [selector, bitValue, low]
  rw [sel, one_mul, Row.carryAt, Finset.prod_eq_zero_iff] at noCarry
  obtain ⟨j, _, stop⟩ := noCarry
  let read := fun d => frame.readRecord (placedSheets frame bits)
    (.crossing (.base f (vertexIndex g) d))
  have small := strict_digit (n := frame.logKRam) read j stop
  have inside : j.val < (pointerWidths frame.logKRam).length := by
    rw [widths_length]
    exact j.isLt
  have bound := strict_digits read (pointerWidths frame.logKRam) 0 j.val inside
    (by simp only [Nat.zero_add]; exact small)
  have total : (pointerWidths frame.logKRam).sum = frame.logKRam := Spec.straddleSum _
  simp only [Nat.zero_add, pow_zero, total] at bound
  rw [← index]
  change Spec.readPointer (Spec.straddleWidths frame.logKRam) read + 1 < 2 ^ frame.logKRam
  rw [Spec.readPointer, Spec.pointerIndicators, List.map_map]
  exact bound

end Bounds

end BinaryJoltQed.Piop.Composition.Epoch1
