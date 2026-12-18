import BinaryJoltQed.Piop.Integer.Records.Defs.Admission
import BinaryJoltQed.Spec.Proofs.Selection
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# Recovering the physical M layout

Admission tries the interleaved and separate advice layouts before trying padding.
The selected candidate records the pointer width. The last trial changes only the ranks.

## Main definitions

* `Trial` describes a layout before the optional padding step.
* `reservedLayout` accounts for the final choice of rank count.

## Main results

* `selected_parameters` recovers the choices that generated the admitted integer descriptor.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Spec Bytecode Verifier
open private candidateLayout firstChoice from BinaryJoltQed.Spec.Proofs.Selection

variable {cfg : Configuration} {t : ℕ} {header : Header cfg t}
  {capacities : Fin mClassCount → ℕ}

/-- All members of the baseline suffix use counts from the pointer frontier. -/
private theorem baselineMember {used : ℕ} {area : ℕ → ℕ} {xs : List ℕ}
    (h : baselinePointers t used area = some xs) : ∀ x ∈ xs, x ∈ pointerFrontier t := by
  simp only [baselinePointers, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
    Option.some.injEq] at h
  obtain ⟨_, _, _, _, rfl⟩ := h
  exact fun _ hx => List.dropWhile_subset _ hx

/-- Upgrading the pointer chooses either the original count or one from the suffix. -/
private theorem upgradedMember (rows : ℕ) (sheets : ℕ → ℕ) (start : ℕ) (xs : List ℕ)
    (pos : ∀ x ∈ start :: xs, x ∈ pointerFrontier t) :
    upgradePointer t rows sheets start xs ∈ pointerFrontier t := by
  induction xs generalizing start with
  | nil => exact pos _ List.mem_cons_self
  | cons x xs ih =>
    rw [upgradePointer]
    split
    · exact ih _ (fun y hy => pos y (List.mem_cons_of_mem _ hy))
    · exact pos _ List.mem_cons_self

/-- A candidate before the padding trial. -/
private def Trial (t : ℕ) (capacities : Fin mClassCount → ℕ) (layout : IntegerPlacement) :
    Prop :=
  ∃ interleave chunks, chunks ∈ pointerFrontier t ∧
    layout = adviceLayout capacities interleave chunks

/-- A selected nonempty candidate uses the advice layout at an allowed pointer width. -/
private theorem integerTrial {addresses : List AddressChoice} {interleave : Bool} {c : Candidate}
    (h : selectInteger header capacities addresses interleave = some c) :
    ∃ layout, c.placement.integer = some layout ∧ Trial t capacities layout := by
  simp only [selectInteger, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨_, _, xs, base, h⟩ := h
  cases xs with
  | nil => contradiction
  | cons start upgrades =>
    dsimp only at h
    have head := h
    obtain ⟨choice, _, place⟩ := List.mem_filterMap.mp (firstChoice head)
    simp only [Option.bind_eq_some_iff] at place
    obtain ⟨_, _, place⟩ := place
    exact ⟨_, candidateLayout place, interleave, _,
      upgradedMember _ _ _ _ (baselineMember base), rfl⟩

/-- The last trial rounds the reserved rank count without changing the word or pointer
format. -/
def reservedLayout (capacities : Fin mClassCount → ℕ) (interleave : Bool) (chunks : ℕ)
    (padded : Bool) : IntegerPlacement :=
  let base := adviceLayout capacities interleave chunks
  if padded then { base with ranks := 2 ^ Nat.clog 2 base.ranks } else base

-- CHECK: crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::padded
-- keeps the chosen format. `selected_packing` takes the nonempty census from the front.
/-- Recover the actual padding choice and an allowed pointer count for a placement with
reserved M records. -/
theorem selected_parameters {b : ℕ} {placement : Spec.Placement}
    (h : selectedPlacement header b = some placement)
    (live : (∑ opcode, placement.integerCapacity opcode) ≠ 0) :
    ∃ interleave chunks padded, chunks ∈ pointerFrontier t ∧
      placement.integer = some (reservedLayout placement.integerCapacity interleave chunks padded) := by
  rw [selectedCapacity h] at live ⊢
  simp only [selectedPlacement, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at h
  obtain ⟨retained, head, h⟩ := h
  split at h
  · rename_i empty
    exact False.elim (live empty)
  · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨interleaved, hi, h⟩ := Option.bind_eq_some_iff.mp h
    have valid := integerTrial hi
    split at h
    case' isTrue =>
      obtain ⟨separate, hs, h⟩ := Option.bind_eq_some_iff.mp h
      have selected : ∃ l, (if separate.placement.logSheets ≤ interleaved.placement.logSheets
          then separate else interleaved).placement.integer = some l ∧ Trial t header.integerCapacity l := by
        split
        · exact integerTrial hs
        · exact valid
      clear valid
      rename' selected => valid
      generalize (if separate.placement.logSheets ≤ interleaved.placement.logSheets
          then separate else interleaved) = chosen at valid h
    all_goals
      obtain ⟨layout, hl, interleave, chunks, allowed, rfl⟩ := valid
      rw [Option.bind_some, hl] at h
      dsimp only at h
      split at h
      · rename_i trial ht
        split at h
        · rw [← Option.some.inj h, candidateLayout ht]
          exact ⟨interleave, chunks, true, allowed, rfl⟩
        · rw [← Option.some.inj h, hl]; exact ⟨interleave, chunks, false, allowed, rfl⟩
      · rw [← Option.some.inj h, hl]; exact ⟨interleave, chunks, false, allowed, rfl⟩

end BinaryJoltQed.Piop.Integer.Records
