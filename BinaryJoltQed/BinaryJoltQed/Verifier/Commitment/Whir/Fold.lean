import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Fold
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Formulas

/-!
# Round updates and the leaf fold agree with the formulas

This module states that the executable round update and leaf fold compute the reference
formulas of `Spec/Formulas`.

## Main results

* `nextClaim_eq`: `nextClaim` gives `claimSpec` when the forms agree and `none` otherwise.
* `foldLeaf_eq`: `foldLeaf` gives `foldSpec` on a leaf of the scheduled width.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- A zero-preserving pair fold reads consecutive entries of the zero-extended input. -/
theorem foldPairs_getD (combine : F128 → F128 → F128) (hZero : combine 0 0 = 0)
    (xs : List F128) (j : Nat) :
    (foldPairs combine xs).getD j 0 =
      combine (xs.getD (2 * j) 0) (xs.getD (2 * j + 1) 0) := by
  induction j generalizing xs with
  | zero =>
    match xs with
    | [] | [_] | _ :: _ :: _ => simp [foldPairs, hZero]
  | succ j ih =>
    rw [Nat.mul_succ]
    match xs with
    | [] | [_] => simp [foldPairs, hZero]
    | _ :: _ :: rest => simp only [foldPairs, List.getD_cons_succ, ih rest]

/-- The first challenge combines adjacent entries before the remaining leaf rounds. -/
private theorem foldSpec_cons (r : Challenge) (rs : List Challenge) (f : Nat → F128) (y : F128) :
    foldSpec (r :: rs) f y = foldSpec rs
      (fun j => (1 + r.a) * f (2 * j) + (r.a + r.b * y) * f (2 * j + 1)) y := by
  delta foldSpec
  rfl

/-- A leaf fold depends only on the first $2^k$ lanes for $k$ rounds. -/
private theorem foldLevels_leaf (rounds : List Challenge) (lanes : List F128)
    (f : Nat → F128) (y : F128) (h : ∀ j < 2 ^ rounds.length, lanes.getD j 0 = f j) :
    foldLevels (fun challenge => foldRound challenge y) rounds lanes = foldSpec rounds f y := by
  induction rounds generalizing lanes f with
  | nil =>
    have hFirst := h 0 (by simp)
    cases lanes <;> exact hFirst
  | cons r rs ih =>
    rw [foldSpec_cons]
    refine ih (foldPairs (foldRound r y) lanes)
      (fun j => (1 + r.a) * f (2 * j) + (r.a + r.b * y) * f (2 * j + 1)) ?_
    intro j hj
    have hZero : foldRound r y 0 0 = 0 := by cases r <;> simp [foldRound]
    rw [List.length_cons, pow_succ] at h
    rw [foldPairs_getD _ hZero, h (2 * j) (by omega), h (2 * j + 1) (by omega)]
    cases r <;> simp [foldRound, Challenge.a, Challenge.b] <;> ring

/-- The round update returns `claimSpec` when the round message and the challenges have the same
form, and `none` otherwise. It holds for every claim, message and challenge. -/
theorem nextClaim_eq (σ : F128) (round : Round) (challenge : Challenge) :
    nextClaim σ round challenge =
      if round.isAffine = challenge.isAffine then some (claimSpec σ round challenge) else none := by
  cases round <;> cases challenge <;>
    simp [nextClaim, claimSpec, Round.isAffine, Challenge.isAffine, Challenge.a, Challenge.b] <;> ring

/-- The leaf fold equals `foldSpec` on the leaf's field elements, when the leaf has
$2^{|\mathrm{rounds}|}$ elements of 16 bytes and its index is in range. Authentication gives
both premises at a scheduled level. With no rounds, both sides are the leaf's first element. -/
theorem foldLeaf_eq (rounds : Array Challenge) (leaves : Leaves) (leaf : Nat) (y : F128)
    (hWidth : leaves.width = 16 * 2 ^ rounds.size) (hLeaf : leaf < leaves.count) :
    foldLeaf rounds leaves leaf y = foldSpec rounds.toList (leaves.elem leaf) y := by
  -- The two folds agree even on the zero extension beyond the authenticated leaves.
  have _ := hLeaf
  have hLanes : leaves.width / 16 = 2 ^ rounds.toList.length := by
    rw [hWidth, Nat.mul_div_cancel_left _ (by decide), Array.length_toList]
  rw [foldLeaf, hLanes]
  refine foldLevels_leaf rounds.toList _ (leaves.elem leaf) y ?_
  intro j hj
  rw [List.getD_eq_getElem?_getD, getElem?_pos _ _ (by simpa using hj),
    List.getElem_map, List.getElem_range, Option.getD_some]

end BinaryJoltQed.Verifier.Whir
