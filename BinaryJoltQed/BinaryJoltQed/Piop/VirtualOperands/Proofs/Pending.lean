import BinaryJoltQed.Piop.VirtualOperands.Pending

/-!
# Laws of the pending split

The split of the pending claim preserves its trace residual: the shares sum to it, whichever
provider receives it. The split succeeds exactly when the coefficient vector has one entry per
gather of the providers, every binary product has a gather, and a nonzero trace residual has a
provider to receive it. Every part keeps the word-bit point. With crossings alone the crossing
part receives the gather residual plus the memory target.

## Main results

* `Providers.split_total`: the shares sum to the trace residual.
* `Providers.split_isSome_iff`: when the split succeeds.
* `Providers.split_bitPoint`: every part keeps the word-bit point.
* `Providers.split_eq_none_of_length`: a coefficient vector of the wrong length fails.
* `Providers.split_crossings`: the RAM-only case.
* `Providers.split_eq_none_of_hash`: Keccak alone cannot receive a nonzero residual.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

variable {F : Type}

/-- The split without a prefix has no share. -/
theorem Split.empty_total [AddCommMonoid F] : (Split.empty : Split F).total = 0 := by
  simp [Split.empty, Split.total, Part.share]

/-- Only a nonempty coefficient slice contributes its share. -/
private theorem share_part [Zero F] (point : Fin 6 → F) (xs : List F) (share : F) :
    Part.share (part point xs share) = if xs = [] then 0 else share := by
  cases xs <;> simp [part, Part.share]

/-- Taking alternate entries preserves the first entry of any nonempty list. -/
private theorem everyOther_eq_nil (xs : List F) : everyOther xs = [] ↔ xs = [] := by
  match xs with
  | [] | [_] | _ :: _ :: _ => simp [everyOther]

/-- Only the last binary product can receive the residual, and only without Xbigint. -/
private theorem product_shares [AddCommMonoid F] (counts : List ℕ) (xs : List F)
    (point : Fin 6 → F) (bigint : ℕ) (residual : F) (valid : 0 ∉ counts) :
    (((slices counts xs).mapIdx fun index slice =>
      (⟨point, slice, if bigint = 0 ∧ index + 1 = counts.length then residual else 0⟩ :
        Part F)).map (·.residual)).sum =
      if bigint = 0 ∧ counts.sum ≠ 0 then residual else 0 := by
  induction counts generalizing xs with
  | nil => simp [slices]
  | cons count counts ih =>
    simp only [List.mem_cons, not_or] at valid
    simp only [slices, List.mapIdx_cons, List.length_cons, Nat.add_right_cancel_iff,
      List.map_cons, List.sum_cons]
    rw [ih _ valid.2]
    have head : count ≠ 0 := Ne.symm valid.1
    cases counts with
    | nil => simp [head]
    | cons next rest =>
      have tail : next ≠ 0 := fun h => valid.2 (List.mem_cons.mpr (.inl h.symm))
      simp [Nat.add_eq_zero_iff, head, tail]

/-- **Only the sum matters.** A successful split gives shares that sum to the trace residual. -/
theorem Providers.split_total [AddCommMonoid F] [DecidableEq F] {p : Providers}
    {pending : PendingClaim F} {exit : PortExit F} {s : Split F}
    (split : p.split pending exit = some s) : s.total = pending.trace exit := by
  simp only [Providers.split] at split
  split at split
  · contradiction
  rename_i enough
  split at split
  · contradiction
  rename_i accepted
  split at split
  · contradiction
  rename_i valid
  cases split
  have integerFits : p.integer ≤ pending.alphas.length := by omega
  have bigintFits : p.bigint ≤ (pending.alphas.drop (p.integer + p.products.sum)).length := by
    rw [List.length_drop]
    omega
  simp only [Split.total, share_part, product_shares _ _ _ _ _ valid, ite_self,
    everyOther_eq_nil, List.drop_eq_nil_iff]
  simp only [← List.length_eq_zero_iff, List.length_take_of_le integerFits,
    List.length_take_of_le bigintFits]
  by_cases bigint : p.bigint = 0
  · by_cases binary : p.products.sum = 0
    · by_cases integer : p.integer = 0
      · simp [bigint, binary, integer, List.drop_eq_nil_iff] at accepted ⊢
        grind
      · simp [bigint, binary, integer]
    · simp [bigint, binary, Nat.add_eq_zero_iff]
  · simp [bigint, Nat.add_eq_zero_iff]

/-- The split succeeds exactly when the coefficient vector has one entry per gather, every binary
product has a gather and, unless some provider receives the trace residual, that residual is
zero. -/
theorem Providers.split_isSome_iff [AddCommMonoid F] [DecidableEq F] (p : Providers)
    (pending : PendingClaim F) (exit : PortExit F) :
    (p.split pending exit).isSome ↔
      pending.alphas.length = p.gatherCount ∧ 0 ∉ p.products ∧
        (p.HasOwner ∨ pending.trace exit = 0) := by
  simp only [Providers.split, Providers.gatherCount, Providers.HasOwner, List.length_drop,
    List.drop_eq_nil_iff, Option.isSome_iff_ne_none, ne_eq, ite_eq_left_iff]
  grind

/-- A coefficient vector whose length is not the providers' gather count fails the split; for
example one coefficient with one crossing family. -/
theorem Providers.split_eq_none_of_length [AddCommMonoid F] [DecidableEq F] (p : Providers)
    (pending : PendingClaim F) (exit : PortExit F)
    (length : pending.alphas.length ≠ p.gatherCount) :
    p.split pending exit = none := by
  by_contra success
  exact length ((p.split_isSome_iff pending exit).mp (Option.isSome_iff_ne_none.mpr success)).1

/-- Optional parts copy the pending point when present. -/
private theorem part_bitPoint (point : Fin 6 → F) (xs : List F) (share : F) :
    ∀ q ∈ (part point xs share).toList, q.bitPoint = point := by
  cases xs <;> simp [part]

/-- Every part of a successful split carries the pending claim's word-bit point. -/
theorem Providers.split_bitPoint [AddCommMonoid F] [DecidableEq F] {p : Providers}
    {pending : PendingClaim F} {exit : PortExit F} {s : Split F}
    (split : p.split pending exit = some s) :
    ∀ part ∈ s.parts, part.bitPoint = pending.bitPoint := by
  simp only [Providers.split] at split
  split at split
  · contradiction
  split at split
  · contradiction
  split at split
  · contradiction
  cases split
  simp only [Split.parts, List.forall_mem_append]
  refine ⟨⟨⟨⟨part_bitPoint _ _ _, ?_⟩, part_bitPoint _ _ _⟩, part_bitPoint _ _ _⟩,
    part_bitPoint _ _ _⟩
  intro q hq
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hq
  rw [List.getElem_mapIdx]

/-- The two gathers of each crossing contribute one copy of the common coefficient. -/
private theorem everyOther_replicate (n : ℕ) (alpha : F) :
    everyOther (List.replicate (2 * n) alpha) = List.replicate n alpha := by
  induction n with
  | zero => rfl
  | succ n ih => simp [Nat.mul_succ, List.replicate_succ, everyOther, ih]

/-- **RAM-only prefix.** With crossings and Keccak alone and one copy of $\alpha$ per gather, the
crossing part receives the gather residual plus every port field, one coefficient per occupied
family. -/
theorem Providers.split_crossings [AddCommMonoid F] [DecidableEq F] {crossings hash : ℕ}
    (occupied : crossings ≠ 0) (bitPoint : Fin 6 → F) (alpha residual : F) (exit : PortExit F) :
    let pending : PendingClaim F :=
      ⟨bitPoint, List.replicate (hash + 2 * crossings) alpha, residual⟩
    (⟨0, [], 0, hash, crossings⟩ : Providers).split pending exit =
      some ⟨none, [], none, part bitPoint (List.replicate hash alpha) 0,
        some ⟨bitPoint, List.replicate crossings alpha, pending.trace exit⟩⟩ := by
  have len : (List.replicate hash alpha).length = hash := List.length_replicate
  have paired : 2 * crossings ≠ 0 := by omega
  simp [Providers.split, List.replicate_add, -List.replicate_append_replicate,
    List.take_left' len, List.drop_left' len, slices, everyOther_replicate, part, occupied, paired]

/-- With Keccak gathers alone, a nonzero trace residual fails the split. -/
theorem Providers.split_eq_none_of_hash [AddCommMonoid F] [DecidableEq F] (hash : ℕ)
    (pending : PendingClaim F) (exit : PortExit F) (nonzero : pending.trace exit ≠ 0) :
    (⟨0, [], 0, hash, 0⟩ : Providers).split pending exit = none := by
  by_contra success
  have accepted := (split_isSome_iff _ pending exit).mp (Option.isSome_iff_ne_none.mpr success)
  simp [HasOwner, nonzero] at accepted

end BinaryJoltQed.Piop.VirtualOperands
