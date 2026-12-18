import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Bound
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Stream

/-!
# Charging WHIR stream reads to admission

The fields and nonces have exact sizes. Each new Merkle path adds at most the depth of
the tree to the sibling count, so the capacity charge also covers repeated path joins.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- Every valid level has exactly one difficulty per fold. -/
private theorem folds_of_valid {xs : List Level} {n r : Nat} {prev : Option Level}
    (h : validLevels xs n prev r) : ∀ l ∈ xs, l.foldBits.size = l.k := by
  induction xs generalizing n prev with
  | nil => simp
  | cons x xs ih =>
    rw [validLevels, Bool.and_eq_true] at h
    intro l hl
    rcases List.mem_cons.mp hl with rfl | tail
    · have good := h.1
      simp only [Level.validAt, Bool.and_eq_true, beq_iff_eq, and_assoc] at good
      exact good.2.2.2.2.1
    · exact ih h.2 l tail

/-- A scheduled fold run and its difficulty array have the same length. -/
theorem Schedule.fold_count {s : Schedule} (h : s.valid) {l : Level} (hl : l ∈ s.levels.toList) :
    l.foldBits.size = l.k :=
  folds_of_valid (xs := s.levels.toList) (n := s.mu) (prev := none) (r := s.res)
    (Bool.and_eq_true_iff.mp h).2 l hl

namespace OpeningWireBound

/-- One step of the sibling counter, carrying the count and previous position. -/
private def pathStep (d x : Nat) (state : Nat × Nat) :
    Option (ForInStep (Nat × Nat)) := do
  let (prev, count) := state
  guard (prev < x ∧ x < 2^d)
  let height := (prev ^^^ x).log2 + 1
  guard (2 ≤ count + height)
  pure (.yield (x, count + height - 2))

/-- Each new position contributes at most one missing sibling per layer. -/
private theorem paths_le {d prev count : Nat} {xs : List Nat} {result : Nat × Nat}
    (hp : prev < 2^d) (h : forIn xs (prev, count) (pathStep d) = some result) :
    result.2 ≤ count + xs.length * d := by
  induction xs generalizing count prev with
  | nil => cases h; simp
  | cons x xs ih =>
    rw [List.forIn_cons] at h
    by_cases good : prev < x ∧ x < 2^d
    · by_cases enough : 2 ≤ count + ((prev ^^^ x).log2 + 1)
      · simp only [pathStep, guard, good, enough, ite_true, pure_bind] at h
        have tail := ih good.2 h
        have hx := Nat.xor_lt_two_pow hp good.2
        have depth : (prev ^^^ x).log2 ≤ d := by
          by_cases hz : prev ^^^ x = 0
          · simp [hz]
          · exact le_of_lt ((Nat.log2_lt hz).mpr hx)
        rw [List.length_cons, Nat.succ_mul]
        omega
      · simp [pathStep, guard, good, enough] at h
    · simp [pathStep, guard, good] at h

/-- The sibling counter starts with one full path and continues on the tail. -/
private theorem sibling_le {d : Nat} {ps : Array Nat} {n : Nat}
    (h : siblingCount d ps = some n) : n ≤ ps.size * d := by
  unfold siblingCount at h
  obtain ⟨prev, first, rest⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨hpos, _⟩ := getElem?_eq_some_iff.mp first
  by_cases hp : prev < 2^d
  · simp only [guard, hp, ite_true, pure_bind] at rest
    obtain ⟨result, run, eq⟩ := Option.bind_eq_some_iff.mp rest
    rw [Subarray.forIn_eq_forIn_toList] at run
    have list : (ps.toSubarray 1).toList = ps.toList.drop 1 := by
      rw [Subarray.toList_eq_drop_take]
      simp [Array.start_toSubarray, Array.stop_toSubarray,
        Nat.min_eq_left (show 1 ≤ ps.size from hpos), List.take_of_length_le]
    rw [list] at run
    have bound := paths_le (xs := ps.toList.drop 1) (count := d) hp run
    change some result.2 = some n at eq
    rw [Option.some.inj eq, List.length_drop, Array.length_toList] at bound
    rw [show ps.size * d = (ps.size - 1) * d + d by
      rw [← Nat.succ_mul, show (ps.size - 1).succ = ps.size by omega]]
    omega
  · simp [guard, hp] at rest

/-- Passing hints fit both the row and the sibling charges. -/
private theorem hints_le {l : Level} {ps : Array Nat}
    (h : (hintSiblings l ps).isSome) :
    ps.size * l.leafBytes + (hintSiblings l ps).getD 0 * 32 ≤ (merkle l).bytes := by
  unfold hintSiblings at h ⊢
  split at h
  · contradiction
  rename_i good
  simp only [good, ite_false]
  have cap : ps.size ≤ Wire.capacity l := by omega
  have rows := Nat.mul_le_mul_right l.leafBytes cap
  cases hk : l.kind with
  | exact =>
    simp only [hk] at h
    split at h
    · rename_i heq; simp [merkle, Level.isJohnson, hk, heq]
    · contradiction
  | johnson q bits =>
    simp only [hk] at h
    obtain ⟨n, hn⟩ := Option.isSome_iff_exists.mp h
    have siblings := (sibling_le hn).trans (Nat.mul_le_mul_right l.d cap)
    simp only [merkle, Level.isJohnson, hk, ite_true, hn, Option.getD_some]
    omega

/-- Project the admission fold to a sum of byte charges. -/
private theorem charge_sum (xs : List OpeningWireBound) (a : OpeningWireBound) :
    (xs.foldl add a).bytes = a.bytes + (xs.map OpeningWireBound.bytes).sum := by
  induction xs generalizing a with
  | nil => simp
  | cons x xs ih => simp [ih, add, Nat.add_assoc]

/-- The byte total distributes over successive runs. -/
theorem total_append (xs ys : List Message) :
    totalLength (xs ++ ys) = totalLength xs + totalLength ys := by
  simp [totalLength]

/-- A fold charges all its slots and precisely its enabled nonces. -/
private theorem fold_charge (bits : List Nat) (slots i j : Nat) :
    totalLength ((bits.zipIdx j).map fun (b, t) => ⟨.fold, i, t, slots, 16, b⟩) =
    16 * (slots * bits.length) + ((bits.map nonce).map OpeningWireBound.bytes).sum := by
  induction bits generalizing j with
  | nil => simp [totalLength]
  | cons b bits ih =>
    rw [List.zipIdx_cons, List.map_cons, show ∀ x xs, totalLength (x :: xs) =
      x.length + totalLength xs from fun _ _ => rfl, ih]
    by_cases hb : b = 0 <;>
      simp [Message.length, Message.nonce, MessageKind.hasNonce, nonce, hb, Nat.mul_succ] <;>
      omega

/-- The fixed message uses the final values or the next root and samples. -/
private theorem level_charge {s : Schedule} {l : Level} {i : Nat} {ps : Array Nat}
    (hk : l.foldBits.size = l.k) (hh : (hintSiblings l ps).isSome) :
    totalLength (levelLayout s i l ps) ≤ (level s i l).bytes := by
  have hm := hints_le hh
  simp only [levelLayout, total_append, fold_charge, Array.length_toList, hk,
    level, charge_sum, zero, List.map_append, List.sum_append]
  cases form : l.isJohnson <;> by_cases hi : i = 0 <;> by_cases last : i + 1 = s.levels.size <;>
    simp only [last, ite_true, ite_false] <;>
    simp only [hi, ite_true, ite_false, totalLength, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, Message.length, Message.nonce, MessageKind.hasNonce,
      Bool.false_and, Bool.true_and, Bool.false_eq_true, bne_iff_ne, fields, add,
      Nat.zero_mul, Nat.one_mul, Nat.add_zero, Nat.zero_add] <;>
    simp [nonce, Schedule.batchBits, hi, Nat.mul_comm 16, ite_not] <;> omega

/-- Closing messages have two field slots and a scheduled nonce. -/
private theorem closing_charge (bits : List Nat) (i j : Nat) :
    totalLength ((bits.zipIdx j).map fun (b, t) => ⟨.closing, i, t, 2, 16, b⟩) =
    ((bits.map fun b => add (fields 2) (nonce b)).map OpeningWireBound.bytes).sum := by
  induction bits generalizing j with
  | nil => simp [totalLength]
  | cons b bits ih =>
    rw [List.zipIdx_cons, List.map_cons, show ∀ x xs, totalLength (x :: xs) =
      x.length + totalLength xs from fun _ _ => rfl, ih]
    by_cases hb : b = 0 <;> simp [Message.length, Message.nonce, MessageKind.hasNonce,
      nonce, fields, add, hb]

/-- Sum the level inequalities along the indexed schedule. -/
private theorem levels_charge {s : Schedule} {ps : Array (Array Nat)} (hv : s.valid)
    (hh : HintsFit s ps) (xs : List (Level × Nat)) (sub : xs ⊆ s.levels.toList.zipIdx) :
    totalLength (xs.flatMap fun (l, i) => levelLayout s i l (ps[i]?.getD #[])) ≤
      ((xs.map fun (l, i) => level s i l).map OpeningWireBound.bytes).sum := by
  induction xs with
  | nil => simp [totalLength]
  | cons x xs ih =>
    obtain ⟨l, i⟩ := x
    have mem := sub List.mem_cons_self
    have hit := List.mk_mem_zipIdx_iff_getElem?.mp mem
    obtain ⟨hi, eq⟩ := getElem?_eq_some_iff.mp hit
    have hk := Schedule.fold_count hv (List.fst_mem_of_mem_zipIdx mem)
    subst l
    rw [List.flatMap_cons, total_append, List.map_cons, List.map_cons, List.sum_cons]
    exact Nat.add_le_add (level_charge hk (hh i hi)) (ih (fun _ h => sub (List.mem_cons_of_mem _ h)))

/-- The bridge, indexed levels and closing rounds exhaust the stream layout. -/
theorem covers_layout {s : Schedule} {ps : Array (Array Nat)} (hv : s.valid)
    (hh : HintsFit s ps) : totalLength (layout s ps) ≤ (forSchedule s).bytes := by
  have levels := levels_charge hv hh s.levels.toList.zipIdx (by exact fun _ h => h)
  simp only [layout, List.cons_append, show ∀ x xs, totalLength (x :: xs) =
    x.length + totalLength xs from fun _ _ => rfl, total_append, closing_charge,
    forSchedule, charge_sum, zero, List.map_cons, List.sum_cons, List.map_append,
    List.sum_append, Nat.zero_add]
  refine Nat.add_le_add ?_ (Nat.add_le_add levels le_rfl)
  by_cases hb : s.bridgeBits = 0 <;>
    simp [Message.length, Message.nonce, MessageKind.hasNonce, nonce, hb]

end OpeningWireBound

end BinaryJoltQed.Verifier.Whir
