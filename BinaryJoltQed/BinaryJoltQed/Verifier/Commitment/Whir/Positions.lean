import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Positions
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Formulas

/-!
# The opened positions match the position rule

This module states that the executable position draw of `Defs/Positions` equals the reference
rule `positionsSpec` of `Spec/Formulas`. It also states the two properties of the rule that the
Merkle check needs: membership and strict order. The proofs first extract the words, then sort.

## Main results

* `wordsOf_size`, `wordsOf_get`: four words per draw, and the value of each word.
* `positionsSpec_ascending`, `positionsSpec_mem`: the rule gives strictly ascending positions,
  exactly the reduced words of the first `queries` words.
* `positionsOf_eq`: the executable draw equals the rule, is nonempty and stays in the domain.
* `Level.positions_exact`: an exact level opens its whole domain.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- Each draw gives four words. -/
theorem wordsOf_size (draws : Array F128) : (wordsOf draws).size = 4 * draws.size := by
  simp [wordsOf, Array.size_flatMap, Array.map_const', Nat.mul_comm]

/-- Index a flat map whose blocks all have the same length. -/
private theorem flatMap_block_get {α β : Type} (f : α → List β) (n : Nat)
    (len : ∀ a, (f a).length = n) (xs : List α) (i j : Nat)
    (hi : i < xs.length) (hj : j < n) :
    (xs.flatMap f)[n * i + j]? = (f xs[i])[j]? := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons a xs ih =>
    cases i with
    | zero =>
      simp only [List.flatMap_cons, Nat.mul_zero, Nat.zero_add, List.getElem_cons_zero]
      exact List.getElem?_append_left (by rw [len]; exact hj)
    | succ i =>
      rw [List.flatMap_cons, List.getElem?_append_right (by rw [len, Nat.mul_succ]; omega),
        len, show n * (i + 1) + j - n = n * i + j by rw [Nat.mul_succ]; omega]
      exact ih i (by simpa using hi)

/-- Word `4 * i + j` is word `j` of draw `i`, for every draw `i` and `j < 4`: its raw value
shifted right by $32j$ bits, modulo $2^{32}$. The word exists. -/
theorem wordsOf_get (draws : Array F128) (i : Nat) (hi : i < draws.size) (j : Nat)
    (hj : j < 4) :
    ((wordsOf draws)[4 * i + j]?).map UInt32.toNat = some (wordSpec draws[i] j) := by
  let block := fun x : F128 => #[0, 1, 2, 3].map fun k =>
    (x.toBitVec.toNat >>> (32 * k)).toUInt32
  have h := flatMap_block_get (fun x => (block x).toList) 4 (by simp [block])
    draws.toList i j (by simpa using hi) hj
  have hIndex : (wordsOf draws)[4 * i + j]? = (block draws[i])[j]? := by
    rw [← Array.getElem?_toList, wordsOf, Array.toList_flatMap]
    simpa only [Array.getElem_toList, Array.getElem?_toList, block] using h
  rw [hIndex]
  have hJ : (#[0, 1, 2, 3] : Array Nat)[j]? = some j := by interval_cases j <;> rfl
  simp only [block, Array.getElem?_map, hJ, Option.map_some]
  simp [wordSpec, Nat.shiftRight_eq_div_pow]

/-- The rule returns strictly ascending positions. Sorting and removing repeats gives this for
any draws. -/
theorem positionsSpec_ascending (logDomain queries : Nat) (draws : Array F128) :
    (positionsSpec logDomain queries draws).toList.Pairwise (· < ·) := by
  simp only [positionsSpec, List.toList_toArray]
  generalize List.map _ _ = xs
  have sorted := List.pairwise_mergeSort' (· ≤ ·) xs
  have le := sorted.sublist (List.dedup_sublist _)
  have ne := List.nodup_dedup (xs.mergeSort (· ≤ ·))
  exact (le.and ne).imp fun h => lt_of_le_of_ne h.1 h.2

/-- A position is opened exactly when one of the first `queries` words, reduced modulo
$2^{\mathrm{logDomain}}$, equals it. Word `i` is word `i % 4` of draw `i / 4`. The scheduled
number of draws makes that draw exist. -/
theorem positionsSpec_mem (logDomain queries : Nat) (draws : Array F128) (position : Nat)
    (hDraws : draws.size = (queries + 3) / 4) :
    position ∈ positionsSpec logDomain queries draws ↔
      ∃ (i : Nat) (hi : i < queries),
        position = wordSpec (draws[i / 4]'(by omega)) (i % 4) % 2 ^ logDomain := by
  simp only [positionsSpec, List.mem_toArray, List.mem_dedup, List.mem_mergeSort,
    List.mem_map, List.mem_range]
  constructor
  · rintro ⟨i, hi, eq⟩
    exact ⟨i, hi, by rw [getElem!_pos draws _ (by omega)] at eq; exact eq.symm⟩
  · rintro ⟨i, hi, eq⟩
    exact ⟨i, hi, by rw [getElem!_pos draws _ (by omega)]; exact eq.symm⟩

/-- On an ordered list, a repeat must occur immediately after its first copy. -/
private theorem eraseReps_sorted (xs : List Nat) (h : xs.Pairwise (· ≤ ·)) :
    xs.eraseReps = xs.dedup := by
  have loop (a : Nat) (l acc : List Nat) (hs : (a :: l).Pairwise (· ≤ ·)) :
      List.eraseRepsBy.loop (· == ·) a l acc = acc.reverse ++ (a :: l).dedup := by
    induction l generalizing a acc with
    | nil => simp [List.eraseRepsBy.loop]
    | cons b l ih =>
      obtain ⟨ha, ht⟩ := List.pairwise_cons.mp hs
      by_cases he : a = b
      · subst b
        rw [List.dedup_cons_of_mem (by simp)]
        simp [List.eraseRepsBy.loop, ih a acc ht]
      · have hab : a < b := lt_of_le_of_ne (ha b (by simp)) he
        have hn : a ∉ b :: l := by
          simp only [List.mem_cons, he, false_or]
          intro hm
          exact (Nat.not_le.mpr hab) ((List.pairwise_cons.mp ht).1 a hm)
        rw [List.dedup_cons_of_notMem hn]
        simp [List.eraseRepsBy.loop, show (a == b) = false by simp [he], ih b (a :: acc) ht]
  cases xs with
  | nil => rfl
  | cons a l => simpa [List.eraseReps, List.eraseRepsBy] using loop a l [] h

/-- With at least one query and the scheduled number of draws, the executable draw equals the
rule `positionsSpec`. It opens at least one position, and every position lies in the domain. -/
theorem positionsOf_eq (logDomain queries : Nat) (draws : Array F128) (hQueries : 0 < queries)
    (hDraws : draws.size = (queries + 3) / 4) :
    positionsOf logDomain queries draws = positionsSpec logDomain queries draws ∧
      0 < (positionsOf logDomain queries draws).size ∧
      ∀ position ∈ positionsOf logDomain queries draws, position < 2 ^ logDomain := by
  have hSize := wordsOf_size draws
  have hWords : ((wordsOf draws).extract 0 queries).toList.map
      (fun w => w.toNat % 2 ^ logDomain) =
      (List.range queries).map (fun i => wordSpec draws[i / 4]! (i % 4) % 2 ^ logDomain) := by
    apply List.ext_getElem
    · simp; omega
    intro i hi hi'
    have hq : i < queries := by simpa using hi'
    have hw : i < (wordsOf draws).size := by omega
    have hd : i / 4 < draws.size := by omega
    have he := wordsOf_get draws (i / 4) hd (i % 4) (by omega)
    rw [show 4 * (i / 4) + i % 4 = i by omega, Array.getElem?_eq_getElem hw] at he
    simp only [Option.map_some, Option.some.injEq] at he
    simp [getElem!_pos draws (i / 4) hd, he]
  have hEq : positionsOf logDomain queries draws = positionsSpec logDomain queries draws := by
    simp only [positionsOf, positionsSpec, hWords, eraseReps_sorted _ (List.pairwise_mergeSort' _ _)]
  rw [hEq]
  refine ⟨rfl, ?_, ?_⟩
  · have hm := (positionsSpec_mem logDomain queries draws
      (wordSpec (draws[0]'(by omega)) 0 % 2 ^ logDomain) hDraws).mpr ⟨0, hQueries, rfl⟩
    obtain ⟨i, hi, _⟩ := Array.mem_iff_getElem.mp hm
    omega
  · intro p hp
    obtain ⟨i, hi, rfl⟩ := (positionsSpec_mem _ _ _ _ hDraws).mp hp
    exact Nat.mod_lt _ (by positivity)

/-- An exact level opens every position of its domain, whatever the draws. The verifier
draws none for it. -/
theorem Level.positions_exact {level : Level} (hExact : level.kind = .exact)
    (draws : Array F128) : level.positions draws = Array.range (2 ^ level.d) := by
  simp [Level.positions, hExact]

end BinaryJoltQed.Verifier.Whir
