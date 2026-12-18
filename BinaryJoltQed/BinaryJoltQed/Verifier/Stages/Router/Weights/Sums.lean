import BinaryJoltQed.Exec.Kernels
import BinaryJoltQed.Verifier.Stages.Router.Template.Codec
import BinaryJoltQed.Verifier.Stages.Router.Weights

/-!
# The evaluator's loops

The loops of `Weights.lean` are the sums they stand for, over any commutative ring:
- `sumPacked_eq`: the sum over packed codes is the sum over `Template.unpackCodes`;
- `runTotal_eq`: the run-grouped sum is
  $\sum_x \mathrm{wt}(\mathrm{key}(x)) \cdot \mathrm{val}(x)$;
- `eqTable_getD_append`: in characteristic 2, the `eq` table of `u ++ v` is the product of the
  tables of `u` and `v` at the low and high parts of the index.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Weights

open BinaryJoltQed.Exec (eqTable eqPrefix)
open Template (unpackWord unpackCodes)

variable {R : Type} [CommRing R]

/-! ## Packed codes -/

/-- `unpackWord n w` has `n` codes. -/
theorem length_unpackWord : ∀ (n w : Nat), (unpackWord n w).length = n
  | 0, _ => rfl
  | n + 1, w => by simp [unpackWord, length_unpackWord n]

/-- The first `n` of `m` unpacked codes are the `n` unpacked codes. -/
theorem take_unpackWord :
    ∀ {n m : Nat} (w : Nat), n ≤ m → (unpackWord m w).take n = unpackWord n w
  | 0, _, _, _ => by simp [unpackWord]
  | _ + 1, 0, _, h => by omega
  | n + 1, m + 1, w, h => by
    simp only [unpackWord, List.take_succ_cons, take_unpackWord (w / 4096) (by omega : n ≤ m)]

/-- Every unpacked code is below $2^{12}$. -/
theorem lt_of_mem_unpackWord : ∀ {n w c : Nat}, c ∈ unpackWord n w → c < 4096
  | 0, _, _, h => by simp [unpackWord] at h
  | n + 1, w, c, h => by
    simp only [unpackWord, List.mem_cons] at h
    rcases h with rfl | h
    · exact Nat.mod_lt _ (by decide)
    · exact lt_of_mem_unpackWord h

/-- Every code of `unpackCodes` is below $2^{12}$. -/
theorem lt_of_mem_unpackCodes {count c : Nat} {ws : List Nat} (h : c ∈ unpackCodes count ws) :
    c < 4096 := by
  simp only [unpackCodes] at h
  obtain ⟨w, -, hw⟩ := List.mem_flatMap.mp (List.mem_of_mem_take h)
  exact lt_of_mem_unpackWord hw

/-- `sumWord` adds `g` over the unpacked codes of the word. -/
theorem sumWord_eq (g : Nat → R) : ∀ (n w : Nat) (acc : R),
    sumWord g n w acc = acc + ((unpackWord n w).map g).sum
  | 0, _, acc => by simp [sumWord, unpackWord]
  | n + 1, w, acc => by
    rw [sumWord, sumWord_eq g n, unpackWord, List.map_cons, List.sum_cons, add_assoc]

/-- `sumPacked` adds `g` over `unpackCodes`. -/
theorem sumPacked_eq (g : Nat → R) : ∀ (count : Nat) (ws : List Nat) (acc : R),
    sumPacked g count ws acc = acc + ((unpackCodes count ws).map g).sum
  | count, [], acc => by simp [sumPacked, unpackCodes]
  | count, w :: ws, acc => by
    rw [sumPacked]
    split
    · rename_i h
      rw [sumWord_eq, unpackCodes, List.flatMap_cons,
        List.take_append_of_le_length (by rw [length_unpackWord]; exact h), take_unpackWord w h]
    · rename_i h
      rw [sumPacked_eq g (count - 5) ws, sumWord_eq]
      simp only [unpackCodes, List.flatMap_cons, List.take_append, length_unpackWord,
        List.take_of_length_le
          (by rw [length_unpackWord]; omega : (unpackWord 5 w).length ≤ count),
        List.map_append, List.sum_append, add_assoc]

/-! ## Runs -/

section Runs

variable {β κ : Type} [DecidableEq κ] (key : β → κ) (wt : κ → R) (val : β → R)

/-- `runSum` adds the open run, the closed runs and the rest of the list. -/
theorem runSum_eq : ∀ (xs : List β) (k : κ) (acc tot : R),
    runSum key wt val xs k acc tot =
      tot + wt k * acc + (xs.map fun x => wt (key x) * val x).sum
  | [], k, acc, tot => by simp [runSum]
  | x :: xs, k, acc, tot => by
    rw [runSum]
    split
    · rename_i h
      rw [runSum_eq xs, List.map_cons, List.sum_cons, h]
      ring
    · rw [runSum_eq xs, List.map_cons, List.sum_cons]
      ring

/-- The run-grouped sum is the sum of `wt (key x) * val x`. -/
theorem runTotal_eq (xs : List β) :
    runTotal key wt val xs = (xs.map fun x => wt (key x) * val x).sum := by
  cases xs with
  | nil => rfl
  | cons x xs =>
    rw [runTotal, runSum_eq, List.map_cons, List.sum_cons]
    ring

end Runs

/-! ## `eq` tables of concatenations -/

section EqTable

variable [Inhabited R]

/-- Reading the `eq` table of `u` with default zero is `eqPrefix` below $2^n$ and zero above. -/
theorem eqTable_getD [CharP R 2] (u : Array R) (hu : 2 ^ u.size < USize.size) (k : Nat) :
    (eqTable u).getD k 0 = if k < 2 ^ u.size then eqPrefix u u.size k else 0 := by
  have hs : (eqTable u).size = 2 ^ u.size := by simp [Exec.eqTable]
  split
  · rename_i hk
    have h := Exec.eqAll_getElem u u.size hu u.size 0
      ((Array.replicate (2 ^ u.size) (0 : R)).set! 0 1) (by simp) (by simp) ?_ k hk
    · have h' : (eqTable u)[k]! = eqPrefix u u.size k := by simpa [Exec.eqTable] using h
      rw [getElem!_pos (eqTable u) k (by rw [hs]; exact hk)] at h'
      rw [Array.getD_eq_getD_getElem?, getElem?_pos (eqTable u) k (by rw [hs]; exact hk)]
      exact h'
    · intro j hj
      simp only [USize.toNat_zero, pow_zero, Nat.lt_one_iff] at hj
      subst hj
      rw [Exec.getElem!_set! _ _ _ _ (by simp)]
      simp [eqPrefix]
  · rename_i hk
    rw [Array.getD_eq_getD_getElem?, getElem?_neg (eqTable u) k (by rw [hs]; exact hk)]
    rfl

/-- `eqPrefix` of a concatenation splits at the length of the first part. -/
theorem eqPrefix_append (u v : Array R) (k : Nat) :
    eqPrefix (u ++ v) (u.size + v.size) k =
      eqPrefix u u.size (k % 2 ^ u.size) * eqPrefix v v.size (k / 2 ^ u.size) := by
  unfold eqPrefix
  rw [Finset.prod_range_add]
  congr 1
  · refine Finset.prod_congr rfl fun l hl => ?_
    have hl := Finset.mem_range.mp hl
    rw [getElem!_pos (u ++ v) l (by simp; omega), getElem!_pos u l hl,
      Array.getElem_append_left hl, Nat.testBit_mod_two_pow]
    simp [hl]
  · refine Finset.prod_congr rfl fun l hl => ?_
    have hl := Finset.mem_range.mp hl
    rw [getElem!_pos (u ++ v) (u.size + l) (by simp; omega), getElem!_pos v l hl,
      Array.getElem_append_right (by omega), Nat.testBit_div_two_pow]
    simp [Nat.add_comm l]

/-- The `eq` table of `u ++ v` at `k` is the product of the tables of `u` at `k mod 2^|u|` and of
`v` at `k / 2^|u|`. -/
theorem eqTable_getD_append [CharP R 2] (u v : Array R)
    (h : 2 ^ (u.size + v.size) < USize.size) (k : Nat) :
    (eqTable (u ++ v)).getD k 0 =
      (eqTable u).getD (k % 2 ^ u.size) 0 * (eqTable v).getD (k / 2 ^ u.size) 0 := by
  have hu : 2 ^ u.size < USize.size :=
    Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) (by omega)) h
  have hv : 2 ^ v.size < USize.size :=
    Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) (by omega)) h
  rw [eqTable_getD (u ++ v) (by simpa using h), eqTable_getD u hu, eqTable_getD v hv,
    ite_eq_left (Nat.mod_lt _ (Nat.two_pow_pos _)), Array.size_append]
  have hiff : k < 2 ^ (u.size + v.size) ↔ k / 2 ^ u.size < 2 ^ v.size := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add, Nat.add_comm]
  by_cases hk : k < 2 ^ (u.size + v.size)
  · rw [ite_eq_left hk, ite_eq_left (hiff.mp hk), eqPrefix_append]
  · rw [ite_eq_right hk, ite_eq_right (fun h' => hk (hiff.mpr h')), mul_zero]

end EqTable

end BinaryJoltQed.Verifier.Stages.Router.Weights
