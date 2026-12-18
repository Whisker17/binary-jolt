import BinaryJoltQed.Exec.Kernels

/-!
# Sparse sums against dense sums

The generic steps that turn a dense sum over the $2^n$ indices into a sum over a short list of
entries, for entries of any type `β` that carry their index through `ix`:

- `sparseTerm ix w h e`: the term of entry `e`, $w_{ix(e)}\,h(e)$, and zero when the index is at
  or past $2^n$;
- `sum_ite_val`: a dense sum whose terms are zero off one index reads that index;
- `foldl_sparse`: the guarded left fold over the entries, the form the runtime sums take, expands
  into the sum of the entry terms.

Neither lemma says on its own that a dense sum equals the sum over the entries: the caller shows
that the dense terms at the indices with no entry are zero.

`Verifier/Image.lean` applies them to the program image and `Exec/SparseIo.lean` to the public
I/O words and the input words.
-/

namespace BinaryJoltQed.Exec

variable {R : Type} [CommRing R] {β : Type}

/-- The term of an entry whose index is below $2^n$, zero otherwise. Cost: computing $2^n$ once per
call, one call of `ix` and one comparison, and below $2^n$ a second call of `ix`, one call each of
`w` and `h` and one multiplication. -/
def sparseTerm {n : Nat} (ix : β → Nat) (w : Fin (2 ^ n) → R) (h : β → R) (e : β) : R :=
  if he : ix e < 2 ^ n then w ⟨ix e, he⟩ * h e else 0

/-- A sum over all indices with one term at index `c`, if `c` is an index. -/
theorem sum_ite_val {n : Nat} (g : Fin (2 ^ n) → R) (c : Nat) :
    (∑ k : Fin (2 ^ n), if k.val = c then g k else 0) =
      if hc : c < 2 ^ n then g ⟨c, hc⟩ else 0 := by
  split
  · rename_i hc
    rw [Finset.sum_eq_single ⟨c, hc⟩]
    · simp
    · intro k _ hk
      exact ite_eq_right_iff.mpr fun h => absurd (Fin.ext h) hk
    · simp
  · rename_i hc
    exact Finset.sum_eq_zero fun k _ =>
      ite_eq_right_iff.mpr fun (h : k.val = c) => absurd (h ▸ k.isLt) hc

/-- The guarded left fold over the entries is the sum of their terms. -/
theorem foldl_sparse {n : Nat} (ix : β → Nat) (w : Fin (2 ^ n) → R) (h : β → R) :
    ∀ (l : List β) (acc : R),
      l.foldl (fun a e => if he : ix e < 2 ^ n then a + w ⟨ix e, he⟩ * h e else a) acc =
        acc + (l.map (sparseTerm ix w h)).sum
  | [], acc => by simp
  | e :: l, acc => by
    rw [List.foldl_cons, foldl_sparse ix w h l, List.map_cons, List.sum_cons, sparseTerm]
    split <;> simp [add_assoc]

end BinaryJoltQed.Exec
