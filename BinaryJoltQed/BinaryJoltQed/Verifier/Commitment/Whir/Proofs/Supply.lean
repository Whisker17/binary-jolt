import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Siblings

/-!
# Enough siblings for the climb

The tree can be climbed with any sequence of sibling hashes if we temporarily pad a
short sequence. The sibling count determines the exact length consumed, so a sequence
of that length never needs padding.
-/

namespace BinaryJoltQed.Verifier.Whir.Siblings

open private Layer.ordered Layer.source leaf_indices from BinaryJoltQed.Verifier.Commitment.Whir.Merkle

private def supply : Nat → List Digest → List Digest
  | 0, _ => []
  | n+1, ds => ds.headD (Vector.replicate 32 0) :: supply n ds.tail

private theorem supply_add (k n : Nat) (ds : List Digest) :
    supply (k+n) ds = supply k ds ++ supply n (ds.drop k) := by
  induction k generalizing ds with
  | zero => simp [supply]
  | succ k ih =>
    rw [Nat.succ_add, supply, supply, ih, List.cons_append]
    cases ds <;> simp

private theorem supply_length (n : Nat) (ds : List Digest) : (supply n ds).length = n := by
  induction n generalizing ds <;> simp_all [supply]

private theorem supply_self (ds : List Digest) : supply ds.length ds = ds := by
  induction ds <;> simp_all [supply]

private theorem build_layer (xs : List (Nat × Digest)) (ds : List Digest) :
    ∃ k ps, ∀ rest, Layer xs (supply k ds ++ rest) ps rest := by
  match xs with
  | [] => exact ⟨0, [], fun _ => .nil⟩
  | (i,v) :: xs =>
    by_cases even : i % 2 = 0
    · by_cases alone : ∀ next ∈ xs.head?, next.1 ≠ i+1
      · obtain ⟨k,ps,h⟩ := build_layer xs ds.tail
        exact ⟨k+1, (i/2,nodeInput v (ds.headD (Vector.replicate 32 0))) :: ps,
          fun rest => .left even alone (h rest)⟩
      · cases xs with
        | nil => simp at alone
        | cons a xs =>
          obtain ⟨j,u⟩ := a
          have eq : j = i+1 := by simpa using alone
          subst j
          obtain ⟨k,ps,h⟩ := build_layer xs ds
          exact ⟨k, (i/2,nodeInput v u) :: ps, fun rest => .pair even (h rest)⟩
    · obtain ⟨k,ps,h⟩ := build_layer xs ds.tail
      exact ⟨k+1, (i/2,nodeInput (ds.headD (Vector.replicate 32 0)) v) :: ps,
        fun rest => .right (by omega) (h rest)⟩
termination_by xs.length

private theorem build_frontier (suite : HashSuite) (ds : List Digest) (depth : Nat) (row : HashRow)
    (nonempty : row ≠ []) (order : (row.map Prod.fst).Pairwise (· < ·))
    (bound : ∀ j ∈ row.map Prod.fst, j < 2 ^ depth) :
    ∃ n root rows, Frontier suite root depth (supply n ds) (row :: rows) := by
  induction depth generalizing row ds with
  | zero =>
    cases row with
    | nil => contradiction
    | cons a row =>
      obtain ⟨i,b⟩ := a
      have hi : i < 1 := bound i List.mem_cons_self
      have eq : i = 0 := by omega
      subst i
      cases row with
      | nil => exact ⟨0, suite.digest b, [], .root rfl⟩
      | cons a row =>
        have h₁ : 0 < a.1 := (List.pairwise_cons.mp order).1 _ List.mem_cons_self
        have h₂ : a.1 < 1 := bound _ (List.mem_cons_of_mem _ List.mem_cons_self)
        omega
  | succ d ih =>
    let xs := row.map fun (i,b) => (i,suite.digest b)
    have same : xs.map Prod.fst = row.map Prod.fst := by simp [xs, Function.comp_def]
    rw [← same] at order bound
    obtain ⟨k,ps,h⟩ := build_layer xs ds
    have ne : ps ≠ [] := by
      have hx : xs ≠ [] := by simpa [xs] using nonempty
      intro eq
      subst ps
      have empty {ys s t} (l : Layer ys s [] t) : ys = [] := by cases l; rfl
      exact hx (empty (h []))
    have range : ∀ j ∈ ps.map Prod.fst, j < 2^d := by
      intro j hj
      obtain ⟨i,hi,rfl⟩ := Layer.source (h []) j hj
      have lt := bound i hi
      rw [pow_succ] at lt
      omega
    obtain ⟨n,root,rows,above⟩ :=
      ih (ds.drop k) ps ne (Layer.ordered (h []) order) range
    refine ⟨k+n,root,ps :: rows,?_⟩
    rw [supply_add]
    exact .step (h _) above

/-- The hint sizes and the position order guarantee authentication against some root.
The proof must still match that root against the commitment.
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof_view` -/
theorem some_root (suite : HashSuite) {depth width : Nat} {ps : Array Nat} {ls : Leaves}
    {ds : Array Digest} (hw : ls.width = width) (hc : ls.count = ps.size)
    (hn : 0 < ps.size) (ho : ps.toList.Pairwise (· < ·)) (hb : ∀ j ∈ ps, j < 2^depth)
    (hd : siblingCount depth ps = some ds.size ∨ ps.size = 2^depth ∧ ds = #[]) :
    ∃ root, Opens suite root depth width ps ls ds := by
  have ne : leafInputs ps ls ≠ [] := by
    have len : (leafInputs ps ls).length = ps.size := by simp [leafInputs]
    intro he
    rw [he, List.length_nil] at len
    omega
  obtain ⟨n,root,rows,front⟩ := build_frontier suite ds.toList depth (leafInputs ps ls) ne
    (by rw [leaf_indices]; exact ho) (by rw [leaf_indices]; simpa using hb)
  have op : Opens suite root depth width ps ls (supply n ds.toList).toArray :=
    ⟨hw,hc,hn,ho,hb,rows,by simpa using front⟩
  have len : n = ds.toList.length := by
    obtain ⟨count,full⟩ := digests op
    rw [List.size_toArray, supply_length] at count
    rcases hd with h | ⟨h,eq⟩
    · rw [h] at count
      exact (Option.some.inj count).symm.trans (Array.length_toList).symm
    · have zero := congrArg Array.size (full h)
      simpa [supply_length,eq] using zero
  rw [len, supply_self, Array.toArray_toList] at op
  exact ⟨root,op⟩

end BinaryJoltQed.Verifier.Whir.Siblings
