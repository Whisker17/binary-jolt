import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Merkle
import BinaryJoltQed.Verifier.Commitment.Whir.Hash

/-!
# The Merkle multiproof check is exact

This module states that the executable multiproof check of `Defs/Merkle` succeeds exactly when
the multiproof opens its leaves in the sense of `Opens` from `Spec/Merkle`. It then states
three facts about an opening. Each leaf has an authentication path. The depth and the positions
fix the sibling count. The opening is unique up to a hash collision.

The collision result is the binding property of the tree. Take two openings with the same
suite, depth, leaf width, root and positions. They have the same leaves and siblings, or their
climbs give a collision. A collision is two distinct byte strings of equal length with the
same digest. Both strings are hashed at the same height and index, one in each opening's climb.
The shared depth and width matter. The hashes have no domain prefix. A 64-byte leaf of a
shallower tree can therefore hash the same bytes as a node of a deeper tree.

## Main definitions

* `Collision`: two distinct byte strings of equal length with equal digests.

## Main results

* `verifyMultiproof_ok`: the check succeeds if and only if `Opens` holds.
* `Opens.path`: each opened leaf has an authentication path of length `depth` to the root.
* `Opens.digests_size`: the depth and the positions fix the number of sibling digests.
* `Opens.unique`: two openings with the same suite, depth, leaf width, root and positions agree,
  or give a collision.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- The byte strings `first` and `second` form a collision of `suite`'s hash: they differ,
have the same length, and have the same digest. -/
def Collision (suite : HashSuite) (first second : ByteArray) : Prop :=
  first ≠ second ∧ first.size = second.size ∧ suite.digest first = suite.digest second

/-- Replace every recorded input by its digest, keeping its index. -/
private def hashedRow (suite : HashSuite) (row : HashRow) :=
  row.map fun (index, bytes) => (index, suite.digest bytes)

/-- A leaf at an existing array index occurs at the same offset in the initial row. -/
private theorem leafInputs_get (ps : Array Nat) (ls : Leaves) (i : Nat) (hi : i < ps.size) :
    (leafInputs ps ls)[i]? = some (ps[i], leafInput ls i) := by
  rw [List.getElem?_eq_getElem (by simp [leafInputs, hi])]
  simp [leafInputs, List.getElem_zipIdx]

/-- A layer gives each child a sibling and records the correctly ordered parent input. -/
private theorem Layer.parent {known supply parents rest} (h : Layer known supply parents rest)
    {i : Nat} {d : Digest} (hm : (i, d) ∈ known) :
    ∃ sibling, (i / 2, if i % 2 = 0 then nodeInput d sibling else nodeInput sibling d) ∈ parents := by
  induction h with
  | nil => simp at hm
  | @pair j l r _ _ _ _ even _ ih =>
    simp only [List.mem_cons, Prod.mk.injEq] at hm
    rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | hm
    · exact ⟨r, by simp [even]⟩
    · refine ⟨l, List.mem_cons.mpr (.inl ?_)⟩
      simp [show (j + 1) % 2 ≠ 0 by omega, show (j + 1) / 2 = j / 2 by omega]
    · obtain ⟨s, hs⟩ := ih hm
      exact ⟨s, List.mem_cons_of_mem _ hs⟩
  | @left j l s _ _ _ _ even _ _ ih =>
    rcases List.mem_cons.mp hm with eq | hm
    · cases eq; exact ⟨s, by simp [even]⟩
    · obtain ⟨b, hb⟩ := ih hm
      exact ⟨b, List.mem_cons_of_mem _ hb⟩
  | @right j r s _ _ _ _ odd _ ih =>
    rcases List.mem_cons.mp hm with eq | hm
    · cases eq; exact ⟨s, by simp [odd]⟩
    · obtain ⟨b, hb⟩ := ih hm
      exact ⟨b, List.mem_cons_of_mem _ hb⟩

/-- Follow a recorded input through the frontier, prepending the sibling at each step. -/
private theorem Frontier.path {suite root depth supply row rows}
    (h : Frontier suite root depth supply (row :: rows)) {i : Nat} {b : ByteArray}
    (hm : (i, b) ∈ row) :
    ∃ path : List Digest, path.length = depth ∧ PathTo suite root path i (suite.digest b) := by
  induction depth generalizing supply row rows i b with
  | zero =>
    cases h with
    | root hr =>
      simp at hm
      obtain ⟨rfl, rfl⟩ := hm
      exact ⟨[], rfl, by simp [PathTo, hr]⟩
  | succ n ih =>
    cases h with
    | step layer above =>
      obtain ⟨s, parent⟩ := layer.parent (i := i) (d := suite.digest b)
        (List.mem_map.mpr ⟨(i, b), hm, rfl⟩)
      obtain ⟨path, len, hp⟩ := ih above parent
      refine ⟨s :: path, by simp [len], ?_⟩
      rw [PathTo]
      split <;> rename_i he <;> simpa [he, nodeSpec] using hp

/-- Node inputs recover both children because the boundary is always byte 32. -/
private theorem nodeInput_inj {a b c d : Digest} (h : nodeInput a b = nodeInput c d) :
    a = c ∧ b = d := by
  have hList := congrArg (fun x : ByteArray => x.data.toList) h
  simp only [nodeInput, ByteArray.data_append, Array.toList_append] at hList
  simpa only [Array.toList_inj, Vector.toArray_inj] using List.append_inj hList (by simp)

/-- Equal indices fix the pairing and sibling count, and the parents recover the children. -/
private theorem Layer.sync {xs s ps t ys u qs v}
    (h : Layer xs s ps t) (g : Layer ys u qs v) (shape : xs.map Prod.fst = ys.map Prod.fst) :
    ps.map Prod.fst = qs.map Prod.fst ∧ s.length + v.length = u.length + t.length ∧
      (ps = qs → t = v → xs = ys ∧ s = u) := by
  induction h generalizing ys u qs v with
  | nil =>
    cases g <;> simp_all [Nat.add_comm]
  | @pair i l r xs s ps t he tail ih =>
    cases g with
    | nil => simp at shape
    | @pair j a b ys u qs v hj other =>
      simp only [List.map_cons, List.cons.injEq] at shape
      obtain ⟨rfl, _, eq⟩ := shape
      obtain ⟨idx, len, inv⟩ := ih other eq
      refine ⟨by simp [idx], len, fun hp ht => ?_⟩
      obtain ⟨head, rest⟩ := List.cons.inj hp
      obtain ⟨rfl, rfl⟩ := nodeInput_inj (congrArg Prod.snd head)
      obtain ⟨rfl, rfl⟩ := inv rest ht
      exact ⟨rfl, rfl⟩
    | @left j a b ys u qs v hj alone other =>
      cases ys <;> simp_all; omega
    | right hj _ => simp at shape; omega
  | @left i l b xs s ps t he alone tail ih =>
    cases g with
    | nil => simp at shape
    | pair hj _ => cases xs <;> simp_all
    | right hj _ => simp at shape; omega
    | left hj _ other =>
      simp only [List.map_cons, List.cons.injEq] at shape
      obtain ⟨rfl, eq⟩ := shape
      obtain ⟨idx, len, inv⟩ := ih other eq
      refine ⟨by simp [idx], by simp; omega, fun hp ht => ?_⟩
      obtain ⟨head, rest⟩ := List.cons.inj hp
      obtain ⟨rfl, rfl⟩ := nodeInput_inj (congrArg Prod.snd head)
      obtain ⟨rfl, rfl⟩ := inv rest ht
      exact ⟨rfl, rfl⟩
  | right ho tail ih =>
    cases g with
    | nil => simp at shape
    | pair hj _ => simp at shape; omega
    | left hj _ _ => simp at shape; omega
    | right hj other =>
      simp only [List.map_cons, List.cons.injEq] at shape
      obtain ⟨rfl, eq⟩ := shape
      obtain ⟨idx, len, inv⟩ := ih other eq
      refine ⟨by simp [idx], by simp; omega, fun hp ht => ?_⟩
      obtain ⟨head, rest⟩ := List.cons.inj hp
      obtain ⟨rfl, rfl⟩ := nodeInput_inj (congrArg Prod.snd head)
      obtain ⟨rfl, rfl⟩ := inv rest ht
      exact ⟨rfl, rfl⟩

/-- Every internal row consists of 64-byte inputs. -/
private theorem Layer.width {xs s ps t} (h : Layer xs s ps t) :
    ∀ p ∈ ps, p.2.size = 64 := by
  have size (l r : Digest) : (nodeInput l r).size = 64 := by simp [nodeInput, ByteArray.size]
  induction h <;> simp_all only [List.forall_mem_cons, List.not_mem_nil, false_implies,
    implies_true, and_self]

/-- Hashing a row leaves the list of positions unchanged. -/
private theorem hashed_indices (suite : HashSuite) (row : HashRow) :
    (hashedRow suite row).map Prod.fst = row.map Prod.fst := by
  simp [hashedRow, Function.comp_def]

/-- The number of consumed siblings depends only on the initial indices and depth. -/
private theorem Frontier.count {suite root other depth s u x y xs ys}
    (h : Frontier suite root depth s (x :: xs)) (g : Frontier suite other depth u (y :: ys))
    (shape : x.map Prod.fst = y.map Prod.fst) : s.length = u.length := by
  induction depth generalizing s u x y xs ys with
  | zero => cases h; cases g; rfl
  | succ n ih =>
    cases h with
    | step layer above =>
      cases g with
      | step layer' above' =>
        have same : (hashedRow suite x).map Prod.fst = (hashedRow suite y).map Prod.fst := by
          rw [hashed_indices, hashed_indices, shape]
        obtain ⟨idx, len, _⟩ := layer.sync layer' same
        have := ih above above' idx
        omega

/-- Without a collision at a shared index, equal digests recover equal fixed-width rows. -/
private theorem hashedRow_inj {suite : HashSuite} {x y : HashRow} {w : Nat}
    (hx : ∀ p ∈ x, p.2.size = w) (hy : ∀ p ∈ y, p.2.size = w)
    (safe : ∀ i a b, (i, a) ∈ x → (i, b) ∈ y → ¬ Collision suite a b)
    (eq : hashedRow suite x = hashedRow suite y) : x = y := by
  induction x generalizing y with
  | nil => cases y <;> simp_all [hashedRow]
  | cons p x ih =>
    obtain ⟨i, a⟩ := p
    cases y with
    | nil => simp [hashedRow] at eq
    | cons q y =>
      obtain ⟨j, b⟩ := q
      simp only [hashedRow, List.map_cons, List.cons.injEq, Prod.mk.injEq] at eq
      obtain ⟨⟨rfl, hashes⟩, tail⟩ := eq
      have head : a = b := by
        by_contra ne
        exact safe i a b (by simp) (by simp)
          ⟨ne, (hx (i, a) (by simp)).trans (hy (i, b) (by simp)).symm, hashes⟩
      have rest := ih (y := y) (fun p hp => hx p (by simp [hp])) (fun p hp => hy p (by simp [hp]))
        (fun k l r hl hr => safe k l r (by simp [hl]) (by simp [hr])) tail
      rw [head, rest]

/-- Descend from the common root, using aligned rows to rule out a collision at each step. -/
private theorem Frontier.recover {suite root depth s u x y xs ys w}
    (h : Frontier suite root depth s (x :: xs)) (g : Frontier suite root depth u (y :: ys))
    (shape : x.map Prod.fst = y.map Prod.fst)
    (hx : ∀ p ∈ x, p.2.size = w) (hy : ∀ p ∈ y, p.2.size = w)
    (safe : ∀ (k i : Nat) (a b : ByteArray) (r t : HashRow),
      (x :: xs)[k]? = some r → (y :: ys)[k]? = some t →
      (i, a) ∈ r → (i, b) ∈ t → ¬ Collision suite a b) :
    x = y ∧ s = u := by
  have recover := hashedRow_inj hx hy (suite := suite)
    (fun i a b => safe 0 i a b x y rfl rfl)
  induction depth generalizing s u x y xs ys w with
  | zero =>
    cases h with
    | root ha =>
      cases g with
      | root hb => exact ⟨recover (by simp [hashedRow, ha, hb]), rfl⟩
  | succ n ih =>
    cases h with
    | step layer above =>
      cases g with
      | step layer' above' =>
        have same : (hashedRow suite x).map Prod.fst = (hashedRow suite y).map Prod.fst := by
          rw [hashed_indices, hashed_indices, shape]
        obtain ⟨idx, _, inv⟩ := layer.sync layer' same
        have safe' := fun k => safe (k + 1)
        obtain ⟨hp, ht⟩ := ih above above' idx layer.width layer'.width safe'
          (hashedRow_inj layer.width layer'.width (fun i a b => safe' 0 i a b _ _ rfl rfl))
        obtain ⟨he, hu⟩ := inv hp ht
        exact ⟨recover he, hu⟩

/-- The initial indices are independent of the opened bytes. -/
private theorem leaf_indices (ps : Array Nat) (ls : Leaves) :
    (leafInputs ps ls).map Prod.fst = ps.toList := by
  simp [leafInputs, Function.comp_def]

/-- Every recorded leaf is a complete chunk, including when the width is zero. -/
private theorem leaf_width {ps : Array Nat} {ls : Leaves} (hc : ls.count = ps.size) :
    ∀ p ∈ leafInputs ps ls, p.2.size = ls.width := by
  intro p hp
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hp
  have h : i < ls.count := by simpa [leafInputs, hc] using hi
  have bound : i * ls.width + ls.width ≤ ls.bytes.size := by
    rw [ls.size_eq, ← Nat.succ_mul]
    exact Nat.mul_le_mul_right _ h
  simp only [leafInputs, List.getElem_map, List.getElem_zipIdx, Nat.zero_add, leafInput,
    ByteArray.size_extract]
  omega

/-- Matching all chunks reconstructs the entire leaf buffer, byte by byte. -/
private theorem leaves_eq {ps : Array Nat} {ls rs : Leaves}
    (hc : ls.count = ps.size) (hd : rs.count = ps.size) (hw : ls.width = rs.width)
    (eq : leafInputs ps ls = leafInputs ps rs) : ls = rs := by
  have size : ls.bytes.size = rs.bytes.size := by rw [ls.size_eq, rs.size_eq, hc, hd, hw]
  have bytes : ls.bytes = rs.bytes := by
    apply ByteArray.ext
    apply Array.ext size
    intro i hi hi'
    change i < ls.bytes.size at hi
    change i < rs.bytes.size at hi'
    change ls.bytes[i] = rs.bytes[i]
    have bound : i < ps.size * ls.width := by rwa [ls.size_eq, hc] at hi
    have pos : 0 < ls.width := Nat.pos_of_ne_zero (by intro h; simp [h] at bound)
    let j := i / ls.width
    have hj : j < ps.size := (Nat.div_lt_iff_lt_mul pos).mpr bound
    have hl := leafInputs_get ps ls j hj
    rw [eq, leafInputs_get ps rs j hj] at hl
    have chunks := congrArg Prod.snd (Option.some.inj hl.symm)
    change leafInput ls j = leafInput rs j at chunks
    unfold leafInput at chunks
    rw [← hw] at chunks
    have index : j * ls.width + i % ls.width = i := Nat.div_add_mod' i ls.width
    have read (b : ByteArray) (hb : i < b.size) :
        (b.extract (j * ls.width) (j * ls.width + ls.width))[i % ls.width]! = b[i]! := by
      have low := Nat.mod_lt i pos
      rw [getElem!_pos _ _ (by rw [ByteArray.size_extract]; omega), ByteArray.getElem_extract]
      simp only [← getElem!_pos, index]
    rw [← getElem!_pos ls.bytes i hi, ← getElem!_pos rs.bytes i hi', ← read _ hi,
      chunks, read _ hi']
  have count := hc.trans hd.symm
  cases ls; cases rs; congr

/-- The executable cursor has never run short and points inside or just past the array. -/
private def Available (ds : Array Digest) (s : Supply) : Prop :=
  s.missing = 0 ∧ s.next ≤ ds.size

/-- The list suffix represented by the executable cursor. -/
private def unused (ds : Array Digest) (s : Supply) := ds.toList.drop s.next

/-- A successful take witnesses the head and tail of the unused suffix. -/
private theorem take_sound {ds : Array Digest} {s : Supply}
    (h : Available ds (s.take ds).2) :
    Available ds s ∧ unused ds s = (s.take ds).1 :: unused ds (s.take ds).2 := by
  by_cases hi : s.next < ds.size
  · simp only [Available, Supply.take, Array.getElem?_eq_getElem hi, unused] at h ⊢
    have head := List.drop_eq_getElem_cons (show s.next < ds.toList.length by simpa)
    exact ⟨⟨h.1, hi.le⟩, by simpa using head⟩
  · simp [Available, Supply.take, Array.getElem?_eq_none (Nat.le_of_not_lt hi)] at h

/-- A nonempty suffix suffices for a successful take. -/
private theorem take_complete {ds : Array Digest} {s : Supply} {d rest}
    (h : Available ds s) (eq : unused ds s = d :: rest) :
    Available ds (s.take ds).2 ∧ (s.take ds).1 = d ∧ unused ds (s.take ds).2 = rest := by
  have hi : s.next < ds.size := by
    have len := congrArg List.length eq
    simp [unused] at len
    omega
  have next : Available ds (s.take ds).2 := by
    simp only [Available, Supply.take, Array.getElem?_eq_getElem hi]
    exact ⟨h.1, hi⟩
  exact ⟨next, List.cons.inj ((take_sound next).2.symm.trans eq)⟩

/-- A child without a known sibling always advances the supply by one take. -/
private theorem hashLayer_single (suite : HashSuite) (ds : Array Digest) (s : Supply)
    (i : Nat) (d : Digest) (xs : List (Nat × Digest))
    (alone : i % 2 = 0 → ∀ next ∈ xs.head?, next.1 ≠ i + 1) :
    hashLayer suite ds ((i, d) :: xs) s =
      (parentOf suite i d (s.take ds).1 :: (hashLayer suite ds xs (s.take ds).2).1,
        (hashLayer suite ds xs (s.take ds).2).2) := by
  cases xs with
  | nil => simp [hashLayer]
  | cons p xs =>
    obtain ⟨j, e⟩ := p
    have no : ¬ (i % 2 = 0 ∧ j = i + 1) := fun h => alone h.1 (j, e) (by simp) h.2
    rw [hashLayer, ite_eq_right no]

/-- A layer derivation determines the executable result and the suffix it leaves unused. -/
private theorem Layer.run {xs supply ps rest} (h : Layer xs supply ps rest)
    (suite : HashSuite) (ds : Array Digest) (s : Supply)
    (ok : Available ds s) (start : unused ds s = supply) :
    let out := hashLayer suite ds xs s
    Available ds out.2 ∧ unused ds out.2 = rest ∧ out.1 = hashedRow suite ps := by
  induction h generalizing s with
  | nil => exact ⟨ok, start, rfl⟩
  | pair he _ ih =>
    obtain ⟨good, left, result⟩ := ih s ok start
    simp only [hashLayer, he, true_and, ite_true, good, left, result, hashNode_eq]
    rfl
  | left he alone _ ih =>
    obtain ⟨next, sibling, suffix⟩ := take_complete ok start
    obtain ⟨good, left, result⟩ := ih _ next suffix
    dsimp only
    rw [hashLayer_single _ _ _ _ _ _ (fun _ => alone)]
    refine ⟨good, left, ?_⟩
    simp only [parentOf, sibling, he, ite_true, result, hashNode_eq]
    rfl
  | right ho _ ih =>
    obtain ⟨next, sibling, suffix⟩ := take_complete ok start
    obtain ⟨good, left, result⟩ := ih _ next suffix
    dsimp only
    rw [hashLayer_single _ _ _ _ _ _ (by omega)]
    refine ⟨good, left, ?_⟩
    simp only [parentOf, sibling, ho, Nat.one_ne_zero, ite_false, result, hashNode_eq]
    rfl

/-- A successful layer consumes exactly the siblings between the two cursors. -/
private theorem hashLayer_sound (suite : HashSuite) (ds : Array Digest)
    (xs : List (Nat × Digest)) (s : Supply)
    (ok : Available ds (hashLayer suite ds xs s).2) :
    Available ds s ∧ ∃ ps,
      Layer xs (unused ds s) ps (unused ds (hashLayer suite ds xs s).2) ∧
      (hashLayer suite ds xs s).1 = hashedRow suite ps := by
  cases xs with
  | nil => exact ⟨ok, [], .nil, rfl⟩
  | cons p xs =>
    obtain ⟨i, d⟩ := p
    by_cases hp : i % 2 = 0 ∧ ∃ e ys, xs = (i + 1, e) :: ys
    · obtain ⟨he, e, ys, rfl⟩ := hp
      simp only [hashLayer, he, true_and, ite_true] at ok ⊢
      obtain ⟨start, ps, tail, hashes⟩ := hashLayer_sound suite ds ys s ok
      exact ⟨start, _ :: ps, .pair he tail, by rw [hashes, hashNode_eq]; rfl⟩
    · have alone : i % 2 = 0 → ∀ next ∈ xs.head?, next.1 ≠ i + 1 := by
        intro he next hn eq
        cases xs with
        | nil => simp at hn
        | cons p ys =>
          have : next = p := by simpa [eq_comm] using hn
          subst next
          exact hp ⟨he, p.2, ys, by simp [← eq]⟩
      rw [hashLayer_single _ _ _ _ _ _ alone] at ok ⊢
      obtain ⟨next, ps, tail, hashes⟩ := hashLayer_sound suite ds xs (s.take ds).2 ok
      obtain ⟨start, eq⟩ := take_sound next
      rw [eq]
      by_cases even : i % 2 = 0
      · refine ⟨start, _ :: ps, .left even (alone even) tail, ?_⟩
        simp only [parentOf, even, ite_true, hashes, hashNode_eq]
        rfl
      · refine ⟨start, _ :: ps, .right (by omega) tail, ?_⟩
        simp only [parentOf, ite_eq_right even, hashes, hashNode_eq]
        rfl
termination_by xs.length

/-- Every recorded parent comes from some child in the known row. -/
private theorem Layer.source {xs s ps t} (h : Layer xs s ps t) :
    ∀ j ∈ ps.map Prod.fst, ∃ i ∈ xs.map Prod.fst, j = i / 2 := by
  induction h with
  | nil => simp
  | pair _ _ ih | left _ _ _ ih | right _ _ ih =>
    intro j hj
    rcases List.mem_cons.mp hj with rfl | hj
    · exact ⟨_, List.mem_cons_self .., rfl⟩
    · obtain ⟨i, hi, eq⟩ := ih _ hj
      exact ⟨i, by simp [hi], eq⟩

/-- Adjacent siblings coalesce, so the parent indices remain strictly ordered. -/
private theorem Layer.ordered {xs s ps t} (h : Layer xs s ps t)
    (order : (xs.map Prod.fst).Pairwise (· < ·)) :
    (ps.map Prod.fst).Pairwise (· < ·) := by
  induction h with
  | nil => simp
  | pair he tail ih =>
    obtain ⟨_, higher⟩ := List.pairwise_cons.mp order
    obtain ⟨lower, sorted⟩ := List.pairwise_cons.mp higher
    refine List.pairwise_cons.mpr ⟨fun j hj => ?_, ih sorted⟩
    obtain ⟨k, hk, rfl⟩ := tail.source j hj
    have := lower k hk
    dsimp at this ⊢
    omega
  | @left i _ _ xs _ _ _ he alone tail ih =>
    obtain ⟨lower, sorted⟩ := List.pairwise_cons.mp order
    refine List.pairwise_cons.mpr ⟨fun j hj => ?_, ih sorted⟩
    obtain ⟨k, hk, rfl⟩ := tail.source j hj
    have gt : i < k := lower k hk
    have ne : k ≠ i + 1 := by
      cases xs with
      | nil => simp at hk
      | cons p xs =>
        have first : i < p.1 := lower _ (by simp)
        rcases List.mem_cons.mp hk with eq | hm
        · exact eq.symm ▸ alone p (by simp)
        · have lt : p.1 < k := (List.pairwise_cons.mp sorted).1 k hm
          omega
    dsimp
    omega
  | right ho tail ih =>
    obtain ⟨lower, sorted⟩ := List.pairwise_cons.mp order
    refine List.pairwise_cons.mpr ⟨fun j hj => ?_, ih sorted⟩
    obtain ⟨k, hk, rfl⟩ := tail.source j hj
    have := lower k hk
    dsimp at this ⊢
    omega

/-- The position scan checks precisely the adjacent inequalities for strict order. -/
private theorem ascending_iff (xs : List Nat) :
    strictlyAscending xs = true ↔ xs.Pairwise (· < ·) := by
  induction xs with
  | nil => simp [strictlyAscending]
  | cons a xs ih =>
    cases xs with
    | nil => simp [strictlyAscending]
    | cons b xs =>
      rw [strictlyAscending, Bool.and_eq_true, decide_eq_true_eq, List.pairwise_cons, ih]
      constructor
      · rintro ⟨lt, sorted⟩
        refine ⟨fun k hk => ?_, sorted⟩
        rcases List.mem_cons.mp hk with rfl | hm
        · exact lt
        · exact lt.trans ((List.pairwise_cons.mp sorted).1 k hm)
      · exact fun h => ⟨h.1 b (by simp), h.2⟩

/-- In a sorted nonempty array it suffices to bound the last position. -/
private theorem positionsValid_iff (depth : Nat) (ps : Array Nat) :
    positionsValid depth ps = true ↔ 0 < ps.size ∧ ps.toList.Pairwise (· < ·) ∧
      ∀ i ∈ ps, i < 2 ^ depth := by
  rw [positionsValid, Array.back?_eq_getElem?]
  by_cases pos : 0 < ps.size
  · have last : ps.size - 1 < ps.size := by omega
    rw [Array.getElem?_eq_getElem last]
    simp only [Bool.and_eq_true, decide_eq_true_eq, ascending_iff, pos, true_and]
    constructor
    · rintro ⟨bound, sorted⟩
      refine ⟨sorted, ?_⟩
      intro x hx
      obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.mp hx
      by_cases eq : i = ps.size - 1
      · subst i; exact bound
      have lt : ps[i] < ps[ps.size - 1] := by
        exact List.pairwise_iff_getElem.mp sorted i (ps.size - 1)
          (by simpa) (by simpa) (by omega)
      exact lt.trans bound
    · exact fun h => ⟨h.2 _ (Array.getElem_mem last), h.1⟩
  · simp [pos]

/-- A successful climb uses the whole supply and presents the root at the head. -/
private def Finished (ds : Array Digest) (root : Digest)
    (out : List (Nat × Digest) × Supply) : Prop :=
  out.2.missing = 0 ∧ out.2.next = ds.size ∧ out.1.head? = some (0, root)

/-- A valid final cursor implies validity at every earlier layer. -/
private theorem climb_available (suite : HashSuite) (ds : Array Digest)
    (n : Nat) (xs : List (Nat × Digest)) (s : Supply)
    (ok : Available ds (climb suite ds n xs s).2) : Available ds s := by
  induction n generalizing xs s with
  | zero => exact ok
  | succ n ih =>
    rw [climb] at ok
    exact (hashLayer_sound suite ds xs s (ih _ _ ok)).1

/-- Ordered bounded indices force the final row of a successful climb to be a singleton. -/
private theorem climb_sound (suite : HashSuite) (ds : Array Digest) (root : Digest)
    (n : Nat) (row : HashRow) (s : Supply)
    (order : (row.map Prod.fst).Pairwise (· < ·))
    (bound : ∀ i ∈ row.map Prod.fst, i < 2 ^ n)
    (ok : Finished ds root (climb suite ds n (hashedRow suite row) s)) :
    ∃ rows, Frontier suite root n (unused ds s) (row :: rows) := by
  induction n generalizing row s with
  | zero =>
    obtain ⟨_, full, head⟩ := ok
    rw [climb] at full head
    have empty : unused ds s = [] := by simp [unused, show s.next = ds.size from full]
    rw [empty]
    cases row with
    | nil => simp [hashedRow] at head
    | cons p row =>
      obtain ⟨i, b⟩ := p
      simp [hashedRow] at head
      obtain ⟨rfl, hr⟩ := head
      cases row with
      | nil => exact ⟨[], .root hr⟩
      | cons p row =>
        have gt : 0 < p.1 := (List.pairwise_cons.mp order).1 _ (by simp)
        have lt := bound p.1 (by simp)
        omega
  | succ n ih =>
    rw [climb] at ok
    have valid : Available ds (hashLayer suite ds (hashedRow suite row) s).2 :=
      climb_available suite ds n _ _ ⟨ok.1, ok.2.1.le⟩
    obtain ⟨_, ps, layer, eq⟩ := hashLayer_sound _ _ _ _ valid
    have sorted := layer.ordered (by rwa [hashed_indices])
    have bounded (j : Nat) (hj : j ∈ ps.map Prod.fst) : j < 2 ^ n := by
      obtain ⟨i, hi, rfl⟩ := layer.source j hj
      rw [hashed_indices] at hi
      have h := bound i hi
      rw [pow_succ] at h
      omega
    dsimp only at ok
    rw [eq] at ok
    obtain ⟨rows, above⟩ := ih ps _ sorted bounded ok
    exact ⟨ps :: rows, .step layer above⟩

/-- Executing a frontier leaves the cursor at the end and the root at the head. -/
private theorem Frontier.finish {suite root n supply row rows}
    (h : Frontier suite root n supply (row :: rows)) (ds : Array Digest) (s : Supply)
    (ok : Available ds s) (start : unused ds s = supply) :
    Finished ds root (climb suite ds n (hashedRow suite row) s) := by
  induction n generalizing supply row rows s with
  | zero =>
    cases h with
    | root hr =>
      have len := congrArg List.length start
      simp [unused] at len
      have full : s.next = ds.size := Nat.le_antisymm ok.2 (by omega)
      exact ⟨ok.1, full, by simp [climb, hashedRow, hr]⟩
  | succ n ih =>
    cases h with
    | step layer above =>
      obtain ⟨valid, suffix, eq⟩ := layer.run suite ds s ok start
      rw [climb]
      dsimp only [hashedRow] at eq ⊢
      rw [eq]
      exact ih above _ valid suffix

/-- With matching counts each executable leaf hash is taken inside the byte buffer. -/
private theorem initial_hashes (suite : HashSuite) (ps : Array Nat) (ls : Leaves)
    (hc : ls.count = ps.size) :
    (ps.toList.zipIdx.map fun (i, j) => (i, hashLeaf suite ls j)) =
      hashedRow suite (leafInputs ps ls) := by
  unfold hashedRow leafInputs
  rw [List.map_map]
  apply List.map_congr_left
  rintro ⟨i, j⟩ hm
  have hj : j < ls.count := by simpa [hc] using (List.mem_zipIdx hm).2.1
  exact congrArg (Prod.mk i) (hashLeaf_eq _ _ _ hj)

/-- The executable guards in order, with the final three tests grouped as `Finished`. -/
private theorem verify_guards (suite : HashSuite) (root : Digest) (depth width : Nat)
    (ps : Array Nat) (ls : Leaves) (ds : Array Digest) (level : Nat) :
    verifyMultiproof suite root depth width ps ls ds level = .ok () ↔
      (ls.count ≠ 0 → ls.width = width) ∧ ls.count = ps.size ∧ positionsValid depth ps = true ∧
      Finished ds root (climb suite ds depth
        (ps.toList.zipIdx.map fun (i, j) => (i, hashLeaf suite ls j)) ⟨0, 0⟩) := by
  unfold verifyMultiproof
  simp [Finished, bind, Except.bind, pure, Except.pure, throw, throwThe]
  split_ifs <;> simp_all
  tauto

/-- The multiproof check succeeds exactly when `digests` opens `leaves` at `positions` against
`root`. The statement has no premise. Lean's natural numbers cannot overflow, which removes
Rust's only extra failure, the length overflow at a depth of 64 or more. -/
theorem verifyMultiproof_ok {suite : HashSuite} {root : Digest} {depth width : Nat}
    {positions : Array Nat} {leaves : Leaves} {digests : Array Digest} {level : Nat} :
    verifyMultiproof suite root depth width positions leaves digests level = .ok () ↔
      Opens suite root depth width positions leaves digests := by
  rw [verify_guards, positionsValid_iff]
  constructor
  · rintro ⟨widthOK, count, ⟨pos, order, bound⟩, done⟩
    rw [initial_hashes _ _ _ count] at done
    refine ⟨widthOK (by omega), count, pos, order, bound, ?_⟩
    have h := climb_sound _ _ _ _ _ _ (by rw [leaf_indices]; exact order)
      (by rw [leaf_indices]; simpa using bound) done
    simpa [unused] using h
  · intro h
    refine ⟨fun _ => h.width, h.count, ⟨h.nonempty, h.ascending, h.bounded⟩, ?_⟩
    rw [initial_hashes _ _ _ h.count]
    obtain ⟨rows, frontier⟩ := h.frontier
    exact frontier.finish _ _ (by simp [Available]) (by simp [unused])

/-- Every opened leaf has an authentication path of `depth` siblings from its position to the
root. The path starts from the leaf's digest `leafSpec`. -/
theorem Opens.path {suite : HashSuite} {root : Digest} {depth width : Nat}
    {positions : Array Nat} {leaves : Leaves} {digests : Array Digest}
    (hOpens : Opens suite root depth width positions leaves digests) {leaf : Nat}
    (hLeaf : leaf < positions.size) :
    ∃ path : List Digest, path.length = depth ∧
      PathTo suite root path positions[leaf] (leafSpec suite leaves leaf) := by
  obtain ⟨rows, frontier⟩ := hOpens.frontier
  exact frontier.path (List.mem_of_getElem? (leafInputs_get positions leaves leaf hLeaf))

/-- Two openings at the same depth and positions use the same number of sibling digests. Their
roots, leaves and digests may differ. -/
theorem Opens.digests_size {suite : HashSuite} {root otherRoot : Digest} {depth width : Nat}
    {positions : Array Nat} {leaves otherLeaves : Leaves} {digests otherDigests : Array Digest}
    (hOpens : Opens suite root depth width positions leaves digests)
    (hOther : Opens suite otherRoot depth width positions otherLeaves otherDigests) :
    digests.size = otherDigests.size := by
  obtain ⟨_, h⟩ := hOpens.frontier
  obtain ⟨_, g⟩ := hOther.frontier
  simpa using h.count g (by rw [leaf_indices, leaf_indices])

/-- Take two openings with the same suite, depth, leaf width, root and positions. They have the
same leaves and the same sibling digests, or they give a collision. The collision is a pair of
distinct byte strings of equal length with the same digest. Both are hashed at the same height
and index. The first is hashed in the climb of the first opening, and the second in the climb of
the second. -/
theorem Opens.unique {suite : HashSuite} {root : Digest} {depth width : Nat}
    {positions : Array Nat} {leaves otherLeaves : Leaves} {digests otherDigests : Array Digest}
    (hOpens : Opens suite root depth width positions leaves digests)
    (hOther : Opens suite root depth width positions otherLeaves otherDigests) :
    (leaves = otherLeaves ∧ digests = otherDigests) ∨
      ∃ (height index : Nat) (first second : ByteArray),
        Hashed suite root depth positions leaves digests height index first ∧
        Hashed suite root depth positions otherLeaves otherDigests height index second ∧
        Collision suite first second := by
  by_cases collision : ∃ (height index : Nat) (a b : ByteArray),
      Hashed suite root depth positions leaves digests height index a ∧
      Hashed suite root depth positions otherLeaves otherDigests height index b ∧
      Collision suite a b
  · exact .inr collision
  obtain ⟨xs, h⟩ := hOpens.frontier
  obtain ⟨ys, g⟩ := hOther.frontier
  have hw := hOpens.width.trans hOther.width.symm
  obtain ⟨eq, supply⟩ := h.recover g (by rw [leaf_indices, leaf_indices])
    (leaf_width hOpens.count) (by rw [hw]; exact leaf_width hOther.count)
    (fun k i a b r t hr ht ha hb bad =>
      collision ⟨k, i, a, b, ⟨xs, r, h, hr, ha⟩, ⟨ys, t, g, ht, hb⟩, bad⟩)
  exact .inl ⟨leaves_eq hOpens.count hOther.count hw eq, Array.toList_inj.mp supply⟩

end BinaryJoltQed.Verifier.Whir
