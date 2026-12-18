import BinaryJoltQed.Protocol.Routes

/-!
# Route correctness: the parity of `cancelPairs`

`canonical` sorts the toggles of a router by `Entry.code` and cancels adjacent equal pairs
(`cancelPairs`). When `Entry.code` is injective on the toggles, the result holds an entry
exactly when the toggles hold it an odd number of times (`contains_cancelPairs_mergeSort`).
Over $\mathbb{F}_2$ this says that the 0/1 value of the entry in the route tensor is the number
of toggles that make it (`ofBool_contains_cancelPairs_mergeSort`), which is the step from the
dense router sum to the sparse sum over toggles in `Correct/Dense.lean`.
-/

namespace BinaryJoltQed.Protocol.Routes

/-- One step of `cancelPairs`: pop the top of the stack if it equals the next entry, otherwise
push the entry. -/
def cancelStep (acc : List Entry) (e : Entry) : List Entry :=
  match acc with
  | a :: rest => if a = e then rest else e :: acc
  | [] => [e]

theorem cancelPairs_eq (es : List Entry) : cancelPairs es = (es.foldl cancelStep []).reverse :=
  rfl

/-- Over $\mathbb{F}_2$, a step of `cancelPairs` adds one to the count of the entry it reads. -/
theorem count_cancelStep (acc : List Entry) (x e : Entry) :
    ((cancelStep acc x).count e : ZMod 2) = acc.count e + if x = e then 1 else 0 := by
  have two : (1 : ZMod 2) + 1 = 0 := rfl
  cases acc with
  | nil =>
    by_cases h : x = e <;> simp [cancelStep, h]
  | cons a rest =>
    by_cases hax : a = x
    · subst hax
      by_cases h : a = e
      · simp [cancelStep, h, add_assoc, two]
      · simp [cancelStep, h]
    · by_cases h : x = e
      · subst h; simp [cancelStep, hax]
      · simp [cancelStep, List.count_cons, h, hax]

/-- Over $\mathbb{F}_2$, the count of `e` after folding `cancelStep` over `l` is its count in the
stack plus its count in `l`. -/
theorem count_foldl_cancelStep (e : Entry) :
    ∀ (l acc : List Entry),
      ((l.foldl cancelStep acc).count e : ZMod 2) = acc.count e + l.count e
  | [], acc => by simp
  | x :: l, acc => by
    rw [List.foldl_cons, count_foldl_cancelStep e l, count_cancelStep, List.count_cons]
    by_cases hx : x = e
    · simp only [hx, ite_true, beq_self_eq_true]; push_cast; ring
    · have hx' : (x == e) = false := by simpa using hx
      simp [hx, hx']

/-- On a list sorted by code, with code injective on the stack and the list, the stack that
`cancelStep` builds is strictly decreasing in code from the top. -/
theorem pairwise_foldl_cancelStep :
    ∀ (l acc : List Entry), l.Pairwise (fun a b => a.code ≤ b.code) →
      (∀ a ∈ acc, ∀ x ∈ l, a.code ≤ x.code) →
      acc.Pairwise (fun a b => b.code < a.code) →
      (∀ a ∈ acc ++ l, ∀ b ∈ acc ++ l, a.code = b.code → a = b) →
      (l.foldl cancelStep acc).Pairwise (fun a b => b.code < a.code)
  | [], acc, _, _, hacc, _ => hacc
  | x :: l, acc, hl, hle, hacc, hinj => by
    rw [List.foldl_cons]
    rw [List.pairwise_cons] at hl
    -- the new stack lies in `acc` and `x`
    have hsub : ∀ a ∈ cancelStep acc x, a ∈ acc ∨ a = x := by
      intro a ha
      cases acc with
      | nil => simp only [cancelStep, List.mem_singleton] at ha; exact Or.inr ha
      | cons b rest =>
        by_cases hbx : b = x
        · simp only [cancelStep, hbx, ite_true] at ha
          exact Or.inl (List.mem_cons_of_mem _ ha)
        · simp only [cancelStep, hbx, ite_false, List.mem_cons] at ha
          rcases ha with h | h | h
          · exact Or.inr h
          · exact Or.inl (h ▸ List.mem_cons_self)
          · exact Or.inl (List.mem_cons_of_mem _ h)
    apply pairwise_foldl_cancelStep l
    · exact hl.2
    · intro a ha y hy
      rcases hsub a ha with h | h
      · exact hle a h y (List.mem_cons_of_mem _ hy)
      · subst h; exact hl.1 y hy
    · cases acc with
      | nil => simp [cancelStep]
      | cons b rest =>
        by_cases hbx : b = x
        · simp only [cancelStep, hbx, ite_true]
          exact (List.pairwise_cons.mp (hbx ▸ hacc)).2
        · simp only [cancelStep, hbx, ite_false]
          have hb : b.code < x.code := by
            have h₁ := hle b (by simp) x (by simp)
            rcases Nat.lt_or_eq_of_le h₁ with h | h
            · exact h
            · exact absurd (hinj b (by simp) x (by simp) h) hbx
          refine List.pairwise_cons.mpr ⟨fun a ha => ?_, hacc⟩
          rcases List.mem_cons.mp ha with h | h
          · subst h; exact hb
          · exact lt_trans ((List.pairwise_cons.mp hacc).1 a h) hb
    · intro a ha b hb
      have mem : ∀ y ∈ cancelStep acc x ++ l, y ∈ acc ++ x :: l := by
        intro y hy
        rcases List.mem_append.mp hy with h | h
        · rcases hsub y h with h' | h'
          · exact List.mem_append_left _ h'
          · subst h'; simp
        · simp [h]
      exact hinj a (mem a ha) b (mem b hb)

/-- `Entry.code` orders entries totally. -/
private theorem code_le_total (a b : Entry) :
    (decide (a.code ≤ b.code) || decide (b.code ≤ a.code)) = true := by
  simp only [Bool.or_eq_true, decide_eq_true_eq]
  omega

/-- When `Entry.code` is injective on `L`, sorting `L` by code and cancelling equal pairs gives a
list without duplicates in which each entry occurs as often as in `L`, modulo two. -/
theorem cancelPairs_mergeSort (L : List Entry)
    (hinj : ∀ a ∈ L, ∀ b ∈ L, a.code = b.code → a = b) :
    (cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).Nodup ∧
      ∀ e, ((cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).count e : ZMod 2) =
        L.count e := by
  set M := L.mergeSort fun a b => decide (a.code ≤ b.code)
  have hperm : M.Perm L := List.mergeSort_perm L _
  have hsorted : M.Pairwise (fun a b => a.code ≤ b.code) := by
    have := List.pairwise_mergeSort (le := fun a b : Entry => decide (a.code ≤ b.code))
      (fun a b c hab hbc => by simp only [decide_eq_true_eq] at *; omega) code_le_total L
    simpa using this
  have hinjM : ∀ a ∈ ([] : List Entry) ++ M, ∀ b ∈ [] ++ M, a.code = b.code → a = b := by
    intro a ha b hb
    simp only [List.nil_append] at ha hb
    exact hinj a (hperm.subset ha) b (hperm.subset hb)
  have hpw := pairwise_foldl_cancelStep M [] hsorted (by simp) List.Pairwise.nil hinjM
  refine ⟨?_, fun e => ?_⟩
  · rw [cancelPairs_eq, List.nodup_reverse]
    exact hpw.imp fun h => (Nat.ne_of_lt h).symm ∘ congrArg Entry.code
  · rw [cancelPairs_eq, List.count_reverse, count_foldl_cancelStep, hperm.count_eq]
    simp

/-- **Parity of `canonical`.** When `Entry.code` is injective on `L`, an entry lies in the
sorted and cancelled list exactly when `L` holds it an odd number of times. -/
theorem contains_cancelPairs_mergeSort (L : List Entry)
    (hinj : ∀ a ∈ L, ∀ b ∈ L, a.code = b.code → a = b) (e : Entry) :
    (cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).contains e = true ↔ L.count e % 2 = 1 := by
  obtain ⟨hnd, hcount⟩ := cancelPairs_mergeSort L hinj
  have h := (ZMod.natCast_eq_natCast_iff' _ _ 2).mp (hcount e)
  rw [← h, List.contains_iff_mem, ← List.count_pos_iff]
  have := List.nodup_iff_count_le_one.mp hnd e
  omega

/-- The 0/1 value over $\mathbb{F}_2$ of an entry of the sorted and cancelled list is the number of
times `L` holds the entry. -/
theorem ofBool_contains_cancelPairs_mergeSort (L : List Entry)
    (hinj : ∀ a ∈ L, ∀ b ∈ L, a.code = b.code → a = b) (e : Entry) :
    (Tables.ofBool ((cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).contains e) : ZMod 2) =
      (L.count e : ZMod 2) := by
  obtain ⟨hnd, hcount⟩ := cancelPairs_mergeSort L hinj
  rw [← hcount e]
  have := List.nodup_iff_count_le_one.mp hnd e
  cases hc : (cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).contains e
  · have h0 : (cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).count e = 0 :=
      List.count_eq_zero.mpr (by simpa [List.contains_iff_mem] using hc)
    rw [h0]; rfl
  · have h1 : (cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).count e = 1 := by
      have : 0 < (cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).count e :=
        List.count_pos_iff.mpr (by simpa [List.contains_iff_mem] using hc)
      omega
    rw [h1]; rfl

/-- `Entry.code` is injective on entries whose sources are below $2^{10}$ and whose selectors are
below $2^9$, the largest index ranges of the routers. -/
theorem code_injective {a b : Entry} (ha : a.source < 1024 ∧ a.selector < 512)
    (hb : b.source < 1024 ∧ b.selector < 512) (h : a.code = b.code) : a = b := by
  obtain ⟨ac, as, ah⟩ := a
  obtain ⟨bc, bs, bh⟩ := b
  simp only [Entry.code] at h ha hb
  simp only [Entry.mk.injEq]
  omega

end BinaryJoltQed.Protocol.Routes
