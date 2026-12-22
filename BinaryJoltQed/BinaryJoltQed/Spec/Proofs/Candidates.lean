import BinaryJoltQed.Spec.Proofs.SegmentBudget

/-!
# The verifier's address choices and placement trials

The verifier can place the native addresses and the integer records using a candidate that
meets the sheet budget.
-/

namespace BinaryJoltQed.Spec.Packing

open Protocol Verifier

/-- The native column prefix charged to an address choice. -/
def columns (choice : AddressChoice) := Layout.fixedColumns + choice.1.2.2.1

/-- Each retained pair uses at most one sheet. -/
theorem columnLimit {b a : ℕ} {choice : AddressChoice} (mem : choice ∈ chunkCandidates b a) :
    columns choice ≤ Layout.width := by
  obtain ⟨_, _, hr⟩ := List.mem_flatMap.mp mem
  obtain ⟨_, _, eq⟩ := List.mem_filterMap.mp hr
  dsimp only at eq
  split at eq <;> try contradiction
  cases eq
  exact le_of_not_gt (by assumption)

/-- Taking up to twelve chunks gives a candidate with at most 64 indicators per address. -/
private theorem compact {n : ℕ} (hn : 1 ≤ n ∧ n ≤ 31) :
    min 12 n ∈ (List.range' 1 (min 12 n)).filter (chunksFit n) ∧
      widthColumns (Layout.balancedWidths n (min 12 n)) ≤ 64 := by
  have table : ∀ i : Fin 31, let b := i.val + 1
    min 12 b ∈ (List.range' 1 (min 12 b)).filter (chunksFit b) ∧
      widthColumns (Layout.balancedWidths b (min 12 b)) ≤ 64 := by decide +kernel
  simpa only [Nat.sub_add_cancel hn.1] using table ⟨n - 1, by omega⟩

/-- The canonical bytecode and RAM sizes have at least one joint address choice. -/
theorem candidates {b a : ℕ} (hb : 1 ≤ b ∧ b ≤ 28) (ha : 5 ≤ a ∧ a ≤ 31) :
    chunkCandidates b a ≠ [] := by
  obtain ⟨bc, wb⟩ := compact (n := b) (by omega)
  obtain ⟨ram, wr⟩ := compact (n := a) (by omega)
  let used := widthColumns (Layout.balancedWidths b (min 12 b)) +
    widthColumns (Layout.balancedWidths a (min 12 a))
  refine List.ne_nil_of_mem (a := ((min 12 b + min 12 a, max (min 12 b) (min 12 a),
    used, min 12 a), min 12 b, min 12 a)) ?_
  apply List.mem_flatMap.mpr
  refine ⟨_, bc, List.mem_filterMap.mpr ⟨_, ram, ?_⟩⟩
  dsimp only
  have room : ¬ Layout.width < Layout.fixedColumns + used := by
    unfold used Layout.width Layout.fixedColumns
    omega
  exact ite_eq_right room

variable {cfg t} {h : Header cfg t} {b : ℕ} {capacities : Fin mClassCount → ℕ}

/-- Every candidate keeps its native key and a checked packing for the chosen integer layout. -/
structure Trial (h : Header cfg t) (b : ℕ) (c : Candidate) : Prop where
  member : (c.nativeKey, c.placement.bytecodeChunks, c.placement.ramChunks) ∈
    chunkCandidates b h.logKRam.toNat
  small : ∀ l ∈ c.placement.integer, Small t l
  sheets : c.placement.logSheets ≤ 4
  correct : Correct t (Layout.fixedColumns + c.nativeKey.2.2.1) (c.placement.segments h)
    (c.placement.logSheets, c.placement.rects)

set_option maxHeartbeats 1600000 in
/-- Retry may replace the initial packing only with another successful, no larger one. -/
private theorem trialExists (lim : Limits h) {choice : AddressChoice}
    (mem : choice ∈ chunkCandidates b h.logKRam.toNat) (integer : Option IntegerPlacement)
    (small : ∀ l ∈ integer, Small t l) :
    ∃ c, placeCandidate h choice integer = some c ∧ Trial h b c ∧ c.placement.integer = integer := by
  obtain ⟨key, bc, ram⟩ := choice
  let p : Placement := ⟨bc, ram, 0, integer, []⟩
  have areaOk := (segmentBudget lim p small).1
  obtain ⟨largest, placed, sheets⟩ := allocateFits lim.trace.2 (columnLimit mem) areaOk
  have first := correct placed
  unfold placeCandidate
  dsimp only [columns, p] at placed
  simp only [Option.bind_eq_bind, placed, Option.bind_some, Option.pure_def]
  refine ⟨_, rfl, ⟨mem, small, ?_, ?_⟩, rfl⟩
  all_goals
    dsimp only
    split <;> try assumption
    rename_i result retry
    split at retry <;> try contradiction
    have other := correct retry
    split
    · rename_i allowed
      simp only [Bool.and_eq_true, decide_eq_true_eq] at allowed
      first | exact other | exact allowed.1.trans sheets
    · assumption

/-- A nonempty filtered search returns some successful input, regardless of the sort key. -/
private theorem pick {xs : List AddressChoice} {f : AddressChoice → Option Candidate}
    (hit : ∃ x ∈ xs, ∃ c, f x = some c) :
    ∃ c, ((xs.filterMap f).mergeSort Candidate.before).head? = some c ∧
      ∃ x ∈ xs, f x = some c := by
  cases eq : ((xs.filterMap f).mergeSort Candidate.before).head? with
  | none =>
    obtain ⟨x, hx, c, hc⟩ := hit
    have member : c ∈ (xs.filterMap f).mergeSort Candidate.before :=
      List.mem_mergeSort.mpr (List.mem_filterMap.mpr ⟨x, hx, hc⟩)
    rw [List.head?_eq_none_iff.mp eq] at member
    contradiction
  | some c =>
    exact ⟨c, rfl, List.mem_filterMap.mp (List.mem_mergeSort.mp (List.mem_of_head? eq))⟩

/-- The baseline area check passes for every pointer on the frontier. -/
private theorem baseline (lim : Limits h) (total : ∑ i, capacities i ≤ 2 ^ t) (inter : Bool)
    {used : ℕ} (room : used ≤ Layout.width) :
    let cost := fun d => area (StraddleFamily.all.flatMap h.straddlePrefix ++
      integerSegments t (adviceLayout capacities inter d))
    ∃ start upgrades, baselinePointers t used cost = some (start :: upgrades) ∧
      start :: upgrades ⊆ pointerFrontier t := by
  intro cost
  have bound (d : ℕ) (hd : d ∈ pointerFrontier t) : t + sheetsForArea t used (cost d) ≤ maxLogRows := by
    let p : Placement := ⟨0, 0, 0, some (adviceLayout capacities inter d), []⟩
    have ok : ∀ l ∈ p.integer, Small t l := by
      intro l hl
      cases Option.some.inj hl
      exact adviceSmall lim total inter hd
    have budget := (segmentBudget lim p ok).1
    simp only [Placement.segments, p, Option.toList_some, List.flatMap_cons, List.flatMap_nil,
      List.append_nil] at budget
    have padded : (cost d + 2 ^ t - 1) / 2 ^ t ≤ 2048 := by
      apply Nat.le_of_lt_succ
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]
      change cost d ≤ 2048 * 2 ^ t at budget
      have := Nat.two_pow_pos t
      omega
    have sheets : sheetsForArea t used (cost d) ≤ 4 := by
      apply Nat.clog_le_of_le_pow
      unfold Layout.width at room
      omega
    have := lim.trace
    unfold maxLogRows
    omega
  obtain ⟨compact, first⟩ := Option.isSome_iff_exists.mp
    (show (pointerFrontier t).head?.isSome from by simpa using (frontierFacts lim.trace).1)
  have suffix (d : ℕ) (hd : d ∈ pointerFrontier t) :
      ∃ start upgrades, (pointerFrontier t).dropWhile (· != d) = start :: upgrades := by
    suffices ∀ xs : List ℕ, d ∈ xs → ∃ a as, xs.dropWhile (· != d) = a :: as from this _ hd
    intro xs
    induction xs with
    | nil => simp
    | cons a as ih =>
      intro ha
      by_cases eq : a = d
      · subst a; simp
      · simpa [List.dropWhile_cons, eq] using ih ((List.mem_cons.mp ha).resolve_left (Ne.symm eq))
  have finish (d : ℕ) (hd : d ∈ pointerFrontier t) :
      ∃ start upgrades,
        (do guard (t + sheetsForArea t used (cost d) ≤ maxLogRows)
            pure ((pointerFrontier t).dropWhile (· != d)) : Option (List ℕ)) = some (start :: upgrades) ∧
          start :: upgrades ⊆ pointerFrontier t := by
    obtain ⟨start, upgrades, eq⟩ := suffix d hd
    exact ⟨_, _, by simp [guard, bound d hd, eq], eq ▸ List.dropWhile_subset _⟩
  simp only [baselinePointers, first, Option.bind_eq_bind, Option.bind_some]
  apply finish
  have hc := List.mem_of_head? first
  split
  · exact hc
  · cases last : ((pointerFrontier t).filter fun d => pointerCells t d ≤ 64).getLast? with
    | none => exact hc
    | some d => exact (List.mem_filter.mp (List.mem_of_mem_getLast? last)).1

/-- Upgrades stay on the chosen suffix of the frontier. -/
private theorem upgradeMember (t n : ℕ) (f : ℕ → ℕ) (start : ℕ) (xs : List ℕ) :
    upgradePointer t n f start xs ∈ start :: xs := by
  induction xs generalizing start with
  | nil => exact List.mem_cons_self
  | cons x xs ih =>
    rw [upgradePointer]
    split
    · exact List.mem_cons_of_mem _ (ih x)
    · exact List.mem_cons_self

/-- The minimum-column choice passes the sheet comparison, so the integer search succeeds. -/
private theorem integerChoice (lim : Limits h) (total : ∑ i, capacities i ≤ 2 ^ t)
    (hb : 1 ≤ b ∧ b ≤ 28) (inter : Bool) :
    ∃ c, selectInteger h capacities (chunkCandidates b h.logKRam.toNat) inter = some c ∧
      Trial h b c ∧ c.placement.integer.isSome := by
  let xs := chunkCandidates b h.logKRam.toNat
  have nonempty : (xs.map columns).min? ≠ none := by simp [xs, candidates hb lim.ram]
  obtain ⟨minimum, eq⟩ := Option.ne_none_iff_exists'.mp nonempty
  obtain ⟨choice, mem, used⟩ := List.mem_map.mp (List.min?_mem eq)
  obtain ⟨start, upgrades, base, subset⟩ := baseline lim total inter (columnLimit mem)
  rw [used] at base
  let advice := adviceLayout capacities inter
  let cost := fun d => area (StraddleFamily.all.flatMap h.straddlePrefix ++ integerSegments t (advice d))
  let sheets := fun x d => sheetsForArea t (columns x) (cost d)
  let layout := fun x => advice (upgradePointer t (Nat.clog 2 (advice start).ranks)
    (sheets x) start upgrades)
  have small (x) : Small t (layout x) := adviceSmall lim total inter (subset (upgradeMember ..))
  let f := fun x => do
    guard (sheets x start = sheetsForArea t minimum (cost start))
    placeCandidate h x (some (layout x))
  obtain ⟨c, found, _⟩ := trialExists lim mem (some (layout choice))
    (by intro l hl; cases Option.some.inj hl; exact small _)
  have hit : f choice = some c := by simp [f, sheets, used, guard, found]
  obtain ⟨selected, head, x, hx, success⟩ := pick (xs := xs) (f := f) ⟨_, mem, c, hit⟩
  obtain ⟨_, _, accepted⟩ := Option.bind_eq_some_iff.mp success
  obtain ⟨result, placed, valid, same⟩ := trialExists lim hx (some (layout x))
    (by intro l hl; cases Option.some.inj hl; exact small _)
  cases Option.some.inj (placed.symm.trans accepted)
  refine ⟨_, ?_, valid, by rw [same]; rfl⟩
  unfold selectInteger
  refine Option.bind_eq_some_iff.mpr ⟨minimum, eq, ?_⟩
  refine Option.bind_eq_some_iff.mpr ⟨start :: upgrades, base, ?_⟩
  exact head

/-- All selection branches give a valid trial when the header's integer capacities fit the
trace, including separate advice and rank padding.
`crates/binary-jolt-arith/src/family/capacity.rs::spans` -/
theorem selectedTrial (lim : Limits h) (total : ∑ i, h.integerCapacity i ≤ 2 ^ t)
    (hb : 1 ≤ b ∧ b ≤ 28) :
    ∃ c, selectedPlacement h b = some c.placement ∧ Trial h b c := by
  let xs := chunkCandidates b h.logKRam.toNat
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (candidates hb lim.ram)
  obtain ⟨c, hc, _⟩ := trialExists lim hx none (by simp)
  obtain ⟨retained, head, y, hy, chosen⟩ := pick (xs := xs)
    (f := fun z => placeCandidate h z none) ⟨_, hx, c, hc⟩
  obtain ⟨r, hr, valid, _⟩ := trialExists lim hy none (by simp)
  cases Option.some.inj (hr.symm.trans chosen)
  obtain ⟨inter, hi, vi, li⟩ := integerChoice lim total hb true
  obtain ⟨sep, hs, vs, ls⟩ := integerChoice lim total hb false
  let selected := if inter.narrowed then
    if sep.placement.logSheets ≤ inter.placement.logSheets then sep else inter
    else inter
  have both : Trial h b selected ∧ selected.placement.integer.isSome := by
    unfold selected
    split_ifs <;> first | exact ⟨vi, li⟩ | exact ⟨vs, ls⟩
  obtain ⟨l, hl⟩ := Option.isSome_iff_exists.mp both.2
  obtain ⟨trial, ht, vt, _⟩ := trialExists lim both.1.member
    (some {l with ranks := 2 ^ Nat.clog 2 l.ranks})
    (by intro other ho; cases Option.some.inj ho; exact (both.1.small l hl).pad)
  unfold selectedPlacement
  dsimp only [xs, Option.bind_eq_bind] at head ⊢
  rw [head, Option.bind_some]
  split
  · exact ⟨_, rfl, valid⟩
  · have fits : (guard ((∑ i, h.integerCapacity i) ≤ 2 ^ t) : Option Unit) = some () := by
      simp [guard, total]
    rw [fits, Option.bind_some, hi, Option.bind_some]
    cases narrowed : inter.narrowed <;>
      simp only [selected, narrowed, Bool.false_eq_true, ↓reduceIte, hs, Option.pure_def,
        Option.bind_some] at both hl ht ⊢
    all_goals
      rw [hl]
      dsimp only
      rw [ht]
      dsimp only
      split_ifs <;> first | exact ⟨_, rfl, vt⟩ | exact ⟨_, rfl, vi⟩ | exact ⟨_, rfl, vs⟩

end BinaryJoltQed.Spec.Packing
