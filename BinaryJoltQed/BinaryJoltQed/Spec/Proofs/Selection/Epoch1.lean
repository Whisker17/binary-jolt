import BinaryJoltQed.Spec.Proofs.Candidates
import BinaryJoltQed.Spec.Proofs.Selection
import BinaryJoltQed.Spec.Proofs.SegmentBudget.Epoch1

/-!
# The epoch-1 M packing and sheet selection

The epoch-1 search places the M records after the crossing prefix exactly as epoch 5 does. Every
address choice of the canonical sizes packs the prefix and the M segments with a sheet exponent of
at most four, so in at most 16 sheets: one rectangle of the right size per segment, inside the
committed rows, clear of the native columns and pairwise disjoint. The selected placement reserves
the header's declared M capacities. Its physical ranks hold that reservation and may exceed it
after padding.

The search statements take any prefix within `PrefixBudget`, and the header statements apply them
to `Header.prefix`.

## Main definitions

* `Trial`: a candidate with a canonical address choice, small M parts, a sheet exponent of at most
  four and a correct packing of the prefixed segments.

## Main results

* `trialExists`, `integerChoice`, `selectTrial`: every search step succeeds after a small prefix.
* `selectedTrial`: the placement of a header within its limits exists and is a trial.
* `selectLayout`, `selectedIntegerLayout`: the selected M layout serves the declared capacities.
* `selectedCapacity`, `selectedRanks`: the declared reservation and the physical ranks.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Packing Bytecode Verifier Protocol

/-- The candidate after the prefix `pre` uses an address choice of the canonical sizes, small M
parts and a sheet exponent of at most four, so at most 16 sheets. Its rectangles pack the prefixed
segments.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::from_admitted_rects` -/
structure Trial (logT logKRam logKBytecode : ℕ) (pre : Prefix) (candidate : Candidate) : Prop where
  /-- The native key and chunk counts form an address choice. -/
  member : (candidate.nativeKey, candidate.placement.bytecodeChunks,
    candidate.placement.ramChunks) ∈ chunkCandidates logKBytecode logKRam
  /-- The M parts use an allowed pointer and at most `2^t` physical ranks. -/
  small : ∀ layout ∈ candidate.placement.integer, Small logT layout
  /-- The sheet exponent is at most four: at most `2^4` sheets. -/
  sheets : candidate.placement.logSheets ≤ 4
  /-- Rectangle `i` has the size of prefixed segment `i`. The rectangles lie inside the committed
  rows, avoid the native columns of the trace rows and are pairwise disjoint. -/
  correct : Correct logT (Layout.fixedColumns + candidate.nativeKey.2.2.1)
    (candidate.placement.prefixedSegments logT pre.segments)
    (candidate.placement.logSheets, candidate.placement.rects)

set_option maxHeartbeats 1600000 in
/-- After a prefix within its budget, every address choice places any small M parts with a correct
packing, whether or not the alignment retry replaces the first allocation. The candidate keeps
those parts. -/
theorem trialExists {logT logKRam logKBytecode : ℕ} (ht : 1 ≤ logT ∧ logT ≤ 28) {pre : Prefix}
    (budget : PrefixBudget logT pre) {choice : AddressChoice}
    (mem : choice ∈ chunkCandidates logKBytecode logKRam) (integer : Option IntegerPlacement)
    (small : ∀ layout ∈ integer, Small logT layout) :
    ∃ candidate, placeCandidate logT pre choice integer = some candidate ∧
      Trial logT logKRam logKBytecode pre candidate ∧ candidate.placement.integer = integer := by
  obtain ⟨key, bc, ram⟩ := choice
  let p : Placement := ⟨bc, ram, 0, integer, []⟩
  have areaOk := (segmentBudget ht.2 budget p small).1
  obtain ⟨largest, placed, sheets⟩ := allocateFits ht.2 (columnLimit mem) areaOk
  have first := Packing.correct placed
  unfold placeCandidate
  dsimp only [columns, p] at placed
  simp only [Option.bind_eq_bind, placed, Option.bind_some, Option.pure_def]
  refine ⟨_, rfl, ⟨mem, small, ?_, ?_⟩, rfl⟩
  all_goals
    dsimp only
    split <;> try assumption
    rename_i result retry
    split at retry <;> try contradiction
    have other := Packing.correct retry
    split
    · rename_i allowed
      simp only [Bool.and_eq_true, decide_eq_true_eq] at allowed
      first | exact other | exact allowed.1.trans sheets
    · assumption

/-- A sorted list's first element is still an element of the original list. -/
private theorem firstChoice {l : List Candidate} {c : Candidate}
    (h : (l.mergeSort Candidate.before).head? = some c) : c ∈ l := by
  exact List.mem_mergeSort.mp (List.mem_of_mem_head? h)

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
    exact ⟨c, rfl, List.mem_filterMap.mp (firstChoice eq)⟩

/-- The baseline area check passes for every pointer on the frontier. -/
private theorem baseline {t : ℕ} (ht : 1 ≤ t ∧ t ≤ 28) {pre : Prefix}
    (budget : PrefixBudget t pre) {capacities : Fin mClassCount → ℕ}
    (total : ∑ i, capacities i ≤ 2 ^ t) (inter : Bool)
    {used : ℕ} (room : used ≤ Layout.width) :
    let cost := fun d => area (pre.segments ++ integerSegments t (adviceLayout capacities inter d))
    ∃ start upgrades, baselinePointers t used cost = some (start :: upgrades) ∧
      start :: upgrades ⊆ pointerFrontier t := by
  intro cost
  have bound (d : ℕ) (hd : d ∈ pointerFrontier t) :
      t + sheetsForArea t used (cost d) ≤ maxLogRows := by
    let p : Placement := ⟨0, 0, 0, some (adviceLayout capacities inter d), []⟩
    have ok : ∀ l ∈ p.integer, Small t l := by
      intro l hl
      cases Option.some.inj hl
      exact adviceFits ht total inter hd
    have boundArea := (segmentBudget ht.2 budget p ok).1
    simp only [Placement.prefixedSegments, p, Option.toList_some, List.flatMap_cons, List.flatMap_nil,
      List.append_nil] at boundArea
    have padded : (cost d + 2 ^ t - 1) / 2 ^ t ≤ 2048 := by
      apply Nat.le_of_lt_succ
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]
      change cost d ≤ 2048 * 2 ^ t at boundArea
      have := Nat.two_pow_pos t
      omega
    have sheets : sheetsForArea t used (cost d) ≤ 4 := by
      apply Nat.clog_le_of_le_pow
      unfold Layout.width at room
      omega
    unfold maxLogRows
    omega
  obtain ⟨compact, first⟩ := Option.isSome_iff_exists.mp
    (show (pointerFrontier t).head?.isSome from by simpa using (frontierFacts ht).1)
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

/-- After a prefix within its budget, the joint search for capacities that fit the trace returns
a trial with M parts, for either advice format. -/
theorem integerChoice {logT logKRam logKBytecode : ℕ} (ht : 1 ≤ logT ∧ logT ≤ 28)
    (ha : 5 ≤ logKRam ∧ logKRam ≤ 31) (hb : 1 ≤ logKBytecode ∧ logKBytecode ≤ 28)
    {pre : Prefix} (budget : PrefixBudget logT pre) {capacities : Fin mClassCount → ℕ}
    (total : ∑ i, capacities i ≤ 2 ^ logT) (interleave : Bool) :
    ∃ candidate, selectInteger logT pre capacities (chunkCandidates logKBytecode logKRam)
      interleave = some candidate ∧ Trial logT logKRam logKBytecode pre candidate ∧
      candidate.placement.integer.isSome := by
  let xs := chunkCandidates logKBytecode logKRam
  have nonempty : (xs.map columns).min? ≠ none := by simp [xs, candidates hb ha]
  obtain ⟨minimum, eq⟩ := Option.ne_none_iff_exists'.mp nonempty
  obtain ⟨choice, mem, used⟩ := List.mem_map.mp (List.min?_mem eq)
  obtain ⟨start, upgrades, base, subset⟩ := baseline ht budget total interleave (columnLimit mem)
  rw [used] at base
  let advice := adviceLayout capacities interleave
  let cost := fun d => area (pre.segments ++ integerSegments logT (advice d))
  let sheets := fun x d => sheetsForArea logT (columns x) (cost d)
  let layout := fun x => advice (upgradePointer logT (Nat.clog 2 (advice start).ranks)
    (sheets x) start upgrades)
  have small (x) : Small logT (layout x) :=
    adviceFits ht total interleave (subset (upgradeMember ..))
  let f := fun x => do
    guard (sheets x start = sheetsForArea logT minimum (cost start))
    placeCandidate logT pre x (some (layout x))
  obtain ⟨c, found, _⟩ := trialExists ht budget mem (some (layout choice))
    (by intro l hl; cases Option.some.inj hl; exact small _)
  have hit : f choice = some c := by simp [f, sheets, used, guard, found]
  obtain ⟨selected, head, x, hx, success⟩ := pick (xs := xs) (f := f) ⟨_, mem, c, hit⟩
  obtain ⟨_, _, accepted⟩ := Option.bind_eq_some_iff.mp success
  obtain ⟨result, placed, valid, same⟩ := trialExists ht budget hx (some (layout x))
    (by intro l hl; cases Option.some.inj hl; exact small _)
  cases Option.some.inj (placed.symm.trans accepted)
  refine ⟨_, ?_, valid, by rw [same]; rfl⟩
  unfold selectInteger
  refine Option.bind_eq_some_iff.mpr ⟨minimum, eq, ?_⟩
  refine Option.bind_eq_some_iff.mpr ⟨start :: upgrades, base, ?_⟩
  exact head

/-- After a prefix within its budget, the search for capacities that fit the trace returns a
trial, through every branch: no M reservation, separate advice and rank padding. -/
theorem selectTrial {logT logKRam logKBytecode : ℕ} (ht : 1 ≤ logT ∧ logT ≤ 28)
    (ha : 5 ≤ logKRam ∧ logKRam ≤ 31) (hb : 1 ≤ logKBytecode ∧ logKBytecode ≤ 28)
    {pre : Prefix} (budget : PrefixBudget logT pre) {capacities : Fin mClassCount → ℕ}
    (total : ∑ i, capacities i ≤ 2 ^ logT) :
    ∃ candidate, selectPlacement logT pre capacities logKBytecode logKRam =
      some candidate.placement ∧ Trial logT logKRam logKBytecode pre candidate := by
  let xs := chunkCandidates logKBytecode logKRam
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (candidates hb ha)
  obtain ⟨c, hc, _⟩ := trialExists ht budget hx none (by simp)
  obtain ⟨retained, head, y, hy, chosen⟩ := pick (xs := xs)
    (f := fun z => placeCandidate logT pre z none) ⟨_, hx, c, hc⟩
  obtain ⟨r, hr, valid, _⟩ := trialExists ht budget hy none (by simp)
  cases Option.some.inj (hr.symm.trans chosen)
  obtain ⟨inter, hi, vi, li⟩ := integerChoice ht ha hb budget total true
  obtain ⟨sep, hs, vs, ls⟩ := integerChoice ht ha hb budget total false
  let selected := if inter.narrowed then
    if sep.placement.logSheets ≤ inter.placement.logSheets then sep else inter
    else inter
  have both : Trial logT logKRam logKBytecode pre selected ∧ selected.placement.integer.isSome := by
    unfold selected
    split_ifs <;> first | exact ⟨vi, li⟩ | exact ⟨vs, ls⟩
  obtain ⟨l, hl⟩ := Option.isSome_iff_exists.mp both.2
  obtain ⟨trial, placed, vt, _⟩ := trialExists ht budget both.1.member
    (some {l with ranks := 2 ^ Nat.clog 2 l.ranks})
    (by intro other ho; cases Option.some.inj ho; exact (both.1.small l hl).pad)
  unfold selectPlacement
  dsimp only [xs, Option.bind_eq_bind] at head ⊢
  rw [head, Option.bind_some]
  split
  · exact ⟨_, rfl, valid⟩
  · have fits : (guard ((∑ i, capacities i) ≤ 2 ^ logT) : Option Unit) = some () := by
      simp [guard, total]
    rw [fits, Option.bind_some, hi, Option.bind_some]
    cases narrowed : inter.narrowed <;>
      simp only [selected, narrowed, Bool.false_eq_true, ↓reduceIte, hs, Option.pure_def,
        Option.bind_some] at both hl placed ⊢
    all_goals
      rw [hl]
      dsimp only
      rw [placed]
      dsimp only
      split_ifs <;> first | exact ⟨_, rfl, vt⟩ | exact ⟨_, rfl, vi⟩ | exact ⟨_, rfl, vs⟩

/-- The placement of a header within its limits, whose declared M capacities fit the trace,
exists and is a trial. -/
theorem selectedTrial {configuration : Configuration} {logT : ℕ}
    {header : Header configuration logT} (limits : Limits header)
    (total : ∑ i, header.integerCapacity i ≤ 2 ^ logT) {logKBytecode : ℕ}
    (hb : 1 ≤ logKBytecode ∧ logKBytecode ≤ 28) :
    ∃ candidate, selectedPlacement header logKBytecode = some candidate.placement ∧
      Trial logT header.logKRam.toNat logKBytecode header.prefix candidate :=
  selectTrial limits.trace limits.ram hb (prefixBudget limits) total

/-- A successful placement attempt leaves the integer layout unchanged. -/
private theorem candidateLayout {t : ℕ} {pre : Prefix}
    {choice : AddressChoice} {integer : Option IntegerPlacement}
    {c : Candidate} (h : placeCandidate t pre choice integer = some c) :
    c.placement.integer = integer := by
  rcases choice with ⟨key, b, r⟩
  simp only [placeCandidate, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at h
  obtain ⟨_, _, h⟩ := h
  cases h
  rfl

/-- All members of the baseline suffix use positive chunk counts. -/
private theorem baselinePositive {t used : ℕ} {area : ℕ → ℕ} {xs : List ℕ}
    (h : baselinePointers t used area = some xs) : ∀ x ∈ xs, 0 < x := by
  simp only [baselinePointers, Option.bind_eq_bind, Option.bind_eq_some_iff, pure,
    Option.some.injEq] at h
  obtain ⟨_, _, _, _, rfl⟩ := h
  intro x hx
  have member := List.dropWhile_subset _ hx
  unfold pointerFrontier at member
  obtain ⟨hx, _⟩ := List.mem_filter.mp (List.mem_reverse.mp member)
  obtain ⟨i, _, rfl⟩ := List.mem_range'.mp (List.mem_filter.mp hx).1
  omega

/-- A selected nonempty candidate uses the advice layout at an allowed pointer width. -/
private theorem integerTrial {t : ℕ} {pre : Prefix} {capacities : Fin mClassCount → ℕ}
    {addresses : List AddressChoice} {interleave : Bool} {c : Candidate}
    (h : selectInteger t pre capacities addresses interleave = some c) :
    ∃ layout, c.placement.integer = some layout ∧ LiveLayout capacities layout := by
  simp only [selectInteger, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨_, _, xs, base, h⟩ := h
  cases xs with
  | nil => contradiction
  | cons start upgrades =>
    dsimp only at h
    obtain ⟨choice, _, place⟩ := List.mem_filterMap.mp (firstChoice h)
    simp only [Option.bind_eq_some_iff] at place
    obtain ⟨_, _, place⟩ := place
    have self (l : IntegerPlacement) : Covers l l := ⟨le_rfl, rfl, rfl, rfl, rfl, rfl⟩
    exact ⟨_, candidateLayout place, interleave, _,
      baselinePositive base _ (upgradeMember ..), self _⟩

/-- Rounding up the rank count preserves every other field and cannot truncate a rank. -/
private theorem paddedLayout {capacities : Fin mClassCount → ℕ} {layout : IntegerPlacement}
    (ok : LiveLayout capacities layout) :
    LiveLayout capacities { layout with ranks := 2 ^ Nat.clog 2 layout.ranks } := by
  obtain ⟨interleave, chunks, pos, h⟩ := ok
  exact ⟨interleave, chunks, pos, h.ranks.trans (Nat.le_pow_clog (by decide) _),
    h.width, h.pointer, h.upper, h.packed, h.capacities⟩

/-- A selected placement with M parts serves capacities that fit the trace with their advice
layout. A placement without M parts comes from capacities that sum to zero. -/
theorem selectLayout {logT logKRam logKBytecode : ℕ} {pre : Prefix}
    {capacities : Fin mClassCount → ℕ} {placement : Placement}
    (h : selectPlacement logT pre capacities logKBytecode logKRam = some placement) :
    match placement.integer with
    | none => (∑ i, capacities i) = 0
    | some layout => (∑ i, capacities i) ≤ 2 ^ logT ∧ LiveLayout capacities layout := by
  simp only [selectPlacement, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at h
  obtain ⟨retained, head, h⟩ := h
  split at h
  · rename_i empty
    obtain ⟨_, _, place⟩ := List.mem_filterMap.mp (firstChoice head)
    rw [← Option.some.inj h, candidateLayout place]
    exact empty
  · obtain ⟨_, fits, h⟩ := Option.bind_eq_some_iff.mp h
    have total : (∑ op, capacities op) ≤ 2 ^ logT := by
      by_contra over
      simp [guard, over] at fits
    obtain ⟨interleaved, hi, h⟩ := Option.bind_eq_some_iff.mp h
    have valid := integerTrial hi
    split at h
    case' isTrue =>
      obtain ⟨separate, hs, h⟩ := Option.bind_eq_some_iff.mp h
      have selected : ∃ l, (if separate.placement.logSheets ≤ interleaved.placement.logSheets
          then separate else interleaved).placement.integer = some l ∧
            LiveLayout capacities l := by
        split
        · exact integerTrial hs
        · exact valid
      clear valid
      rename' selected => valid
      generalize (if separate.placement.logSheets ≤ interleaved.placement.logSheets
          then separate else interleaved) = chosen at valid h
    all_goals
      obtain ⟨layout, hl, ok⟩ := valid
      rw [Option.bind_some, hl] at h
      dsimp only at h
      split at h
      · rename_i trial ht
        split at h
        · rw [← Option.some.inj h, candidateLayout ht]
          exact ⟨total, paddedLayout ok⟩
        · rw [← Option.some.inj h, hl]; exact ⟨total, ok⟩
      · rw [← Option.some.inj h, hl]; exact ⟨total, ok⟩

/-- The selected placement of a header serves its declared M capacities. -/
theorem selectedIntegerLayout {configuration : Configuration} {logT : ℕ}
    {header : Header configuration logT} {logKBytecode : ℕ} {placement : Placement}
    (h : selectedPlacement header logKBytecode = some placement) :
    match placement.integer with
    | none => (∑ i, header.integerCapacity i) = 0
    | some layout => (∑ i, header.integerCapacity i) ≤ 2 ^ logT ∧
        LiveLayout header.integerCapacity layout :=
  selectLayout h

/-- The selected placement reserves exactly the header's declared M capacities.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
theorem selectedCapacity {configuration : Configuration} {logT : ℕ}
    {header : Header configuration logT} {logKBytecode : ℕ} {placement : Placement}
    (h : selectedPlacement header logKBytecode = some placement) :
    placement.integerCapacity = header.integerCapacity := by
  have chosen := selectedIntegerLayout h
  funext i
  cases hi : placement.integer with
  | none =>
    rw [hi] at chosen
    have zero := (Finset.sum_eq_zero_iff.mp chosen) i (Finset.mem_univ _)
    simp [Placement.integerCapacity, hi, zero]
  | some layout =>
    rw [hi] at chosen
    obtain ⟨_, _, _, _, cover⟩ := chosen
    simp [Placement.integerCapacity, hi, cover.capacities, adviceLayout]

/-- The physical M ranks hold the declared M reservation. Padding can make them larger. -/
theorem selectedRanks {configuration : Configuration} {logT : ℕ}
    {header : Header configuration logT} {logKBytecode : ℕ} {placement : Placement}
    (h : selectedPlacement header logKBytecode = some placement) {layout : IntegerPlacement}
    (hl : placement.integer = some layout) :
    ∑ i, header.integerCapacity i ≤ layout.ranks := by
  have chosen := selectedIntegerLayout h
  rw [hl] at chosen
  obtain ⟨_, _, _, cover⟩ := chosen.2
  exact cover.ranks

end BinaryJoltQed.Spec.Epoch1
