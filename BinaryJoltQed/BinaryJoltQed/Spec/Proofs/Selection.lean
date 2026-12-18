import BinaryJoltQed.Spec.Proofs.Cells
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# Integer placement choices

Every successful trial retains the selected advice format and a nonempty digit list.
The final padding trial can only increase the number of ranks.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier

variable {cfg : Configuration} {t : ℕ} {header : Header cfg t}

/-- A successful placement attempt leaves the integer layout unchanged. -/
private theorem candidateLayout {choice : AddressChoice} {integer : Option IntegerPlacement}
    {c : Candidate} (h : placeCandidate header choice integer = some c) :
    c.placement.integer = integer := by
  rcases choice with ⟨key, b, r⟩
  simp only [placeCandidate, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at h
  obtain ⟨_, _, h⟩ := h
  cases h
  rfl

/-- A sorted list's first element is still an element of the original list. -/
private theorem firstChoice {l : List Candidate} {c : Candidate}
    (h : (l.mergeSort Candidate.before).head? = some c) : c ∈ l := by
  exact List.mem_mergeSort.mp (List.mem_of_mem_head? h)

/-- All members of the baseline suffix use positive chunk counts. -/
private theorem baselinePositive {used : ℕ} {area : ℕ → ℕ} {xs : List ℕ}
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

/-- Upgrading the pointer chooses either the original count or one from the suffix. -/
private theorem upgradedPositive (rows : ℕ) (sheets : ℕ → ℕ) (start : ℕ) (xs : List ℕ)
    (pos : ∀ x ∈ start :: xs, 0 < x) : 0 < upgradePointer t rows sheets start xs := by
  induction xs generalizing start with
  | nil => exact pos _ List.mem_cons_self
  | cons x xs ih =>
    rw [upgradePointer]
    split
    · exact ih _ (fun y hy => pos y (List.mem_cons_of_mem _ hy))
    · exact pos _ List.mem_cons_self

/-- Padding changes only the number of available ranks. -/
structure Covers (base layout : IntegerPlacement) : Prop where
  ranks : base.ranks ≤ layout.ranks
  width : layout.adviceWidth = base.adviceWidth
  pointer : layout.pointerChunks = base.pointerChunks
  upper : layout.upper = base.upper
  packed : layout.inWord = base.inWord
  capacities : layout.capacities = base.capacities

/-- An unpadded layout has exactly the required ranks. -/
private theorem coversSelf (base : IntegerPlacement) : Covers base base :=
  ⟨le_rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- The conditions on a layout selected for reserved capacities, used by the encoder and
decoder. -/
def LiveLayout (capacities : Fin mClassCount → ℕ) (layout : IntegerPlacement) : Prop :=
  ∃ interleave chunks, 0 < chunks ∧ Covers (adviceLayout capacities interleave chunks) layout

variable {capacities : Fin mClassCount → ℕ}

/-- A selected nonempty candidate uses the advice layout at an allowed pointer width. -/
private theorem integerTrial {addresses : List AddressChoice} {interleave : Bool} {c : Candidate}
    (h : selectInteger header capacities addresses interleave = some c) :
    ∃ layout, c.placement.integer = some layout ∧ LiveLayout capacities layout := by
  simp only [selectInteger, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨_, _, xs, base, h⟩ := h
  cases xs with
  | nil => contradiction
  | cons start upgrades =>
    dsimp only at h
    have head := h
    obtain ⟨choice, _, place⟩ := List.mem_filterMap.mp (firstChoice head)
    simp only [Option.bind_eq_some_iff] at place
    obtain ⟨_, _, place⟩ := place
    exact ⟨_, candidateLayout place, interleave, _,
      upgradedPositive _ _ _ _ (baselinePositive base), coversSelf _⟩

/-- Rounding up the rank count preserves every other field and cannot truncate a rank. -/
private theorem paddedLayout {layout : IntegerPlacement} (ok : LiveLayout capacities layout) :
    LiveLayout capacities { layout with ranks := 2 ^ Nat.clog 2 layout.ranks } := by
  obtain ⟨interleave, chunks, pos, h⟩ := ok
  exact ⟨interleave, chunks, pos, h.ranks.trans (Nat.le_pow_clog (by decide) _),
    h.width, h.pointer, h.upper, h.packed, h.capacities⟩

/-- A selected placement with M records reserves the header capacities, which fit the trace,
and uses their advice layout. A placement without M records belongs to a header without M
capacity. -/
theorem selectedIntegerLayout {b : ℕ} {placement : Placement}
    (h : selectedPlacement header b = some placement) :
    match placement.integer with
    | none => (∑ op, header.integerCapacity op) = 0
    | some layout => (∑ op, header.integerCapacity op) ≤ 2 ^ t ∧
        LiveLayout header.integerCapacity layout := by
  simp only [selectedPlacement, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at h
  obtain ⟨retained, head, h⟩ := h
  split at h
  · rename_i empty
    obtain ⟨_, _, place⟩ := List.mem_filterMap.mp (firstChoice head)
    rw [← Option.some.inj h, candidateLayout place]
    exact empty
  · obtain ⟨_, fits, h⟩ := Option.bind_eq_some_iff.mp h
    have total : (∑ op, header.integerCapacity op) ≤ 2 ^ t := by
      by_contra over
      simp [guard, over] at fits
    obtain ⟨interleaved, hi, h⟩ := Option.bind_eq_some_iff.mp h
    have valid := integerTrial hi
    split at h
    case' isTrue =>
      obtain ⟨separate, hs, h⟩ := Option.bind_eq_some_iff.mp h
      have selected : ∃ l, (if separate.placement.logSheets ≤ interleaved.placement.logSheets
          then separate else interleaved).placement.integer = some l ∧
            LiveLayout header.integerCapacity l := by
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

/-- A selected placement reserves exactly the header capacities.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
theorem selectedCapacity {b : ℕ} {placement : Placement}
    (h : selectedPlacement header b = some placement) :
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

/-- The record entries of an admitted header are valid.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
theorem headerEntries {shape : Shape} (inst : Instance shape) : inst.header.records.valid = true := by
  have admitted := inst.admitted.recordsValid
  rw [(acceptedFields inst).1] at admitted
  simp only [recordsAdmitted, Bool.and_eq_true] at admitted
  exact admitted.1.1.1

/-- The placement reserves the header capacities. -/
theorem placementCapacity {shape : Shape} (inst : Instance shape) :
    shape.placement.integerCapacity = inst.header.integerCapacity :=
  selectedCapacity (shapeLayout inst).1

/-- Each live header count fits the capacity the placement reserves for its class. -/
theorem capacityBound {shape : Shape} (inst : Instance shape) (mClass : Fin mClassCount) :
    inst.header.integerCount mClass ≤ shape.placement.integerCapacity mClass := by
  rw [placementCapacity inst]
  exact headerLive _ (headerEntries inst) mClass

/-- A header without M capacity leaves the placement without reserved M records. A header may
reserve M capacity with no live M record. -/
theorem capacityEmpty {shape : Shape} (inst : Instance shape)
    (empty : (∑ op, inst.header.integerCapacity op) = 0) :
    (∑ op, shape.placement.integerCapacity op) = 0 := by
  rw [placementCapacity inst]
  exact empty

/-- A header with positive M capacity has a nonzero reservation. -/
theorem capacityReserved {shape : Shape} (inst : Instance shape)
    (active : (∑ op, inst.header.integerCapacity op) ≠ 0) :
    (∑ op, shape.placement.integerCapacity op) ≠ 0 := by
  rw [placementCapacity inst]
  exact active

/-- The reserved capacities fit in the trace.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::rv64m` -/
theorem capacityFits {shape : Shape} (inst : Instance shape) :
    (∑ op, shape.placement.integerCapacity op) ≤ 2 ^ shape.logT := by
  have chosen := selectedIntegerLayout (shapeLayout inst).1
  rw [placementCapacity inst]
  split at chosen
  · rw [chosen]; exact Nat.zero_le _
  · exact chosen.1

/-- Empty tables have no integer rectangles and no live M record. Every other selection
reserves the placement's capacities. -/
theorem selectedLayout {shape : Shape} (inst : Instance shape) :
    match shape.placement.integer with
    | none => (∑ op, inst.header.integerCount op) = 0
    | some layout => LiveLayout shape.placement.integerCapacity layout := by
  have chosen := selectedIntegerLayout (shapeLayout inst).1
  rw [placementCapacity inst]
  split
  · rename_i none
    rw [none] at chosen
    exact Nat.eq_zero_of_le_zero
      ((Finset.sum_le_sum fun i _ => headerLive _ (headerEntries inst) i).trans chosen.le)
  · rename_i some
    rw [some] at chosen
    exact chosen.2

end BinaryJoltQed.Spec
