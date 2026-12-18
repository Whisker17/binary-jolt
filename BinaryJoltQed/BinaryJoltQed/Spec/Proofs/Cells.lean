import BinaryJoltQed.Spec.Proofs.Blocks
import BinaryJoltQed.Spec.Proofs.PublicRows

/-!
# Reading named cells from disjoint rectangles

Disjoint rectangles give each named cell a unique location, and writing the records
preserves the native prefix.
-/

namespace BinaryJoltQed.Spec

open Protocol Rv64i
open Constraints.Run (MRecord)

variable {shape : Shape}

/-- Cells ordered by the segments that admission allocates. -/
def blocks (inst : Instance shape) : List (List RecordCell) :=
  (StraddleFamily.all.flatMap fun family =>
    straddleCells shape.logT shape.logKRam.toNat (inst.header.familySlots family) family) ++
  shape.placement.integer.toList.flatMap fun layout =>
    integerCells shape.logT layout (inst.integerRanks.map Prod.fst)

/-- The checked layout, specialized to the dimensions in the shape. -/
theorem shapeLayout (inst : Instance shape) :
    PlacementAdmitted shape.registration inst.header shape.logKBytecode shape.placement := by
  have h := inst.admitted.placementValid
  have bytecode : inst.admitted.base.logKBytecode = shape.logKBytecode :=
    (congrArg (fun s => s.program.logKBytecode) (baseFields inst).1).trans inst.bytecodeExponent
  rwa [(acceptedFields inst).1, (acceptedFields inst).2.1, bytecode] at h

/-- The native columns in the placement use the actual admitted widths. -/
theorem nativeWidth (inst : Instance shape) :
    Instance.nativeColumns shape = Layout.usedColumns inst.admitted.widths := by
  have bytecode : inst.admitted.base.logKBytecode = shape.logKBytecode :=
    (congrArg (fun s => s.program.logKBytecode) (baseFields inst).1).trans inst.bytecodeExponent
  unfold Admitted.widths
  rw [(acceptedFields inst).1, (acceptedFields inst).2.1, bytecode]
  rfl

/-- A coordinate belongs to the half-open product of the rectangle's two intervals. -/
private def Contains (r : Rect) (p : ℕ × ℕ) : Prop :=
  r.column ≤ p.1 ∧ p.1 < r.column + 2 ^ r.logColumns ∧
    r.row ≤ p.2 ∧ p.2 < r.row + 2 ^ r.logRows

/-- Column and row together retain the entire index. -/
private theorem coordinateInj (r : Rect) : Function.Injective r.coordinate := by
  intro i j h
  simp only [Rect.coordinate, Prod.mk.injEq, Nat.add_left_cancel_iff] at h
  have hi := Nat.mod_add_div i (2 ^ r.logColumns)
  rw [h.1, h.2, Nat.mod_add_div] at hi
  exact hi.symm

/-- The area bound places a cell inside the rectangle. -/
private theorem coordinateInside (r : Rect) (i : ℕ) (h : i < 2 ^ r.logCells) :
    Contains r (r.coordinate i) := by
  rw [Rect.logCells, pow_add, mul_comm] at h
  have m := Nat.mod_lt i (Nat.two_pow_pos r.logColumns)
  have d := (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos r.logColumns)).mpr h
  simp only [Contains, Rect.coordinate, Nat.le_add_right, Nat.add_lt_add_iff_left, m, d, and_self]

/-- Each paired segment fits its rectangle and every block occurs in the pairing. -/
private theorem pairedBlocks {rs : List Rect} {bs : List (List RecordCell)}
    (fits : FitsBlocks bs (rs.map Rect.logCells)) :
    (rs.zip bs).map Prod.snd = bs ∧ (rs.zip bs).map Prod.fst = rs ∧
      ∀ pair ∈ rs.zip bs, pair.2.length ≤ 2 ^ pair.1.logCells := by
  induction rs generalizing bs with
  | nil => cases fits; simp
  | cons r rs ih =>
    cases fits with
    | cons len tail =>
      obtain ⟨h₁, h₂, h₃⟩ := ih tail
      simp only [List.zip_cons_cons, List.map_cons, h₁, h₂, List.forall_mem_cons]
      exact ⟨trivial, trivial, len, h₃⟩

/-- Two list members coincide or are related in one of the two orders. -/
private theorem pairedOrEqual {α : Type} {R : α → α → Prop} {l : List α}
    (h : l.Pairwise R) {x y : α} (hx : x ∈ l) (hy : y ∈ l) :
    x = y ∨ R x y ∨ R y x := by
  induction h with
  | nil => contradiction
  | cons head _ ih =>
    rcases List.mem_cons.mp hx with rfl | hx' <;> rcases List.mem_cons.mp hy with rfl | hy'
    · exact Or.inl rfl
    · exact Or.inr (Or.inl (head _ hy'))
    · exact Or.inr (Or.inr (head _ hx'))
    · exact ih hx' hy'

/-- Every coordinate identifies just one cell, and it lies outside the native columns. -/
private theorem location (inst : Instance shape)
    (fits : FitsBlocks (blocks inst) (shape.placement.rects.map Rect.logCells))
    {p : ℕ × ℕ} {cell : RecordCell} (mem : (p, cell) ∈ inst.recordCells) :
    p.1 < 256 ∧ p.2 < 2 ^ shape.placement.logSheets * 2 ^ shape.logT ∧
    (Instance.nativeColumns shape ≤ p.1 ∨ 2 ^ shape.logT ≤ p.2) ∧
    ∀ other, (p, other) ∈ inst.recordCells → cell = other := by
  let pairs := shape.placement.rects.zip (blocks inst)
  obtain ⟨_, rects, bound⟩ := pairedBlocks fits
  have checks := (shapeLayout inst).2.2.2.2
  have disj : pairs.Pairwise (fun x y => x.1.Disjoint y.1) :=
    List.pairwise_map.mp (rects.symm ▸ checks.2)
  have unpack {c : RecordCell} (hc : (p, c) ∈ inst.recordCells) :
      ∃ pair ∈ pairs, ∃ i, pair.2[i]? = some c ∧ pair.1.coordinate i = p ∧ Contains pair.1 p := by
    obtain ⟨pair, hp, hin⟩ := List.mem_flatMap.mp hc
    obtain ⟨⟨c', i⟩, hi, eq⟩ := List.mem_map.mp hin
    change (pair.1.coordinate i, c') = (p, c) at eq
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj eq
    have get := List.mem_zipIdx_iff_getElem?.mp hi
    exact ⟨pair, hp, i, get, rfl, coordinateInside _ _
      ((List.getElem?_eq_some_iff.mp get).choose.trans_le (bound pair hp))⟩
  obtain ⟨x, hx, i, hi, eq, inside⟩ := unpack mem
  have rect : x.1 ∈ shape.placement.rects := rects ▸ List.mem_map_of_mem hx
  obtain ⟨⟨_, _, _, columns, rows⟩, spare⟩ := checks.1 x.1 rect
  rw [pow_add, mul_comm] at rows
  refine ⟨inside.2.1.trans_le columns, inside.2.2.2.trans_le rows,
    spare.imp (fun h => h.trans inside.1) (fun h => h.trans inside.2.2.1), ?_⟩
  intro other ho
  obtain ⟨y, hy, j, hj, eq', inside'⟩ := unpack ho
  rcases pairedOrEqual disj hx hy with rfl | sep | sep
  · obtain rfl := coordinateInj _ (eq.trans eq'.symm)
    exact Option.some.inj (hi.symm.trans hj)
  all_goals unfold Rect.Disjoint at sep; unfold Contains at inside inside'; omega

/-- An allocated name has an address, independent of the order of its rectangle. -/
private theorem hasLocation (inst : Instance shape)
    (fits : FitsBlocks (blocks inst) (shape.placement.rects.map Rect.logCells))
    {cell : RecordCell} (mem : cell ∈ (blocks inst).flatten) :
    ∃ p, (p, cell) ∈ inst.recordCells := by
  obtain ⟨bs, hbs, hc⟩ := List.mem_flatten.mp mem
  rw [← (pairedBlocks fits).1] at hbs
  obtain ⟨pair, hp, rfl⟩ := List.mem_map.mp hbs
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hc
  exact ⟨pair.1.coordinate i, List.mem_flatMap.mpr
    ⟨pair, hp, List.mem_map.mpr ⟨(cell, i), List.mem_zipIdx_iff_getElem?.mpr hi, rfl⟩⟩⟩

/-- A read at any allocated name recovers precisely the bit written there. -/
theorem readPlaced (inst : Instance shape)
    (fits : FitsBlocks (blocks inst) (shape.placement.segments inst.header))
    (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (cell : RecordCell) (mem : cell ∈ (blocks inst).flatten) :
    inst.readRecord (inst.placeRecords table straddle integer) cell =
      inst.recordBit straddle integer cell := by
  rw [← (shapeLayout inst).2.2.2.1] at fits
  obtain ⟨addr, ha⟩ := hasLocation inst fits mem
  obtain ⟨⟨⟨col, row⟩, c⟩, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := inst.recordCells) (p := fun entry => entry.2 == cell)).mpr ⟨(addr, cell), ha, by simp⟩)
  have hc : c = cell := by simpa using List.find?_some found
  subst c
  have hit := List.mem_of_find?_eq_some found
  obtain ⟨hc, hr, free, unique⟩ := location inst fits hit
  let T := 2 ^ shape.logT
  have pos : 0 < T := Nat.two_pow_pos _
  have hs : row / T < 2 ^ shape.placement.logSheets := (Nat.div_lt_iff_lt_mul pos).mpr hr
  have hm := Nat.mod_lt row pos
  have spare : ¬(row / T = 0 ∧ col < Instance.nativeColumns shape) := by
    change Instance.nativeColumns shape ≤ col ∨ T ≤ row at free
    rw [Nat.div_eq_zero_iff_lt pos]
    omega
  have recover : row / T * T + row % T = row := Nat.div_add_mod' row T
  obtain ⟨⟨p, other⟩, entry⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := inst.recordCells) (p := fun e => e.1 == (col, row))).mpr ⟨((col, row), cell), hit, by simp⟩)
  have hp : p = (col, row) := by simpa using List.find?_some entry
  subst p
  obtain rfl := unique _ (List.mem_of_find?_eq_some entry)
  dsimp only [T] at hs hm spare recover
  unfold Instance.readRecord
  rw [found]
  simp only [dite_eq_left (And.intro hs (And.intro hm hc)), Instance.placeRecords,
    ite_eq_right spare, recover, entry, Option.any_some]

/-- A fold uses its update function only at members of the input list. -/
private theorem foldAgree {α β : Type} (l : List α) (z : β) {f g : β → α → β}
    (same : ∀ b x, x ∈ l → f b x = g b x) : l.foldl f z = l.foldl g z := by
  induction l generalizing z with
  | nil => rfl
  | cons a l ih =>
    rw [List.foldl_cons, List.foldl_cons, same z a List.mem_cons_self]
    exact ih _ (fun b x hx => same b x (List.mem_cons_of_mem a hx))

/-- The position chunks and all three flags lie in the unchanged native prefix. -/
theorem tracePlaced (inst : Instance shape)
    (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord) (cycle : ℕ) (advice : Word) :
    traceFields inst.admitted.widths (inst.placeRecords table straddle integer
      ⟨0, Nat.two_pow_pos _⟩) cycle advice =
    traceFields inst.admitted.widths table cycle advice := by
  unfold traceFields
  split
  · rename_i h
    let j : Fin (2 ^ shape.logT) := ⟨_, h⟩
    let placed := inst.placeRecords table straddle integer ⟨0, Nat.two_pow_pos _⟩ j
    have read (i : ℕ) (hi : i < Layout.fixedColumns) :
        Layout.readColumn placed i = Layout.readColumn (table j) i := by
      have used : i < Instance.nativeColumns shape := hi.trans_le (Layout.le_startAt _ _ _)
      unfold Layout.readColumn
      split
      · exact ite_eq_left ⟨rfl, used⟩
      · rfl
    have digit (s : ℕ) (hs : s + Layout.indicators 3 ≤ Layout.fixedColumns) :
        Layout.digit placed s 3 = Layout.digit (table j) s 3 := by
      have bit (i : ℕ) : Layout.digitBit placed s 3 i = Layout.digitBit (table j) s 3 i := by
        unfold Layout.digitBit
        apply foldAgree
        intro acc k hk
        rw [read _ (by have := List.mem_range.mp hk; omega)]
      simp only [Layout.digit, bit]
    have lo := digit (Layout.posChunkStart 0) (by decide)
    have hi := digit (Layout.posChunkStart 1) (by decide)
    dsimp only [placed, j] at lo hi read
    simp only [laneParts, Layout.indexOf, lo, hi, read Layout.shouldBranchColumn (by decide),
      read Layout.jalrLowBitColumn (by decide), read Layout.keysDifferColumn (by decide)]
  · rfl

end BinaryJoltQed.Spec
