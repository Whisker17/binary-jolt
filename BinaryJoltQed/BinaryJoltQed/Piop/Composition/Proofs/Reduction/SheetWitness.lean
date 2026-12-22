import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistrationPlaced
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Piop.Openings.Proofs.SheetFold
import BinaryJoltQed.Piop.Ports.Proofs.Run.NativeReader
import BinaryJoltQed.Spec.Proofs.Header.Decoded
import BinaryJoltQed.Spec.Proofs.Instance.Admission
import BinaryJoltQed.Spec.Proofs.Segments.Epoch1

/-!
# The first oracle at an admitted epoch-1 index

The public instance fixes the frame and the native reader before the oracle message.
Rows put cycles below sheets. The cycle reduction instead puts the sheet above
the eight column bits. Both indexings read the same Boolean array, even at an
inactive allocated rank. No value is prescribed for such a cell.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Original

open Interactive Interaction Protocol Verifier Verifier.Transcript
open BinaryJoltQed.Spec.Epoch1 (Shape Instance PlacedHeader RecordCell recordExponents)
open Constraints.Run.Epoch1 (nativeReaderOfBase)
open private named_iff location from BinaryJoltQed.Spec.Proofs.Cells.Epoch1

variable {s : Shape} (i : Instance s)

include i in
private theorem zero_capacity (kind : Full.FamilyKind)
    (enabled : kind.enabled s.configuration = s.configuration.zicclsm)
    (slot : s.configuration.zicclsm = true →
      UInt8.ofNat (Full.sizeByte (Full.Epoch1.familyCapacity s.records kind)) ∈
        (recordExponents s.configuration s.records).expanded)
    (empty : (recordExponents s.configuration s.records).expanded.any (· != 0) = false) :
    Full.Epoch1.familyCapacity s.records kind = 0 := by
  by_cases onFlag : s.configuration.zicclsm = true
  · by_contra positive
    have cap := (Full.Epoch1.familyCapacity_le_of_admitted i.records i.domain.capacities kind).2
    have small : Nat.clog 2 (Full.Epoch1.familyCapacity s.records kind) ≤ s.logT :=
      Nat.clog_le_of_le_pow cap
    have top : s.logT ≤ 31 := i.dimensions.hTrace.2
    have nonzero : UInt8.ofNat (Full.sizeByte
        (Full.Epoch1.familyCapacity s.records kind)) ≠ 0 := by
      rw [Full.sizeByte_eq_clog, ite_eq_right positive]
      intro eq
      have bad := congrArg UInt8.toNat eq
      rw [UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)] at bad
      change _ + 1 = 0 at bad
      omega
    exact (Bool.eq_false_iff.mp empty) (List.any_eq_true.mpr
      ⟨_, slot onFlag, bne_iff_ne.mpr nonzero⟩)
  · have all := Full.Epoch1.enabled_of_admitted i.domain.capacities
    have none : s.records.filter (·.type.family == kind) = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro entry h
      obtain ⟨mem, family⟩ := List.mem_filter.mp h
      have active : entry.type.family.enabled s.configuration = true :=
        List.all_eq_true.mp all _ mem
      rw [eq_of_beq family, enabled] at active
      exact onFlag active
    simp [Full.Epoch1.familyCapacity, none]

private theorem allocate_empty {t used : ℕ} {result : ℕ × List Spec.Rect}
    (success : Spec.allocate t used [] (fun _ => false) = some result) :
    result = (0, []) := by
  by_cases fits : t ≤ Spec.maxLogRows ∧ used ≤ Layout.width
  · simp [Spec.allocate, fits, guard] at success
    exact success.symm
  · simp [Spec.allocate, fits, guard] at success

include i in
private theorem no_growth
    (empty : (recordExponents s.configuration s.records).expanded.any (· != 0) = false)
    (absent : s.placement.integer = none) : s.placement.logSheets = 0 := by
  obtain ⟨_, _, _, _, load, store⟩ :=
    Spec.Epoch1.recordExponents_toOption s.configuration s.records
  have lo := zero_capacity i .straddleLoad rfl (fun onFlag => by
    unfold FamilyExponents.expanded
    apply List.mem_append.mpr
    left
    apply List.mem_append.mpr
    right
    rw [load, ite_eq_left onFlag]
    exact List.mem_cons_self) empty
  have st := zero_capacity i .straddleStore rfl (fun onFlag => by
    unfold FamilyExponents.expanded
    apply List.mem_append.mpr
    right
    rw [store, ite_eq_left onFlag]
    exact List.mem_cons_self) empty
  have prefixFree : i.header.prefix.segments = [] := by
    have l := Spec.Epoch1.straddlePrefix_of_zero i.header .load lo
    have r := Spec.Epoch1.straddlePrefix_of_zero i.header .store st
    simp [Spec.Epoch1.Header.prefix, Spec.StraddleFamily.all, l, r]
  have zero := i.placed.integer_none_iff.mp absent
  rw [i.placed.reservation] at zero
  change (∑ op, i.header.integerCapacity op) = 0 at zero
  have chosen := i.placement.1
  change Spec.Epoch1.selectedPlacement i.header s.logKBytecode = some s.placement at chosen
  simp only [Spec.Epoch1.selectedPlacement, Spec.Epoch1.selectPlacement,
    Option.bind_eq_bind, Option.bind_eq_some_iff, pure, zero, ↓reduceIte, Option.some.injEq] at chosen
  obtain ⟨candidate, head, eq⟩ := chosen
  obtain ⟨⟨key, b, r⟩, _, place⟩ := List.mem_filterMap.mp
    (List.mem_mergeSort.mp (List.mem_of_mem_head? head))
  have segments : (Spec.Placement.mk b r 0 none []).prefixedSegments s.logT
      i.header.prefix.segments = [] := by
    simp [Spec.Placement.prefixedSegments, prefixFree]
  simp only [Spec.Epoch1.placeCandidate, segments, Option.bind_eq_bind, Option.bind_eq_some_iff,
    pure] at place
  obtain ⟨result, alloc, place⟩ := place
  rw [allocate_empty alloc] at place
  cases place
  rw [← eq]
  rfl

/-- The admitted row exponent in both geometry branches. Xbigint is out of scope.
The nonzero size bytes test reservations, including reservations with no live rows.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry`,
`crates/binary-jolt-verifier/src/statement.rs::check_row_exponent` -/
theorem sheet_geometry :
    s.configuration.xbigint = false ∧
    Full.maskContains s.registration.sizes.committedRowBits i.dimensions.logCommittedRows = true ∧
    1 ≤ i.dimensions.logCommittedRows ∧ i.dimensions.logCommittedRows ≤ 32 ∧
    i.dimensions.logCommittedRows =
      if (recordExponents s.configuration s.records).expanded.any (· != 0) ||
          s.placement.integer.isSome then
        s.logT + s.placement.logSheets
      else s.logT + s.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat := by
  have scope := i.scope
  simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
  refine ⟨scope.2, i.domain.committed, le_trans i.dimensions.hTrace.1 (Nat.le_add_right _ _),
    i.dimensions.hRows, ?_⟩
  split
  · rfl
  · rename_i off
    obtain ⟨empty, noInteger⟩ := Bool.or_eq_false_iff.mp (Bool.eq_false_iff.mpr off)
    have absent : s.placement.integer = none := by
      cases h : s.placement.integer with
      | none => rfl
      | some layout => rw [h] at noInteger; contradiction
    have native : s.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat = 0 := by
      apply Nat.eq_zero_of_le_zero
      apply Nat.clog_le_of_le_pow
      have fits : Layout.Admissible (s.placement.widths s.logKBytecode s.logKRam.toNat) :=
        i.placement.2.1.2.1
      unfold Layout.Admissible Layout.width at fits
      omega
    change s.logT + s.placement.logSheets = _
    rw [no_growth i empty absent, native]

/-- The oracle message itself supplies the data component used by the next stage.
This is evaluation at an arbitrary message, with no assumption about a prover. -/
theorem first_sheet_message (d : OracleBundle.empty.Data) (data : s.Sheets) :
    (Choreo.attachWitness (In := .empty) (witnessInterface i.frame) i).eval d ⟨data, ⟨⟩⟩ =
      ([], i, d, data) := rfl

private theorem flat_cell (f : PlacedHeader) (data : f.Sheets)
    (sheet : Fin (2 ^ f.placement.logSheets)) (cycle : Fin (2 ^ f.logT)) (col : Fin 256) :
    cell f data cycle.val (sheet.val * 256 + col.val) = data sheet cycle col := by
  unfold cell
  have div : (sheet.val * 256 + col.val) / 256 = sheet.val := by omega
  congr 1 <;> apply Fin.ext
  · change (sheet.val * 256 + col.val) / 256 % _ = _
    rw [div, Nat.mod_eq_of_lt sheet.isLt]
  · exact Nat.mod_eq_of_lt cycle.isLt
  · change (sheet.val * 256 + col.val) % 256 = _
    omega

/-- Low column, then cycle, then sheet in the physical bit array. The same
sheet number is the high part of the reduction's column index.
`crates/binary-jolt-verifier/src/commitment.rs::BitsGeometry` -/
theorem sheet_indices (data : s.Sheets) (sheet : Fin (2 ^ s.placement.logSheets))
    (cycle : Fin (2 ^ s.logT)) (col : Fin (2 ^ 8)) :
    let row : Fin (2 ^ i.dimensions.logCommittedRows) := Tables.concat cycle sheet
    row.val = sheet.val * 2 ^ s.logT + cycle.val ∧
    (Tables.concat col row).val = row.val * 256 + col.val ∧
    (Tables.concat col sheet).val = sheet.val * 256 + col.val ∧
    cell i.frame data cycle.val (Tables.concat col sheet).val = data sheet cycle col := by
  intro row
  have flat : (Tables.concat col sheet).val = sheet.val * 256 + col.val := by
    change col.val + 256 * sheet.val = _
    omega
  refine ⟨?_, ?_, flat, ?_⟩
  · change cycle.val + 2 ^ s.logT * sheet.val = _
    rw [Nat.mul_comm, Nat.add_comm]
  · change col.val + 256 * row.val = _
    omega
  · rw [flat]
    exact flat_cell i.frame data sheet cycle col

private theorem query_parts (f : PlacedHeader) {t : ℕ} (ht : f.logT = t)
    (cycle : Fin t → F128) (sheet : Fin f.placement.logSheets → F128) (col : Fin 8 → F128) :
    columnQuery f (Fin.append col sheet) cycle = (col, cycle ∘ Fin.cast ht, sheet) := by
  subst t
  refine Prod.ext (funext fun j => ?_) (Prod.ext (funext fun j => ?_) (funext fun j => ?_))
  · simp only [columnQuery, EvalContext.slice, EvalContext.coord, zero_add,
      dite_eq_left (show j.val < 8 + f.placement.logSheets by omega)]
    exact Fin.append_left _ _ j
  · simp [columnQuery, EvalContext.slice, EvalContext.coord, j.isLt]
  · simp only [columnQuery, EvalContext.slice, EvalContext.coord,
      dite_eq_left (show 8 + j.val < 8 + f.placement.logSheets by omega)]
    exact Fin.append_right _ _ j

private theorem physical_query (f : PlacedHeader) (a : Admitted) (ht : f.logT = a.logT)
    (data : f.Sheets) (cycle : Fin a.logT → F128)
    (π : Fin f.placement.logSheets → F128) (col : Fin 8 → F128) :
    EvalContext.mleAt col (Openings.SheetFold.rowValues (table f a) data
      (Fin.append cycle (π ∘ Fin.rev))) =
      (witnessInterface f).answer data (col, cycle ∘ Fin.cast ht, π ∘ Fin.rev) := by
  refine Eq.trans (Openings.SheetFold.row_eval (agrees f a ht) data cycle π col) ?_
  exact congrArg (fun q : (witnessInterface f).Query =>
    show F128 from (witnessInterface f).answer data q) (query_parts f ht cycle (π ∘ Fin.rev) col)

/-- A named cell has a fixed address selected by the placement's own lookup.
The address works for every payload, without a one-hot or padding premise. -/
private theorem named_address (f : PlacedHeader) (name : RecordCell)
    (mem : name ∈ f.blocks.flatten) :
    ∃ (sheet : Fin (2 ^ f.placement.logSheets)) (cycle : Fin (2 ^ f.logT)) (col : Fin 256),
      f.recordCells.find? (fun entry => entry.2 == name) =
        some ((col.val, sheet.val * 2 ^ f.logT + cycle.val), name) ∧
      ∀ data : f.Sheets, f.readRecord data name = data sheet cycle col := by
  obtain ⟨addr, ha⟩ := (named_iff f name).mp mem
  obtain ⟨⟨⟨col, row⟩, c⟩, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := f.recordCells) (p := fun entry => entry.2 == name)).mpr
      ⟨(addr, name), ha, by simp⟩)
  have same : c = name := by simpa using List.find?_some found
  subst c
  obtain ⟨hc, hr, _, _⟩ := location f (List.mem_of_find?_eq_some found)
  have pos : 0 < 2 ^ f.logT := Nat.two_pow_pos _
  have hs : row / 2 ^ f.logT < 2 ^ f.placement.logSheets := (Nat.div_lt_iff_lt_mul pos).mpr hr
  have hm := Nat.mod_lt row pos
  refine ⟨⟨_, hs⟩, ⟨_, hm⟩, ⟨_, hc⟩, ?_, fun data => ?_⟩
  · rw [found]
    exact congrArg (fun r => some ((col, r), name)) (Nat.div_add_mod' row (2 ^ f.logT)).symm
  · unfold Spec.Epoch1.PlacedHeader.readRecord
    rw [found]
    simp only [dite_eq_left (And.intro hs (And.intro hm hc))]

/-- The two real indicator blocks for either family, and all 128 store bits.
A load has no increment segment. Only the allocated ranks have addresses. -/
theorem sheet_addresses (family : Straddle.Family) (g : ℕ) (stored : g < i.frame.ranks family) :
    let atCell := fun name : RecordCell =>
      ∃ (sheet : Fin (2 ^ s.placement.logSheets)) (cycle : Fin (2 ^ s.logT)) (col : Fin 256),
        i.frame.recordCells.find? (fun entry => entry.2 == name) =
          some ((col.val, sheet.val * 2 ^ s.logT + cycle.val), name) ∧
        ∀ data : s.Sheets, i.frame.readRecord data name = data sheet cycle col
    (∀ d ∈ (Spec.pointerIndicators (Spec.straddleWidths s.logT)).flatten,
      atCell (.crossing (.cycle family g d))) ∧
    (∀ d ∈ (Spec.pointerIndicators (Spec.straddleWidths s.logKRam.toNat)).flatten,
      atCell (.crossing (.base family g d))) ∧
    (family = .store → ∀ bit : Fin 128, atCell (.crossing (.delta g bit.val))) := by
  intro atCell
  refine ⟨fun _ hd => named_address i.frame _ (i.frame.mem_cycle stored hd),
    fun _ hd => named_address i.frame _ (i.frame.mem_base stored hd), ?_⟩
  rintro rfl bit
  exact named_address i.frame _ (i.frame.mem_delta stored bit.isLt)

open CrossingRegistration

/-- The selected table, its opening and the two crossing readers share the first
message. The configured program and the placement are fixed before that message.
The value sources here specialize to its decoded pointers only at that datum.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`,
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles` -/
theorem sheet_witness :
    ∃ (a : Admitted) (n : Memory.Bytecode.NativeConfiguration a)
        (ht : i.frame.logT = a.logT) (hr : i.frame.logKRam = a.logKRam)
        (hw : i.frame.widths = a.widths),
      let p := placement i.frame a ht hr hw
      let o := oracles i.frame a ht
      let v := table i.frame a
      i.frame.shape = s ∧ i.frame.header = i.header ∧
      n.configuration = s.configuration ∧ n.rows = i.statement.program.rows ∧
      HEq n.pub i.base.pub ∧ a.finalPc = i.finalPc ∧
      a.lowestAddress = i.base.lowestAddress ∧ a.protectedWords = i.base.protectedWords ∧
      a.statement.panic = i.statement.panic ∧ a.io = i.base.io ∧
      v.logTraceSheets = 0 ∧ v.logCommittedSheets = s.placement.logSheets ∧
      a.logT + v.logCommittedSheets = i.dimensions.logCommittedRows ∧
      (access i.frame a).Agrees ∧
      ∀ data : s.Sheets,
        p.witness data = data ∧
        (∀ j k, v.cells data j k = 0 ∨ v.cells data j k = 1) ∧
        (∀ (cycle : Fin a.logT → F128) (π : Fin s.placement.logSheets → F128)
            (col : Fin 8 → F128),
          EvalContext.mleAt col (Openings.SheetFold.rowValues v data
            (Fin.append cycle (π ∘ Fin.rev))) =
            (witnessInterface i.frame).answer data (col, cycle ∘ Fin.cast ht, π ∘ Fin.rev)) ∧
        Placed.trace p data = o.trace data ∧
        (∀ j, o.trace data j = data ⟨0, Nat.two_pow_pos _⟩
          (Fin.cast (congrArg (2 ^ ·) ht.symm) j)) ∧
        Placed.rows p data =
          (i.frame.decodeTable data .load).live ++ (i.frame.decodeTable data .store).live ∧
        (∀ family, Placed.table p data family = i.frame.decodeTable data family ∧
          Straddle.ValueReads (i.frame.decodeTable data family) 0 (Placed.cycle p n data)
            (Placed.oldPair p n data family) (Placed.witness p n data family)) ∧
        (∀ g, (i.frame.decodeRow data .load g).delta = none) ∧
        ∀ (g : ℕ) (bit : Fin 128),
          let b := i.frame.readRecord data (.crossing (.delta g bit.val))
          ((i.frame.decodeRow data .store g).delta.getD 0).getLsbD bit.val = b ∧
          (Placed.witness p n data .store).committed 0 g bit.val = if b then 1 else 0 := by
  obtain ⟨a, n, time, widths, config, pub, low, protectedEq, panic, ram, _, arrays,
    _, _, _, _, _, io, _, _, final, _, _⟩ :=
    nativeReaderOfBase i.checked i.baseChecks.2.2.1 i.selectedLayout
  refine ⟨a, n, time.symm, ram.symm, widths.symm, ?_⟩
  intro p o v
  refine ⟨rfl, rfl, config, arrays, pub, final, low, protectedEq, panic, io, rfl, rfl,
    congrArg (· + s.placement.logSheets) time, agrees i.frame a time.symm, ?_⟩
  intro data
  have same : p.witness data = data := witness_eq i.frame a time.symm ram.symm widths.symm data
  have each (family : Straddle.Family) :
      Placed.table p data family = i.frame.decodeTable data family :=
    congrArg (fun w => i.frame.decodeTable w family) same
  refine ⟨same, binary i.frame a data, physical_query i.frame a time.symm data, ?_,
    fun _ => rfl, ?_, ?_, fun _ => rfl, ?_⟩
  · funext j col
    exact congrArg (fun w : i.frame.Sheets => w ⟨0, Nat.two_pow_pos _⟩
      (Fin.cast (congrArg (2 ^ ·) time) j) col) same
  · unfold Placed.rows
    rw [each .load, each .store]
  · intro family
    refine ⟨each family, ?_⟩
    rw [← each family]
    exact Placed.reads p n data family
  · intro g bit b
    constructor
    · change (BitVec.ofFnLE fun k : Fin 128 =>
        i.frame.readRecord data (.crossing (.delta g k.val))).getLsbD bit.val =
          i.frame.readRecord data (.crossing (.delta g bit.val))
      simp only [BitVec.getLsbD_ofFnLE, dite_eq_left bit.isLt]
    · exact congrArg (fun w : i.frame.Sheets =>
        if i.frame.readRecord w (.crossing (.delta g bit.val)) then (1 : F128) else 0) same

end BinaryJoltQed.Piop.Composition.Epoch1.Original
