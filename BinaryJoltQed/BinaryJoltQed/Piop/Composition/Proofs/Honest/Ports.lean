import BinaryJoltQed.Piop.Composition.Proofs.Honest.Comparison
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Rows
import BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Writes

/-!
# Honest port tables and memory reads

Store slots follow the writer's order. The memory scan sums the same records in the
decoder's order, ignoring the unused source of each load.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Spec Memory Reduce.Ports
open private family_geometry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle} {geometry : PortGeometry}
  {native : Bytecode.NativeConfiguration admitted}
  {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- Discarding a load's source leaves the filtered store list unchanged. -/
private theorem committed_stores (records : List Rv64i.StraddleRecord) :
    ((records.map Rv64i.StraddleRecord.committed).filter fun r => r.kind.isStore) =
      records.filter fun r => r.kind.isStore := by
  induction records with
  | nil => rfl
  | cons r rest ih =>
    cases h : r.kind.isStore <;> simp [Rv64i.StraddleRecord.committed, h, ih]

/-- When the store family is absent, its header reserves no slots. -/
private theorem absent_stores (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (absent : geometry.occupied .store = false) : inst.header.familySlots .store = 0 := by
  subst geometry
  unfold PortGeometry.ofAdmitted at absent
  rw [(acceptedFields inst).1] at absent
  change (inst.header.familySlots .store != 0) = false at absent
  simpa using absent

/-- Every occupied family lists exactly the corresponding records, up to zero padding. -/
def PortCensus (tables : PortTables geometry) (records : List Rv64i.StraddleRecord) : Prop :=
  ∃ original : List Rv64i.StraddleRecord, records.Perm (original.map Rv64i.StraddleRecord.committed) ∧
    ∀ family ∈ occupiedFamilies geometry,
      let entries := original.filter fun r => Spec.headerFamily r.family = family.headerFamily
      entries.length ≤ 2 ^ geometry.recordBits family ∧
        TableDecodes (pointerReads geometry family) (tables family)
          (fun slot => entries[vertexIndex slot]?)

/-- The port reader decodes each live slot to a record in the committed family permutation.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
theorem HonestProverInput.portRecords (honest : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3) (rows : NativeRows inst native)
    (trace : BitTable admitted) (same : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩))
    (placement : PortPlacement geometry view) (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (size : view.logCommittedSheets = shape.placement.logSheets)
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (data : bundle.Data) (reads : ∀ j z, view.cells data j z =
      if cell (shape := shape) sheets j.val z.val then 1 else 0) :
    PortRecords (placement.tables data) (inst.decodeStraddle sheets) ∧
      PortCensus (placement.tables data) (inst.decodeStraddle sheets) ∧
      ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement) data k bit j =
        Constraints.Run.recordIncrement admitted.widths (inst.decodeStraddle sheets) k bit j := by
  have checks := (honest.nativeChecks mask rows trace same).equations 0
  obtain ⟨_, counts, capacities, state, premises, _⟩ := honest.padded
  obtain ⟨table, straddles, integer, encoding, placed⟩ := honest.table.encoding
  obtain ⟨fits, projection⟩ := Constraints.Run.honest_witness_projects _ _ _ _ _ _ _ state _
    table straddles integer _ (Integer.Records.selected_lawful inst)
    (witnessGeometry_lawful shape inst).1 counts capacities premises.runs encoding
  have present (r : Rv64i.StraddleRecord) (member : r ∈ straddles) :
      r.committed ∈ inst.decodeStraddle sheets := by
    rw [placed]
    exact projection.straddle.mem_iff.mpr (List.mem_map_of_mem member)
  have bounds (r : Rv64i.StraddleRecord) (member : r ∈ straddles) :
      r.cycle < 2 ^ geometry.logCycles ∧ r.baseWord + 1 < 2 ^ geometry.logRamWords := by
    obtain ⟨bound, agree⟩ := record_agrees native trace _ checks.straddleRecords r (present r member)
    rw [congrArg PortGeometry.logCycles placement.dimensions, placement.ram]
    exact ⟨bound, agree.inside⟩
  rw [placed] at reads
  refine ⟨?_, ?_, ?_⟩
  · intro family occupied
    have decoded := port_rows_decode inst placement data straddles integer family bounds
      (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
        reads family (List.mem_filter.mp occupied).2)
    refine ⟨_, decoded, fun slot r found => present r ?_⟩
    exact (List.mem_filter.mp (List.mem_iff_getElem?.mpr ⟨_, found⟩)).1
  · refine ⟨straddles, by rw [placed]; exact projection.straddle, ?_⟩
    intro family occupied
    have active := (List.mem_filter.mp occupied).2
    refine ⟨?_, port_rows_decode inst placement data straddles integer family bounds
      (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
        reads family active)⟩
    apply le_trans _ ((family_geometry selected family).2.2 active)
    let tag : Constraints.Run.StraddleFamily := if family = .load then .load else .store
    have equal : (fun r : Rv64i.StraddleRecord =>
        decide (Spec.headerFamily r.family = family.headerFamily)) =
        (fun r => decide (r.family = tag)) := by
      funext r
      cases family <;> cases h : r.family <;> rfl
    rw [equal]
    have capacity := fits.2 tag
    change _ ≤ inst.header.familySlots (Spec.headerFamily tag) at capacity
    have sameFamily : Spec.headerFamily tag = family.headerFamily := by cases family <;> rfl
    rw [sameFamily] at capacity
    exact capacity
  · let stores := straddles.filter fun r => r.kind.isStore
    have test : (fun r : Rv64i.StraddleRecord => decide (r.family = .store)) =
        (fun r => r.kind.isStore) := by
      funext r
      unfold Rv64i.StraddleRecord.family
      cases r.kind.isStore <;> rfl
    have selectedStore : (fun r : Rv64i.StraddleRecord =>
        decide (Spec.headerFamily r.family = Reduce.Ports.StraddleFamily.store.headerFamily)) =
        (fun r => r.kind.isStore) := by
      funext r
      unfold Rv64i.StraddleRecord.family
      cases r.kind.isStore <;> rfl
    have capacity : stores.length ≤ inst.header.familySlots .store := by
      have bound := fits.2 .store
      rw [test] at bound
      exact bound
    apply port_writes_eq native placement data _ stores
    · rw [placed]
      have order := projection.straddle.filter (fun r => r.kind.isStore)
      rw [committed_stores] at order
      exact order.symm
    · intro absent
      rw [absent_stores selected absent] at capacity
      exact List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero capacity)
    · intro occupied
      have count := (family_geometry selected .store).2.2 occupied
      have decoded := port_rows_decode inst placement data straddles integer .store bounds
        (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
          reads .store occupied)
      rw [selectedStore] at decoded
      exact ⟨capacity.trans count, decoded⟩

/-- The memory table takes its first 256 columns from the original witness. -/
theorem native_sheet (placement : PortPlacement geometry view) (rows : NativeRows inst native)
    (data : bundle.Data) (trace : BitTable admitted)
    (same : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩))
    (size : view.logTraceSheets = 0)
    (reads : ∀ j z, view.cells data j z = if cell (shape := shape) sheets j.val z.val then 1 else 0) :
    (valueTables native placement).trace data = fieldTable trace := by
  have time := rows.1
  have table : trace = fun cycle =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time) cycle) :=
    eq_of_heq (same.trans (original_trace time sheets).symm)
  have width : view.traceColumns = 256 := by simp [Reduce.Cycles.TableView.traceColumns, size]
  funext j y
  change Fin (2 ^ admitted.logT) at j
  have within : y.val < view.traceColumns := by rw [width]; exact y.isLt
  change Reduce.Cycles.sheetZero (view.traceRow data j) y = _
  rw [Reduce.Cycles.sheetZero, dite_eq_left within]
  change view.cells data j (view.traceColumn ⟨y.val, within⟩) = _
  erw [reads j (view.traceColumn ⟨y.val, within⟩)]
  have sheet : Fin.ofNat (2 ^ shape.placement.logSheets) (y.val / 256) =
      ⟨0, Nat.two_pow_pos _⟩ := Fin.ext (by simp [Nat.div_eq_of_lt y.isLt])
  have cycle : Fin.ofNat (2 ^ shape.logT) j.val = Fin.cast (congrArg (2 ^ ·) time) j :=
    Fin.ext (Nat.mod_eq_of_lt (by rw [← time]; exact j.isLt))
  have column : Fin.ofNat 256 y.val = y := Fin.ext (Nat.mod_eq_of_lt y.isLt)
  change (if cell (shape := shape) sheets j.val y.val then 1 else 0) = _
  rw [cell, sheet, cycle, column, table]
  rfl

end BinaryJoltQed.Piop.Composition
