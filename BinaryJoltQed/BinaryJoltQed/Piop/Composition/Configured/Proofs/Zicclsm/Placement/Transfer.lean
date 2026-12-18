import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Agreement
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Bridge

/-!
# Reading the native trace through the M bridge

The registered bridge retains the original trace and all the port rectangles.
Reindexing its columns by the admitted dimensions transfers the lane equations,
one-hot conditions, and the conclusions of the port checks to the original witness.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement

open Interactive Protocol Rv64i Verifier.Transcript Reduce.Ports Memory
open private family_geometry family_capacity from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments
open private segment_read slot_eq slotRecord no_slots index_vertex flatten_occupied from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement
open private Slots Decoded familyList family_store sum_filter lift_decode no_overlap agreement from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Agreement

variable {shape : Spec.Shape} {geometry : PortGeometry}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : Reduce.Cycles.TableView admitted bundle}

/-- Native lane equations and one-hot constraints depend only on the trace and decoded records. -/
theorem native_projection (inst : Spec.Instance shape) (w : Witness shape)
    (native : Bytecode.NativeConfiguration admitted) (trace : bundle.Data → BitTable admitted)
    (records : bundle.Data → List StraddleRecord) (data : bundle.Data) (load : Bool)
    (rows : NativeRows inst native) (same : HEq (trace data) (w ⟨0, Nat.two_pow_pos _⟩))
    (recordsEq : records data = inst.decodeStraddle w)
    (loadEq : load = (PortGeometry.ofAdmitted inst.admitted).occupied .load)
    (hot : ChunksOneHot admitted.widths (fieldTable (trace data)))
    (lanes : ∀ row cycle, Tables.laneResidual Encoding.theta
      ((machineTables (bundle := bundle) native trace records).witness load data) row cycle = 0) :
    ChunksOneHot inst.admitted.widths (traceBits w) ∧
    ∀ row cycle, Tables.laneResidual Encoding.theta
      (Constraints.Run.routedWitness inst.admitted.widths (traceBits w) (inst.decodeStraddle w)
        (publicRows inst) (routes inst)) row cycle = 0 := by
  obtain ⟨time, widths, cfg, pub, low, _⟩ := rows
  let Good := fun (t : ℕ) (u : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) =>
    let bits := fun j c => (Tables.ofBool (b j c) : F128)
    let route := Router.Slots.canonicalRoutes shape.configuration u
      inst.base.lowestAddress.toBitVec (decide (0 < inst.header.familySlots .load))
    ChunksOneHot u bits ∧
      ∀ row cycle, Tables.laneResidual Encoding.theta
        (Constraints.Run.routedWitness u bits (inst.decodeStraddle w) p route) row cycle = 0
  have reindex (t : ℕ) (u : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) (ht : t = shape.logT)
      (hu : u = inst.admitted.widths) (hp : HEq p (publicRows inst))
      (hb : HEq b (w ⟨0, Nat.two_pow_pos _⟩)) :
      Good t u p b → Good shape.logT inst.admitted.widths (publicRows inst)
        (w ⟨0, Nat.two_pow_pos _⟩) := by
    subst t u
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hb
    exact id
  apply reindex _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same
  change ∀ row cycle, Tables.laneResidual Encoding.theta
    (Constraints.Run.routedWitness admitted.widths (fieldTable (trace data)) (records data)
      native.pub (Router.Slots.canonicalRoutes native.configuration admitted.widths
        admitted.lowestAddress.toBitVec load)) row cycle = 0 at lanes
  rw [recordsEq, cfg, low, loadEq, load_occupied] at lanes
  exact ⟨hot, lanes⟩

open private affine_cycle CubeAffine CubeAffine.scale CubeAffine.sum CubeAffine.interpolate from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums

private theorem select_family (d : Slots geometry) (table : PortTables geometry)
    (hd : Decoded table d) (f : StraddleFamily) (mem : f ∈ occupiedFamilies geometry) :
    (((occupiedFamilies geometry).flatMap (familyList d)).filter fun r =>
      r.kind.isStore == (f == .store)) = familyList d f := by
  have at_family (g : StraddleFamily) (hg : geometry.occupied g = true) :
      ((familyList d g).filter fun r => r.kind.isStore == (f == .store)) =
      if g = f then familyList d f else [] := by
    by_cases eq : g = f
    · subst g
      rw [ite_eq_left rfl]
      exact List.filter_eq_self.mpr fun r hr => beq_iff_eq.mpr (family_store table d hd hg r hr)
    rw [ite_eq_right eq]
    apply List.filter_eq_nil_iff.mpr
    intro r hr
    rw [family_store table d hd hg r hr]
    cases g <;> cases f <;> first | contradiction | decide
  have occ := (List.mem_filter.mp mem).2
  cases l : geometry.occupied .load <;> cases s : geometry.occupied .store <;> cases f <;>
    simp only [occupiedFamilies, l, s, List.filter_cons, Bool.false_eq_true, ↓reduceIte,
      List.filter_nil, List.flatMap_cons, List.flatMap_nil, List.filter_append,
      List.append_nil] at occ ⊢ <;> simp only [at_family, l, s, ↓reduceIte,
        reduceCtorEq, List.nil_append, List.append_nil]

private theorem count_sum {T : ℕ} (rs : List StraddleRecord) (store : Bool) (j : Fin T) :
    Constraints.Run.familyCount rs store j =
      ((rs.filter fun r => r.kind.isStore == store).map fun r =>
        if j.val = r.cycle then (1 : F128) else 0).sum := by
  unfold Constraints.Run.familyCount StraddleRecord.recordsAt
  induction rs with
  | nil => simp
  | cons x rest ih =>
    by_cases c : x.cycle = j.val <;> by_cases k : x.kind.isStore = store <;>
      simp only [List.filter_cons, beq_iff_eq, eq_comm (a := j.val), c, k, ↓reduceIte,
        List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one, zero_add,
        ih, add_comm]

private theorem count_by_slot (d : Slots geometry)
    (table : PortTables geometry) (hd : Decoded table d)
    (f : StraddleFamily) (mem : f ∈ occupiedFamilies geometry)
    (point : Fin admitted.logT → F128) (time : geometry.logCycles = admitted.logT) :
    (∑ s, (table f s).selectorSum * cycleProduct (pointerReads geometry f)
      (point ∘ Fin.cast time) (table f s)) =
    EvalContext.mleAt point (Constraints.Run.familyCount
      ((occupiedFamilies geometry).flatMap (familyList d)) (f == .store)) := by
  have affine : CubeAffine (fun x => ∑ s, (table f s).selectorSum *
      cycleProduct (pointerReads geometry f) x (table f s)) := by
    apply CubeAffine.sum
    intro s
    exact CubeAffine.scale _ (affine_cycle _ _)
  have eq := CubeAffine.interpolate affine (point ∘ Fin.cast time) time
  have idPoint : (point ∘ Fin.cast time) ∘ Fin.cast time.symm = point :=
    funext fun i => congrArg point (Fin.ext rfl)
  rw [idPoint] at eq
  rw [← eq]
  apply congrArg (EvalContext.mleAt point)
  funext j
  rw [count_sum, select_family d table hd f mem, familyList, sum_filter,
    ← Equiv.sum_comp finFunctionFinEquiv]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [vertex_recovered]
  have row := hd f (List.mem_filter.mp mem).2 s
  cases hit : d f s with
  | none =>
    rw [hit] at row
    simp [RecordRow.selectorSum, RecordRow.flagValue, row.1, bitValue]
  | some r =>
    rw [hit] at row
    rw [selector_live row, cycle_product_at row time, one_mul]
    have same : r.committed.cycle = r.cycle := by unfold StraddleRecord.committed; split <;> rfl
    simp [same]

/-- Extending the enumeration by inactive slots preserves order and multiplicities. -/
private theorem filter_prefix {α : Type} (read : ℕ → Option α) {n height : ℕ}
    (fits : n ≤ height) :
    (List.range n).filterMap read =
      (List.range height).filterMap (fun j => if j < n then read j else none) := by
  induction height, fits using Nat.le_induction with
  | base =>
    apply List.filterMap_congr
    intro j hj
    rw [ite_eq_left (List.mem_range.mp hj)]
  | succ k hk ih =>
    rw [List.range_succ, List.filterMap_append, ← ih]
    simp [Nat.not_lt.mpr hk]

variable (inst : Spec.Instance shape) (w : Witness shape)
  (native : Bytecode.NativeConfiguration admitted)
  (placement : PortPlacement geometry view) (trace : bundle.Data → BitTable admitted)
  (records : bundle.Data → List StraddleRecord) (data : bundle.Data)
  (rows : NativeRows inst native)
  (same : HEq (trace data) (w ⟨0, Nat.two_pow_pos _⟩))
  (recordsEq : records data = inst.decodeStraddle w)
  (dimensions : geometry = PortGeometry.ofAdmitted inst.admitted)
  (size : view.logCommittedSheets = shape.placement.logSheets)
  (rectangles : placement.configured.placement.rects = shape.placement.rects)
  (reads : ∀ j z, view.cells data j z = if cell (shape := shape) w j.val z.val then 1 else 0)

include rows recordsEq dimensions size rectangles reads

/-- On arbitrary sheets the machine visits the reserved prefix of each family in the
same order as the port reduction. The virtual suffix contains no active flags.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::virtual_suffix` -/
private theorem placed_list (d : Slots geometry) (hd : Decoded (placement.tables data) d) :
    records data = (occupiedFamilies geometry).flatMap (familyList d) := by
  let read := fun f : StraddleFamily =>
    (List.range (inst.header.familySlots f.headerFamily)).filterMap
      (slotRecord (inst.readRecord w) shape.logT shape.logKRam.toNat f.headerFamily)
  rw [recordsEq]
  change [StraddleFamily.load, StraddleFamily.store].flatMap read = _
  apply flatten_occupied
  · intro f occupied
    unfold read familyList
    rw [filter_prefix _ ((family_geometry dimensions f).2.2 occupied)]
    apply List.filterMap_congr
    intro j hj
    let slot := recordVertex (geometry.recordBits f) j
    have eq := slot_eq placement data (inst.readRecord w) f (d f) (hd f occupied) slot
      (fun physical s i _ _ _ => segment_read placement dimensions rows.1 size rectangles
        data w reads f occupied slot s i physical)
    have time : geometry.logCycles = shape.logT := by rw [dimensions]; rfl
    have index : vertexIndex slot = j := index_vertex (List.mem_range.mp hj)
    rw [index, family_capacity dimensions, time, (family_geometry dimensions f).1] at eq
    exact eq
  · intro f absent
    have off := no_slots inst f (by rw [← dimensions]; exact absent)
    simp [read, off]


variable (selected : BytecodeRowSelected admitted.widths (fieldTable (trace data)))
  (tables : ∀ f ∈ occupiedFamilies geometry,
    ∃ d, TableDecodes (pointerReads geometry f) (placement.tables data f) d)
  (linksOk : ∀ x : Router.Cycles.Input admitted,
    (nativeRouter (bundle := bundle) geometry native trace records placement.tables x false).familyHolds
      () data)

include tables in
/-- A physical count sums all active slots, including repeated records and inactive gaps. -/
theorem count_of_rows (f : StraddleFamily) (mem : f ∈ occupiedFamilies geometry)
    (point : Fin admitted.logT → F128) :
    (∑ s, (placement.tables data f s).selectorSum * cycleProduct (pointerReads geometry f)
      (point ∘ Fin.cast (congrArg PortGeometry.logCycles placement.dimensions))
      (placement.tables data f s)) =
    EvalContext.mleAt point (Constraints.Run.familyCount (records data) (f == .store)) := by
  obtain ⟨d, hd⟩ := lift_decode (placement.tables data) tables
  rw [placed_list inst w native placement records data rows recordsEq dimensions size rectangles reads d hd]
  exact count_by_slot (admitted := admitted) d _ hd f mem point
    (congrArg PortGeometry.logCycles placement.dimensions)

include selected tables linksOk

/-- The disjointness argument applies to arbitrary committed sheets of a registered view. -/
theorem disjoint_of_rows (off : geometry.occupied .store = false) :
    Read.PortReadsDisjoint (readConfig native) (readHooks native placement) (trace data) data := by
  obtain ⟨d, hd⟩ := lift_decode (placement.tables data) tables
  have order := placed_list inst w native placement records data rows recordsEq dimensions size
    rectangles reads d hd
  exact no_overlap native placement trace records data d hd order selected linksOk off

include same in
/-- Translate record agreement from the registered trace to sheet zero. -/
theorem records_agree_of_rows
    (compared : Read.ComparisonsAgree (readConfig native) (readHooks native placement) (trace data) data) :
    let b := w ⟨0, Nat.two_pow_pos _⟩
    let u := inst.admitted.widths
    let rs := inst.decodeStraddle w
    let pub := publicRows inst
    ∀ r ∈ rs, ∃ j : Fin (2 ^ shape.logT), r.cycle = j.val ∧
      r.Agrees shape.configuration (Constraints.Run.tableState rs b u pub j)
        (Constraints.Run.laneRow shape.configuration b u pub j)
        (Constraints.Run.laneBase rs b u pub j) (laneParts b u j) := by
  obtain ⟨d, hd⟩ := lift_decode (placement.tables data) tables
  have order := placed_list inst w native placement records data rows recordsEq dimensions size
    rectangles reads d hd
  have h := agreement native placement trace records data d hd order selected linksOk compared
  obtain ⟨time, widths, cfg, pub, _⟩ := rows
  rw [recordsEq, cfg] at h
  let rs := inst.decodeStraddle w
  let Good := fun (t : ℕ) (u : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) =>
    ∀ r ∈ rs, ∃ j : Fin (2 ^ t), r.cycle = j.val ∧
      r.Agrees shape.configuration (Constraints.Run.tableState rs b u p j)
        (Constraints.Run.laneRow shape.configuration b u p j)
        (Constraints.Run.laneBase rs b u p j) (laneParts b u j)
  have reindex (t : ℕ) (u : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) (ht : t = shape.logT)
      (hu : u = inst.admitted.widths) (hp : HEq p (publicRows inst))
      (hb : HEq b (w ⟨0, Nat.two_pow_pos _⟩)) :
      Good t u p b → Good shape.logT inst.admitted.widths (publicRows inst)
        (w ⟨0, Nat.two_pow_pos _⟩) := by
    subst t u
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hb
    exact id
  exact reindex _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same h

omit rows recordsEq dimensions size rectangles reads selected tables linksOk

open Integer.Bridge

section Live

variable {inst : Spec.Instance shape} (live : LivePlan inst)
  {read : bundle.Data → Witness shape} {v : BridgeView bundle}
  (matched : live.Matches read v)
  (place : PortPlacement (portGeometry inst v.straddleLoad v.straddleStore) (committedTable v))
  (rects : place.configured.placement.rects = shape.placement.rects)
  (d : bundle.Data)
  (select : BytecodeRowSelected v.admitted.widths (fieldTable (v.trace d)))
  (decodeRows : ∀ f ∈ occupiedFamilies (portGeometry inst v.straddleLoad v.straddleStore),
    ∃ a, TableDecodes (pointerReads _ f) (place.tables d f) a)
  (link : ∀ x : Router.Cycles.Input v.admitted,
    (nativeRouter (bundle := bundle) _ v.bytecode v.trace v.straddles place.tables x false).familyHolds
      () d)

include matched rects select decodeRows link

/-- In either live bundle the bridge reads every port from the original commitment. -/
theorem live_disjoint (off : (portGeometry inst v.straddleLoad v.straddleStore).occupied .store = false) :
    Read.PortReadsDisjoint (readConfig v.bytecode) (readHooks v.bytecode place) (v.trace d) d := by
  refine disjoint_of_rows inst (read d) v.bytecode place v.trace v.straddles d
    matched.native (congrFun matched.records d) (live.geometry_eq matched) matched.sheets rects ?_
    select decodeRows link off
  intro j z
  exact congrArg Integer.Records.boolField (matched.cells d j z)

/-- Registering the M endpoints does not change the decoded records or their cycle fields. -/
theorem live_records_agree
    (compare : Read.ComparisonsAgree (readConfig v.bytecode) (readHooks v.bytecode place) (v.trace d) d) :
    let b := (read d) ⟨0, Nat.two_pow_pos _⟩
    let u := inst.admitted.widths
    let rs := inst.decodeStraddle (read d)
    let pub := publicRows inst
    ∀ r ∈ rs, ∃ j : Fin (2 ^ shape.logT), r.cycle = j.val ∧
      r.Agrees shape.configuration (Constraints.Run.tableState rs b u pub j)
        (Constraints.Run.laneRow shape.configuration b u pub j)
        (Constraints.Run.laneBase rs b u pub j) (laneParts b u j) := by
  refine records_agree_of_rows inst (read d) v.bytecode place v.trace v.straddles d
    matched.native (matched.commitment.trace d) (congrFun matched.records d)
    (live.geometry_eq matched) matched.sheets rects ?_ select decodeRows link compare
  intro j z
  exact congrArg Integer.Records.boolField (matched.cells d j z)

end Live

end BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement
