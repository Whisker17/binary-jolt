import BinaryJoltQed.Piop.Composition.Proofs.Bridge
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FrontPacking
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Hosted.Registration
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Replay
import BinaryJoltQed.Spec.Full.Proofs.Header

/-!
# Registering the selected M front on the epoch-1 cycle host

The reservation determines the source list before the sparse draw. The outer report
supplies endpoint values, and coverage supplies the weights and shares of the first
provider. The slot output itself is the cycle statement.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.FrontPacking

open Interactive Interaction Verifier.Transcript Integer Integer.Bridge Hosted Router.Cycles
open Reduce.Ports
open Reduce.Ports.Epoch1 (Geometry)
open Router.Slots.Virtual (RoutedGather ConfiguredOutput)
open Protocol.EvalContext (mleAt slice)
open private reader_fields from BinaryJoltQed.Piop.Composition.Proofs.Bridge
open private Original.column_answer from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
open private pointerRects packedSpan from BinaryJoltQed.Piop.Integer.Records.Proofs.Committed

variable {bundle : OracleBundle}

/-- The optional registration of one crossing has exactly its reserved dimension. -/
private theorem crossingEntry (g : Geometry) (f : Straddle.Family)
    (entry : g.ports.occupied f → ∃ c : Join.CrossingGather bundle,
      c.family = f ∧ c.shape.census = g.census c.family ∧
      c.shape.ranks = g.ports.recordCapacity c.family ∧ c.table.logRecords = g.recordBits c.family) :
    ∃ o : Option (Join.CrossingGather bundle),
      o.map (·.table.logRecords) = (if g.ports.occupied f then some (g.recordBits f) else none) ∧
      o.toList.map (·.family) = [f].filter g.ports.occupied ∧
      ∀ c ∈ o, c.family = f ∧ c.shape.census = g.census c.family ∧
        c.shape.ranks = g.ports.recordCapacity c.family ∧ c.table.logRecords = g.recordBits c.family := by
  by_cases h : g.ports.occupied f
  · obtain ⟨c, kind, facts⟩ := entry h
    refine ⟨some c, ?_, ?_, ?_⟩
    · rw [ite_eq_left h]
      exact congrArg some (facts.2.2.trans (congrArg g.recordBits kind))
    · simp [kind, h]
    · intro d hd
      simp only [Option.mem_def, Option.some.injEq] at hd
      subst d
      exact ⟨kind, facts⟩
  · exact ⟨none, by simp [h], by simp [h], by simp [Option.mem_def]⟩

/-- The M provider precedes the scalar and RAM crossings, including when only
the store has reserved ranks. No other provider is present in this scope. -/
private theorem providers (g : Geometry) {t : ℕ} (m : Join.Provider bundle t)
    (kind : ∃ reads, m.kind = .integer reads)
    (crossing : ∀ f, g.ports.occupied f → ∃ c : Join.CrossingGather bundle,
      c.family = f ∧ c.shape.census = g.census c.family ∧
      c.shape.ranks = g.ports.recordCapacity c.family ∧ c.table.logRecords = g.recordBits c.family) :
    ∃ r : Join.Registered bundle t (cycleFamilies g.ports true),
      r.integer = some m ∧ r.products = [] ∧ registrationLayout g r.crossings := by
  obtain ⟨load, hl, fl, vl⟩ := crossingEntry g .load (crossing .load)
  obtain ⟨store, hs, fs, vs⟩ := crossingEntry g .store (crossing .store)
  let registered : Join.Registered bundle t (cycleFamilies g.ports true) :=
    { integer := some m
      integer_present := rfl
      integer_kind := by
        intro p hp
        simp only [Option.mem_def, Option.some.injEq] at hp
        subst p
        exact kind
      products := []
      products_kind := rfl
      bigint := none
      bigint_kind := rfl
      fixed := by simp
      bigint_classes := by simp [Option.mem_def]
      hash := []
      hash_length := rfl
      load := load
      store := store
      load_records := hl
      store_records := hs
      load_kind := fun c hc => (vl c hc).1
      store_kind := fun c hc => (vs c hc).1
      hash_offTrace := by simp }
  refine ⟨registered, rfl, rfl, ?_, ?_⟩
  · change (load.toList ++ store.toList).map (·.family) =
      ([Straddle.Family.load] ++ [Straddle.Family.store]).filter g.ports.occupied
    rw [List.map_append, fl, fs, List.filter_append]
  · intro c hc
    change c ∈ load.toList ++ store.toList at hc
    rcases List.mem_append.mp hc with h | h
    · exact (vl c (Option.mem_toList.mp h)).2
    · exact (vs c (Option.mem_toList.mp h)).2

/-- Neither crossing family uses a port flag or a bigint class link. -/
private theorem emptyPorts {a : Verifier.Admitted} {S : Type} (g : PortGeometry) :
    let f := cycleFamilies g true
    Nonempty (PortLinks a bundle S (portFlagsOf f.phase) (portClassesOf f.phase)
      (flavoursOf f) (incOwnedOf f.load.isSome f.phase)) := by
  intro f
  have flags : portFlagsOf f.phase = 0 := by
    change portFlagsOf (keyPhase g) = 0
    unfold keyPhase Join.CrossingLinks.phase
    split <;> rfl
  have classes : portClassesOf f.phase = 0 := by
    change portClassesOf (keyPhase g) = 0
    unfold keyPhase Join.CrossingLinks.phase
    split <;> rfl
  have inc : incOwnedOf f.load.isSome f.phase = false := by
    simp [incOwnedOf, flags, classes]
  let Cells := PortLinkCells (portFlagsOf f.phase) (flavoursOf f)
    (portClassesOf f.phase) (incOwnedOf f.load.isSome f.phase)
  let cells : Cells :=
    ⟨fun i => False.elim (Nat.not_lt_zero _ (lt_of_lt_of_eq i.isLt flags)),
      fun i => False.elim (Nat.not_lt_zero _ (lt_of_lt_of_eq i.isLt classes)),
      fun h => False.elim (Bool.false_ne_true (inc.symm.trans h))⟩
  exact ⟨{
    count := 0
    member := fun _ => Fin.elim0
    claim := fun _ => Fin.elim0
    Opening := Cells
    openingAt := fun _ _ _ => cells
    Out := Cells
    output := fun _ _ opening => opening
    outputClaims := {claim | claim.1 = cells}
    count_eq := by simp only [flags, classes, Nat.add_zero]
    wire := rfl
    cellTerminal := fun _ _ _ _ => Fin.elim0 }⟩

/-- Install the actual coverage shares, retaining the entire slot output as the
statement. Only the native router and its link data depend on the slot type. -/
private theorem registerCoverage (view : BridgeView bundle)
    (placed : Placement (committedTable view))
    (configuration : view.bytecode.configuration = placed.frame.registration.configuration)
    (present : placed.frame.placement.integer.isSome = true)
    (load : view.straddleLoad = (portGeometry placed.frame).occupied .load)
    (store : view.straddleStore = (portGeometry placed.frame).occupied .store)
    (pointer : ℕ → ℕ)
    (crossing : ∀ f, (portGeometry placed.frame).occupied f → ∃ c : Join.CrossingGather bundle,
      c.family = f ∧ c.shape.census = placed.frame.census c.family ∧
      c.shape.ranks = placed.frame.ranks c.family ∧ c.table.logRecords = placed.frame.logRecords c.family)
    (routers :
      let f := cycleFamilies (portGeometry placed.frame) true
      ∀ gathers : List (RoutedGather bundle),
        let S := ConfiguredOutput ⟨view.logT⟩ f.exitShape gathers
        ∃ native : NativeConfiguration view.admitted (cycleOracles view) S f.phase,
          native.OutputContract ∧
          (∀ s, native.view s = Join.cycleInput view.admitted
            (Join.slotOutput (exit := f.exitShape) gathers s)) ∧
          native.batch.Opening = NativeCells f.advice f.load.isSome f.store.isSome f.exit ∧
          Nonempty (KeyLinks view.admitted bundle (LinkedStatement S f.phase)
            f.load.isSome f.store.isSome))
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount) :
    ∃ host : RegisteredHost (bridge := view) placed coverage, host.join.pointer = pointer := by
  let g := portGeometry placed.frame
  let f := cycleFamilies g true
  let weights := gatherWeight view.registration view.live coverage.membershipPoint coverage.coefficients
  let m := mProvider view weights coverage.gatherValues pointer
  obtain ⟨r, first, empty, layout⟩ :=
    providers (.ofPlaced placed.frame) m ⟨Bridge.readPlan view, rfl⟩ crossing
  obtain ⟨native, contract, shared, wire, ⟨links⟩⟩ := routers r.gathers
  let S := ConfiguredOutput ⟨view.logT⟩ f.exitShape r.gathers
  have noProducts : r.products.length = 0 := by simp only [empty, List.length_nil]
  let host : JoinHost view.admitted (cycleOracles view) :=
    { families := f
      Statement := S
      native := native
      ports := Classical.choice (emptyPorts (a := view.admitted) (bundle := bundle)
        (S := LinkedStatement S f.phase) g)
      straddles := links.toStraddleLinks
      registered := r
      slots := id
      sharedInput := shared
      nativeWire := wire
      productCountTables := fun i => False.elim (Nat.not_lt_zero _ (lt_of_lt_of_eq i.isLt noProducts)) }
  have fit := matchesGeometry_of_families host (geometry := .ofPlaced placed.frame) (integer := true) rfl
  have flags : view.straddleLoad = f.load.isSome ∧ view.straddleStore = f.store.isSome :=
    ⟨load.trans fit.load.symm, store.trans fit.store.symm⟩
  let join : MJoin view := ⟨host, coverage, pointer, first, flags⟩
  have families : host.families =
      cycleFamilies g placed.frame.placement.integer.isSome := congrArg (cycleFamilies g) present.symm
  exact ⟨⟨join, rfl, ⟨contract, configuration, families, layout⟩, ⟨id, fun _ => rfl⟩⟩, rfl⟩

/-- A flat column stores the sheet above the low eight bits. -/
private theorem unpack {p : Records.RecordPlacement} {view : BridgeView bundle}
    (placed : Placement (committedTable view)) (read : bundle.Data → p.Witness)
    (time : p.logT = placed.frame.logT) (sheets : p.logSheets = placed.frame.placement.logSheets)
    (flat : ∀ data cycle column, view.pointer.cell data cycle column =
      read data (Fin.ofNat _ (column.val / 256)) (Fin.ofNat _ cycle.val) (Fin.ofNat 256 column.val)) :
    ∀ data sheet cycle column, read data sheet cycle column =
      placed.witness data (Fin.cast (congrArg (2 ^ ·) sheets) sheet)
        (Fin.cast (congrArg (2 ^ ·) time) cycle) column := by
  intro data sheet cycle column
  unfold Placement.witness Placement.bit Placement.field
  simp only [committedTable, flat, Fin.val_cast]
  change read data sheet cycle column = decide ((if read data
    (Fin.ofNat (2 ^ p.logSheets) ((sheet.val * 256 + column.val) / 256))
    (Fin.ofNat (2 ^ p.logT) cycle.val) (Fin.ofNat 256 (sheet.val * 256 + column.val))
    then (1 : F128) else 0) = 1)
  have index : (sheet.val * 256 + column.val) / 256 = sheet.val := by omega
  have s : Fin.ofNat (2 ^ p.logSheets) ((sheet.val * 256 + column.val) / 256) = sheet := by
    apply Fin.ext
    change (sheet.val * 256 + column.val) / 256 % _ = _
    rw [index, Nat.mod_eq_of_lt sheet.isLt]
  have t : Fin.ofNat (2 ^ p.logT) cycle.val = cycle := Fin.ext (Nat.mod_eq_of_lt cycle.isLt)
  have k : Fin.ofNat 256 (sheet.val * 256 + column.val) = column := by
    apply Fin.ext
    change (sheet.val * 256 + column.val) % 256 = _
    omega
  rw [s, t, k]
  cases read data sheet cycle column <;> simp

private theorem supported (input : FrontPacking) :
    input.layout.configuration = { Bytecode.Configuration.rv64i with
      m := true, zicclsm := input.layout.configuration.zicclsm } := by
  have h := input.layout.supported
  generalize input.layout.configuration = cfg at h ⊢
  obtain ⟨m, z, b, g, k, x⟩ := cfg
  change m = true ∧ b = false ∧ g = false ∧ k = false ∧ x = false at h
  obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h
  rfl

/-- A positive crossing reservation contains an entry whose family passed
the registration's domain check. -/
private theorem enabled (frame : Spec.Epoch1.PlacedHeader) (f : Straddle.Family)
    (occupied : (portGeometry frame).occupied f) : frame.registration.configuration.zicclsm := by
  have accepted := frame.records
  simp only [Spec.Epoch1.recordsAdmitted, Bool.and_eq_true] at accepted
  have allowed := Full.Epoch1.enabled_of_admitted accepted.2
  unfold Full.Epoch1.RecordEntries.enabled at allowed
  let entries := frame.header.records.filter (·.type.family == Spec.Epoch1.familyKind f)
  have present : entries ≠ [] := by
    intro empty
    apply (show frame.ranks f ≠ 0 from bne_iff_ne.mp occupied)
    change (entries.map (·.capacity)).sum = 0
    simp only [empty, List.map_nil, List.sum_nil]
  obtain ⟨entry, mem⟩ := List.exists_mem_of_ne_nil entries present
  obtain ⟨listed, family⟩ := List.mem_filter.mp mem
  have active : entry.type.family.enabled frame.registration.configuration = true :=
    List.all_eq_true.mp allowed entry listed
  rw [eq_of_beq family] at active
  cases f <;> exact active

/-- Both readers skip the shared and upper words before pairing pointer blocks
with their rectangles. The conversion is independent of how the blocks were sized. -/
private theorem packedSpans (blocks : List Records.RecordSpan) (rects : List Spec.Rect)
    (shared upper : ℕ) :
    (blocks.zip (rects.drop (shared + upper))).map packedSpan =
      (spans blocks ((rects.drop shared).drop upper)).map fun span =>
        (⟨span.first, span.logRecords, span.offset, span.logWidth, span.rectangle.row,
          span.rectangle.column, span.rectangle.logColumns⟩ : Bridge.RecordSpan) := by
  simp only [spans, List.drop_drop, List.map_map]
  rfl

set_option maxHeartbeats 1000000 in
/-- Assemble the bridge at an abstract record placement. The certificate and
the trace comparison use the same reader, before specializing to the header. -/
private theorem prepareReader (p : Records.RecordPlacement) (admitted : p.Admitted)
    (positive : 0 < p.ranks) (read : bundle.Data → p.Witness)
    (program : Records.BridgeProgram p bundle) :
    ∃ view : BridgeView bundle, program.Matches view ∧ p.SameCommitment read view ∧
      List.ofFn view.pointer.width = p.pointerWidths ∧
      view.pointer.committedSheetsLog = p.logSheets ∧
      view.pointer.spans = (pointerRects p).map packedSpan ∧
      Nonempty (PointerCertificateView view) ∧
      ∀ data cycle column, view.pointer.cell data cycle column =
        read data (Fin.ofNat _ (column.val / 256)) (Fin.ofNat _ cycle.val) (Fin.ofNat 256 column.val) := by
  have fields := reader_fields p admitted positive (bundle := bundle) read program.traceLength
  generalize pointerReader p admitted positive (bundle := bundle) read program.traceLength = reader at fields
  obtain ⟨digits, sheets, rectangles, flat, trace, indicators, bounds⟩ := fields
  let view : BridgeView bundle :=
    { admitted := program.admitted
      bytecode := program.bytecode
      configured := program.configured
      straddleLoad := program.load
      straddleStore := program.store
      load_enabled := program.loadEnabled
      store_enabled := program.storeEnabled
      straddles := program.straddles
      logRecords := Nat.clog 2 p.ranks
      sourceCount := program.sourceCount
      registration := ⟨program.order, recordTable p admitted positive⟩
      live := (Records.MOpcode.all.map p.counts).sum
      reserved_pos := recordTable_positive p admitted positive
      live_eq := rfl
      live_le := (Records.bridge_registration_exists p admitted).1
      pointer := reader }
  exact ⟨view, ⟨rfl, HEq.rfl, rfl, rfl, rfl, rfl⟩,
    ⟨program.traceLength, rfl, rfl, program.configuration, program.widths, program.publicRows,
      trace, indicators⟩, digits, sheets, rectangles, ⟨⟨p.ranks, rfl, bounds⟩⟩, flat⟩

set_option maxHeartbeats 1000000 in
/-- The arithmetic decoder supplies both the native trace and the packed pointer.
The original sheets are read through the projection selected by the front. -/
private theorem prepare (input : FrontPacking) (valid : input.ReaderValid)
    (read : bundle.Data → input.packing.placement.Witness)
    {a : Verifier.Admitted} (program : Memory.Bytecode.NativeConfiguration a)
    (time : input.frame.logT = a.logT) (widths : input.frame.widths = a.widths)
    (cfg : program.configuration = input.layout.configuration)
    (pub : HEq program.pub input.layout.pub) :
    ∃ (view : BridgeView bundle) (placed : Placement (committedTable view)),
      placed.frame = input.frame ∧ view.admitted = a ∧ HEq view.bytecode program ∧
      view.straddleLoad = (portGeometry input.frame).occupied .load ∧
      view.straddleStore = (portGeometry input.frame).occupied .store ∧
      view.composition = Records.preparedComposition input.layout.layout.capacities ∧
      input.packing.placement.SameCommitment read view ∧
      List.ofFn view.pointer.width =
        Protocol.Layout.balancedWidths input.frame.logT input.integer.pointerChunks ∧
      view.pointer.spans = bridgeSpans input.physical ∧ Nonempty (PointerCertificateView view) ∧
      ∀ data cycle column, view.pointer.cell data cycle column =
        read data (Fin.ofNat _ (column.val / 256)) (Fin.ofNat _ cycle.val) (Fin.ofNat 256 column.val) := by
  let p := input.packing.placement
  have positive : 0 < p.ranks := by
    rw [Records.RecordPlacement.ranks]
    split
    · exact Nat.two_pow_pos _
    · change 0 < (Records.MOpcode.all.map input.layout.geometry.integerCapacity).sum
      rw [input.layout.reservation]
      exact input.layout.admitted.reserved
  have permission : ∀ f, (portGeometry input.frame).occupied f → program.configuration.zicclsm := by
    rw [cfg, input.configuration]
    exact enabled input.frame
  let order := Composition.sourceOrder input.layout.admitted
  let native : Records.BridgeProgram p bundle :=
    { admitted := a
      bytecode := program
      configured := by rw [cfg]; exact input.supported
      traceLength := time.symm.trans input.time.symm
      configuration := cfg
      widths := widths.symm.trans input.widths.symm
      publicRows := pub
      sourceCount := (Records.preparedComposition input.layout.layout.capacities).length
      order := order.val
      planned := order.property.1.trans (congrArg Records.preparedComposition input.layout.reservation.symm)
      load := (portGeometry input.frame).occupied .load
      store := (portGeometry input.frame).occupied .store
      loadEnabled := permission .load
      storeEnabled := permission .store
      straddles := input.layout.geometry.decodeStraddle ∘ read }
  obtain ⟨view, ⟨context, bytecode, sources, load, store, _⟩, commitment, digits, sheets,
      rectangles, certificate, flat⟩ :=
    prepareReader p (input.admitted valid) positive read native
  have trace : input.frame.logT = view.admitted.logT := input.time.symm.trans commitment.traceLength.symm
  have chunks : input.frame.widths = view.admitted.widths := input.widths.symm.trans commitment.widths.symm
  have ram : input.frame.logKRam = view.admitted.logKRam :=
    input.frame.admitted.2.1.2.2.1.symm.trans (congrArg Protocol.Tables.logKRam chunks)
  let placed : Placement (committedTable view) :=
    ⟨input.frame, trace, ram, chunks, sheets.trans input.sheets⟩
  exact ⟨view, placed, rfl, context, bytecode, load, store, sources.trans order.property.1,
    commitment, digits.trans (congrArg (fun t => Protocol.Layout.balancedWidths t
      input.integer.pointerChunks) input.time),
    rectangles.trans (packedSpans p.pointerSpans p.rectangles p.sharedSpans.length p.upperSpans.length),
    certificate, flat⟩

/-- Query the original component, even when the other component contains
arbitrary auxiliary bits. -/
private theorem originalQuery (front : CommittedFront) (queries : FrontOracles bundle front.stage)
    (branch : (bundle = front.stage.bundle ∧ ∃ one, HEq queries (FrontOracles.single front.stage one)) ∨
      (bundle = front.stage.extended ∧ HEq queries (FrontOracles.multiple front.stage)))
    (view : BridgeView bundle) :
    let p := front.packing.placement
    ∃ access : Openings.ColumnAccess (committedTable view), ∀ data x r,
      let q := access.query x r
      access.read q (bundle.answer data q) =
        multilinearAt (slice x 8 p.logSheets) fun sheet =>
          multilinearAt (slice r 0 p.logT) fun cycle =>
            multilinearAt (slice x 0 8) fun column =>
              Records.boolField (queries.original.f data sheet cycle column) := by
  intro p
  rcases branch with ⟨same, one, selected⟩ | ⟨same, selected⟩
  · subst bundle
    obtain rfl := eq_of_heq selected
    let access : Openings.ColumnAccess (committedTable view) :=
      { query := fun x r => (slice x 0 8, slice r 0 p.logT, slice x 8 p.logSheets)
        read := fun _ answer => answer }
    exact ⟨access, fun _ _ _ => rfl⟩
  · subst bundle
    obtain rfl := eq_of_heq selected
    let access : Openings.ColumnAccess (committedTable view) :=
      { query := fun x r => .inl (slice x 0 8, slice r 0 p.logT, slice x 8 p.logSheets)
        read := fun
          | .inl _, answer => answer
          | .inr _, _ => 0 }
    exact ⟨access, fun _ _ _ => rfl⟩

/-- Transport the original column identity from the placed header to the
dimensions of the record oracle and the cycle reduction. -/
private theorem columnValueAt (frame : Spec.Epoch1.PlacedHeader) {s t n m : ℕ}
    (sheets : s = frame.placement.logSheets) (time : t = frame.logT)
    (columns : n = frame.placement.logSheets) (cycles : m = frame.logT)
    (data : Fin (2 ^ s) → Fin (2 ^ t) → Fin 256 → Bool)
    (x : Fin (8 + n) → F128) (r : Fin m → F128) :
    (multilinearAt (slice x 8 s) fun sheet => multilinearAt (slice r 0 t) fun cycle =>
      multilinearAt (slice x 0 8) fun column => Records.boolField (data sheet cycle column)) =
      mleAt x fun z => mleAt r fun j =>
        if data (Fin.ofNat _ (z.val / 256)) (Fin.ofNat _ j.val) (Fin.ofNat 256 z.val)
          then 1 else 0 := by
  subst s t
  exact Original.column_answer frame columns cycles data x r

/-- Register every typed report, independently of whether its values pass the
terminal check. Each pair of coverage draws keeps the same source and read order. -/
private theorem reports {front : CommittedFront} (queries : FrontOracles bundle front.stage)
    (view : BridgeView bundle)
    (sources : view.composition = Records.preparedComposition front.stage.plan.layout.capacities)
    (split : front.stage.Split)
    (out : Records.SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape view.logT) (Prologue.ofSparse queries split out).batch.shapes) :
    let claims := ((Prologue.ofSparse queries split out).finish (logT := view.logT) output).endpoints
    ∃ (plan : CyclePlan view) (order : EndpointOrder plan claims),
      List.ofFn plan.source = claims.sources ∧ plan.hasIncrement = view.straddleLoad ∧
      List.ofFn order.registration.endpoint = claims.native.filterMap HostedProofs.primitive ∧
      order.registeredView.composition = Records.preparedComposition front.stage.plan.layout.capacities ∧
      Bridge.readPlan order.registeredView = view.composition.flatMap SourceId.reads ∧
      ∀ (data : bundle.Data) (point : Fin view.logRecords → F128)
          (coeffs : Fin (claims.native.length + 2) → F128),
        let coverage := CoverageOutput.mk point coeffs
          (gatherValue order.registration view.live point coeffs claims.values)
        (coverageProtocol order.registeredView order.registration.endpointValues).eval data
          (coverageTranscript coverage) = ([], coverage, data) := by
  intro claims
  let stage := front.stage
  let sparse := Prologue.ofSparse queries split out
  have prepared := stage.prepared_sources ⟨fun _ _ _ => false, fun _ => false⟩ split
    (stage.sparseShape split) (stage.sparseInput split) sparse.draws sparse.batch
    (outerShape view.logT) output rfl sparse.represents
  obtain ⟨plan, listed, inc, ⟨order⟩⟩ :=
    (endpoint_order_exists stage split (stage.sparseShape split) sparse.draws sparse.batch
      (outerShape view.logT) output view view.straddleLoad).mp (prepared.trans sources.symm)
  refine ⟨plan, order, listed, inc, HostedProofs.registered_list order,
    order.registeredView_composition.trans sources, ?_, fun _ _ _ => rfl⟩
  rw [← order.registeredView_composition]
  simp only [Bridge.readPlan, BridgeView.composition, List.ofFn_eq_map, List.flatMap_map]
  rfl

/-- The native program and the selected arithmetic projection determine a bridge
before any report. For every split, joint output and coverage draw, registration
uses the prepared sources and the original endpoint values. Given the registered
cycle pointers, the occupied crossing inputs and a native router
on slot statements, this bridge supplies a host for either branch of `run`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem hostRegistration (input : FrontPacking) (valid : input.ReaderValid)
    (arithmetic : input.Arithmetic)
    (queries : FrontOracles bundle (input.front valid arithmetic).stage)
    {a : Verifier.Admitted} (program : Memory.Bytecode.NativeConfiguration a)
    (time : input.frame.logT = a.logT) (widths : input.frame.widths = a.widths)
    (cfg : program.configuration = input.layout.configuration)
    (pub : HEq program.pub input.layout.pub) :
    let stage := (input.front valid arithmetic).stage
    ∃ view : BridgeView bundle, view.admitted = a ∧ HEq view.bytecode program ∧
      view.composition = Records.preparedComposition input.layout.layout.capacities ∧
      input.packing.placement.SameCommitment queries.original.f view ∧
      view.pointer.committedSheetsLog = input.frame.placement.logSheets ∧
      (∀ data cycle column, view.pointer.cell data cycle column =
        queries.original.f data (Fin.ofNat _ (column.val / 256)) (Fin.ofNat _ cycle.val)
          (Fin.ofNat 256 column.val)) ∧
      (∀ (split : stage.Split)
          (out : Records.SparseOutput stage.Stage (stage.sparseShape split).drawCount)
          (output : HostOutput (outerShape view.logT) (Prologue.ofSparse queries split out).batch.shapes),
        let claims := ((Prologue.ofSparse queries split out).finish (logT := view.logT) output).endpoints
        ∃ (plan : CyclePlan view) (order : EndpointOrder plan claims),
          List.ofFn plan.source = claims.sources ∧ plan.hasIncrement = view.straddleLoad ∧
          List.ofFn order.registration.endpoint = claims.native.filterMap HostedProofs.primitive ∧
          order.registeredView.composition = Records.preparedComposition input.layout.layout.capacities ∧
          Bridge.readPlan order.registeredView = view.composition.flatMap SourceId.reads ∧
          ∀ (data : bundle.Data) (point : Fin view.logRecords → F128)
              (coeffs : Fin (claims.native.length + 2) → F128),
            let coverage := CoverageOutput.mk point coeffs
              (gatherValue order.registration view.live point coeffs claims.values)
            (coverageProtocol order.registeredView order.registration.endpointValues).eval data
              (coverageTranscript coverage) = ([], coverage, data)) ∧
      (((bundle = stage.bundle ∧ ∃ one, HEq queries (FrontOracles.single stage one)) ∨
        (bundle = stage.extended ∧ HEq queries (FrontOracles.multiple stage))) →
      ∀ (pointer : ℕ → ℕ),
      (∀ f, (portGeometry input.frame).occupied f → ∃ c : Join.CrossingGather bundle,
        c.family = f ∧ c.shape.census = input.frame.census c.family ∧
        c.shape.ranks = input.frame.ranks c.family ∧ c.table.logRecords = input.frame.logRecords c.family) →
      (let f := cycleFamilies (portGeometry input.frame) true
       ∀ gathers : List (RoutedGather bundle),
         let S := ConfiguredOutput ⟨view.logT⟩ f.exitShape gathers
         ∃ native : NativeConfiguration view.admitted (cycleOracles view) S f.phase,
           native.OutputContract ∧
           (∀ s, native.view s = Join.cycleInput view.admitted
             (Join.slotOutput (exit := f.exitShape) gathers s)) ∧
           native.batch.Opening = NativeCells f.advice f.load.isSome f.store.isSome f.exit ∧
           Nonempty (KeyLinks view.admitted bundle (LinkedStatement S f.phase)
             f.load.isSome f.store.isSome)) →
      ∃ host : input.Host valid arithmetic queries, host.bridge = view ∧ host.placed.frame = input.frame ∧
        ∀ claims plan order listed inc coverage,
          (host.register claims plan order listed inc coverage).join.pointer = pointer) := by
  intro stage
  obtain ⟨view, placed, same, context, bytecode, load, store, sources, commitment,
      digits, rectangles, ⟨certificate⟩, flat⟩ :=
    prepare input valid (bundle := bundle) queries.original.f program time widths cfg pub
  have sheets : input.packing.placement.logSheets = placed.frame.placement.logSheets :=
    input.sheets.trans (congrArg (fun f : Spec.Epoch1.PlacedHeader => f.placement.logSheets) same.symm)
  have columns : view.pointer.committedSheetsLog = input.frame.placement.logSheets :=
    placed.sheets.trans (congrArg (fun f : Spec.Epoch1.PlacedHeader => f.placement.logSheets) same)
  refine ⟨view, context, bytecode, sources, commitment, columns,
    flat, reports (front := input.front valid arithmetic) queries view sources, ?_⟩
  intro branch pointer crossing routers
  obtain ⟨original, answer⟩ := originalQuery (input.front valid arithmetic) queries branch view
  have agrees : original.Agrees := by
    intro data x r
    refine (answer data x r).trans ((columnValueAt input.frame input.sheets input.time columns
      (commitment.traceLength.trans input.time) (queries.original.f data) x r).trans ?_)
    apply congrArg (mleAt x)
    funext z
    apply congrArg (mleAt r)
    funext j
    exact congrArg (fun b : Bool => if b then (1 : F128) else 0)
      (flat data j (Openings.committedColumn (committedTable view) z)).symm
  rw [← same] at load store crossing routers
  have configuration : view.bytecode.configuration = placed.frame.registration.configuration := by
    rw [same]
    exact commitment.configuration.trans input.configuration
  have present : placed.frame.placement.integer.isSome = true := by
    simp only [same, input.selected, Option.isSome_some]
  have cells := unpack (p := input.packing.placement) (view := view) placed queries.original.f
    (placed.trace.trans commitment.traceLength).symm sheets flat
  have registered (claims : MEndpoints) (plan : CyclePlan view) (order : EndpointOrder plan claims)
      (coverage : CoverageOutput view.logRecords view.sourceCount claims.native.length) :
      ∃ host : RegisteredHost (bridge := order.registeredView) placed coverage,
        host.join.pointer = pointer :=
    registerCoverage order.registeredView placed configuration present load store pointer
      crossing routers coverage
  let host : input.Host valid arithmetic queries :=
    { bridge := view
      placed := placed
      same := same
      load := load
      store := store
      sources := sources
      commitment := commitment
      cells := cells
      digits := digits
      rectangles := rectangles
      certificate := certificate
      original := original
      agrees := agrees
      register := fun claims plan order _ _ coverage =>
        (registered claims plan order coverage).choose }
  exact ⟨host, rfl, same, fun claims plan order _ _ coverage =>
    (registered claims plan order coverage).choose_spec⟩

end BinaryJoltQed.Piop.Composition.Epoch1.FrontPacking
