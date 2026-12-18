import BinaryJoltQed.Piop.Composition.Defs.Selection
import BinaryJoltQed.Piop.Integer.Proofs.PreparedEndpoints
import BinaryJoltQed.Piop.Integer.Proofs.Payload

/-!
# The public choices of the configured batches

The verifier fixes all physical addresses before any arithmetic draw.

## Main definitions

`NativeRows` and `LivePlan.Matches` identify the readers of the original sheets.

## Main results

* `native_rows` supplies the public reader of a mask-3 instance.
* `LivePlan.geometry_eq` identifies the two descriptions of port occupancy.
* `LivePlan.order_exists` identifies the source indices of the actual outer reports.
* `port_sizes` and `port_shapes` supply the port windows for either census.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Bridge Reduce.Ports Hosted Verifier.Transcript

open private configured_rows trace_byte from BinaryJoltQed.Piop.Integer.Records.Proofs.NativeProgram

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- The native dimensions, public rows and protection intervals are all determined by
the accepted header. The statement fixes the panic bit. -/
theorem native_rows (inst : Spec.Instance shape) : NativeRows inst (nativeConfiguration inst) := by
  exact ⟨trace_byte inst, rfl, rfl, configured_rows inst, rfl, rfl,
    congrArg (fun statement => statement.panic) (Spec.baseFields inst).1⟩

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- Mask 3 enables crossing loads and stores and no extension beyond M and Zicclsm. -/
theorem configured {native : Memory.Bytecode.NativeConfiguration admitted}
    (rows : NativeRows inst native) (mask : shape.configuration.mask = 3) :
    native.configuration = { Bytecode.Configuration.rv64i with
      m := native.configuration.m, zicclsm := native.configuration.zicclsm } ∧
    native.configuration.zicclsm = true := by
  rw [rows.2.2.1]
  revert mask
  generalize shape.configuration = configuration
  obtain ⟨mul, straddle, carryless, field, keccak, bigint⟩ := configuration
  revert mul straddle carryless field keccak bigint
  decide

-- CHECK: crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles
/-- Filtering out a missing family omits exactly its empty list of segments.
`crates/binary-jolt-arith/src/family/capacity.rs::spans`,
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles` -/
private theorem port_prefix {registration : Spec.Registration} {logT : ℕ}
    (checked : Spec.Admitted registration logT) :
    let geometry := PortGeometry.ofAdmitted checked
    let sizes := (occupiedFamilies geometry).flatMap (segmentSizes geometry)
    (checked.placement.rects.take sizes.length).map Spec.Rect.logCells = sizes := by
  intro geometry sizes
  have prefix_eq : sizes = Spec.StraddleFamily.all.flatMap checked.header.straddlePrefix := by
    suffices ∀ families : List StraddleFamily,
        (families.filter geometry.occupied).flatMap (segmentSizes geometry) =
          (families.map StraddleFamily.headerFamily).flatMap checked.header.straddlePrefix from
      this [.load, .store]
    intro families
    induction families with
    | nil => rfl
    | cons family rest previous =>
      rw [List.filter_cons, List.map_cons, List.flatMap_cons, ← previous]
      split <;> rename_i occupied <;>
        simp only [List.flatMap_cons, geometry, segmentSizes, PortGeometry.ofAdmitted,
          Spec.Header.straddlePrefix] at occupied ⊢ <;>
        generalize checked.header.familySlots family.headerFamily = size at occupied ⊢ <;>
        cases size <;> first | rfl | simp at occupied
      have empty : Spec.straddleSegments logT checked.header.logKRam.toNat
          family.headerFamily 0 = [] :=
        List.flatMap_eq_nil_iff.mpr fun _ _ => rfl
      rw [empty, List.nil_append]
  rw [prefix_eq, List.map_take, checked.placementValid.2.2.2.1, Spec.Placement.segments,
    List.take_left]

-- CHECK: crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles
/-- The port placement uses the very same header at the reindexed cycle count. -/
theorem port_fields {native : Memory.Bytecode.NativeConfiguration admitted}
    (rows : NativeRows inst native) :
    let checked := portAdmission inst (admitted := admitted) rows.1
    PortGeometry.ofAdmitted inst.admitted = PortGeometry.ofAdmitted checked ∧
    (PortGeometry.ofAdmitted inst.admitted).logRamWords = admitted.logKRam ∧
    shape.placement.logSheets = checked.placement.logSheets := by
  have cast_fields {trace cycles : ℕ} (original : Spec.Admitted shape.registration trace)
      (same : cycles = trace) :
      let checked : Spec.Admitted shape.registration cycles := same.symm ▸ original
      PortGeometry.ofAdmitted original = PortGeometry.ofAdmitted checked ∧
        original.placement = checked.placement := by
    cases same
    exact ⟨rfl, rfl⟩
  have fields := cast_fields inst.admitted rows.1
  refine ⟨fields.1, ?_, congrArg Spec.Placement.logSheets
    ((Spec.acceptedFields inst).2.1.symm.trans fields.2)⟩
  change inst.admitted.header.logKRam.toNat = Protocol.Tables.logKRam admitted.widths
  rw [rows.2.1, (Spec.selectedDimensions inst).1, (Spec.acceptedFields inst).1]
  exact (Spec.baseFields inst).2.2.1.symm

-- CHECK: crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_rectangles
/-- The straddle segments form the initial part of either placement. The cycle dimension
comes from the native reader and the sheet dimension from the original commitment. -/
theorem port_sizes {native : Memory.Bytecode.NativeConfiguration admitted}
    (rows : NativeRows inst native) (view : Reduce.Cycles.TableView admitted bundle)
    (sheets : view.logCommittedSheets = shape.placement.logSheets)
    (geometry : PortGeometry) (selected : geometry = PortGeometry.ofAdmitted inst.admitted) :
    let checked := portAdmission inst (admitted := admitted) rows.1
    geometry = PortGeometry.ofAdmitted checked ∧
    geometry.logRamWords = admitted.logKRam ∧
    view.logCommittedSheets = checked.placement.logSheets ∧
    let sizes := (occupiedFamilies geometry).flatMap (segmentSizes geometry)
    (checked.placement.rects.take sizes.length).map Spec.Rect.logCells = sizes := by
  obtain ⟨same, ram, placed⟩ := port_fields rows
  refine ⟨selected.trans same, selected.symm ▸ ram, sheets.trans placed, ?_⟩
  rw [selected, same]
  exact port_prefix _

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::family_members
/-- The lane and record dimensions alone fix the member windows of each family. -/
private theorem family_windows (geometry : PortGeometry) (family : StraddleFamily)
    (reads : PointerReads geometry family) (tables : bundle.Data → PortTables geometry)
    (input other : PortInput geometry) (draws later : FamilyParameters geometry family) :
    let windows := fun (claims : List (PortMember bundle geometry family × F128)) =>
      claims.zipIdx.map fun entry =>
        (hostedClaim (O := bundle) tables input draws 0 entry.2 entry.1).shape
    windows (familyMemberClaims (O := bundle) geometry family reads tables input draws) =
      windows (familyMemberClaims (O := bundle) geometry family reads tables other later) := by
  intro windows
  cases family <;>
    simp only [windows, familyMemberClaims, writeMemberClaims, List.cons_append, List.nil_append,
      List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil, hostedClaim,
      linkWeightsMember, linkCountMember, linkTableMember, oneHotMember, groupFlagsMember,
      portTableMember, portAccessMember, portWriteMember, portBoundsMember, portOneHotMember,
      columnMember]

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members
/-- The actual port members have the same windows and numbers of outputs for all
claims and parameter values. -/
theorem port_shapes {geometry : PortGeometry} {view : Reduce.Cycles.TableView admitted bundle}
    (placement : PortPlacement geometry view) :
    ∀ input draws, portShapes (O := bundle) geometry (pointerReads geometry)
      placement.tables input draws = portWindows placement := by
  intro input draws
  simp only [portWindows, portShapes, claimShapes, portMemberClaims, List.map_flatMap]
  apply List.flatMap_congr
  intro family _
  simp only [List.map_map, Function.comp_def, hostedClaim]
  exact family_windows (bundle := bundle) geometry family (pointerReads geometry family)
    placement.tables input _ (familyParameters geometry draws family) _

namespace LivePlan

variable (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- The bridge and the port schedule use the same two occupancy bits. -/
theorem geometry_eq {read : bundle.Data → Witness shape} {view : BridgeView bundle}
    (matched : live.Matches read view) :
    portGeometry inst view.straddleLoad view.straddleStore = PortGeometry.ofAdmitted inst.admitted := by
  unfold portGeometry
  rw [matched.load, matched.store]
  generalize PortGeometry.ofAdmitted inst.admitted = geometry
  cases geometry
  dsimp only
  congr 1
  funext family
  cases family <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::of
/-- Registration uses exactly the primitive endpoints obtained from this split, the
sparse challenges and the reports at the joint outer point.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem order_exists {read : bundle.Data → Witness shape} {view : BridgeView bundle}
    (matched : live.Matches read view) (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) (stage.prologueOutput split prologue).2
      (live.members split prologue) result
    ∃ plan : CyclePlan view, List.ofFn plan.source = endpoints.sources ∧
      plan.hasIncrement = view.straddleLoad ∧ Nonempty (EndpointOrder plan endpoints) := by
  intro stage endpoints
  let draws := (stage.prologueOutput split prologue).2
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split)) draws
    (configured_routing stage split).1.valid).choose_spec
  apply (endpoint_order_exists stage split (stage.sparseShape split) draws
    (live.members split prologue) (outerShape view.logT) result view view.straddleLoad).mp
  rw [matched.sources]
  have counts : live.front.packing.placement.capacity = stage.plan.layout.capacities :=
    stage.plan.reservation
  rw [counts]
  exact stage.prepared_sources (⟨fun _ _ _ => false, fun _ => false⟩ : stage.extended.Data)
    split _ _ draws _ (outerShape view.logT) result rfl represents

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new
/-- The ordered source list and the increment bit determine every read. -/
theorem plan_unique {view : BridgeView bundle} {endpoints : MEndpoints}
    {first second : CyclePlan view}
    (firstSources : List.ofFn first.source = endpoints.sources)
    (secondSources : List.ofFn second.source = endpoints.sources)
    (firstIncrement : first.hasIncrement = view.straddleLoad)
    (secondIncrement : second.hasIncrement = view.straddleLoad) : first = second := by
  have sources := List.ofFn_injective (firstSources.trans secondSources.symm)
  have increment := firstIncrement.trans secondIncrement.symm
  cases first
  cases second
  exact CyclePlan.mk.injEq .. |>.mpr ⟨sources, increment⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::of
/-- Strict source order gives each endpoint and each membership claim one index. -/
theorem order_unique {view : BridgeView bundle} {plan : CyclePlan view} {endpoints : MEndpoints}
    (first second : EndpointOrder plan endpoints) : first = second := by
  have injective : Function.Injective plan.source :=
    fun _ _ same => plan.ordered.injective (congrArg CycleSource.code same)
  have indices : first.index = second.index := funext fun index =>
    injective (Option.some.inj ((first.source index).symm.trans (second.source index)))
  have advice := injective (first.advice_eq.trans second.advice_eq.symm)
  have immediate := injective (first.immediate_eq.trans second.immediate_eq.symm)
  cases first
  cases second
  exact EndpointOrder.mk.injEq .. |>.mpr ⟨indices, advice, immediate⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending
/-- The multilevel batch reports all 128 partials at the tail point of the auxiliary
window. Its host cannot omit the auxiliary member. -/
theorem auxiliary_present (multiple : live.front.levels.nonterminalCount ≠ 0)
    (split : live.front.stage.Split)
    (prologue : Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    {nativeShape : NativeShape}
    (result : HostOutput nativeShape (live.members split prologue).shapes) :
    ∃ pending, live.front.stage.pendingOpening (nativeShape := nativeShape) split
      (live.members split prologue) result = some pending := by
  let stage := live.front.stage
  let draws := (stage.prologueOutput split prologue).2
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split)) draws
    (configured_routing stage split).1.valid).choose_spec
  have endpoint := auxiliary_host_endpoint stage split ⟨fun _ _ _ => false, fun _ => false⟩
    draws (live.members split prologue) nativeShape result represents
  exact Option.isSome_iff_exists.mp (Option.isSome_iff_ne_none.mpr (endpoint.1.not.mpr multiple))

end LivePlan

end BinaryJoltQed.Piop.Composition
