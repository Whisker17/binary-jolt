import BinaryJoltQed.Piop.Composition.Configured.Defs.Schedule

/-!
# The configured batches follow the header schedule

## Main results

* `afterCommit_follows` checks the batches of every instance against `headerMoves`.
* `headerMoves_eq` shows that the moves equal the mask-3 moves under mask 3.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Integer Integer.Bridge Integer.Records Hosted Verifier.Transcript
open Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

section Empty

variable {admitted : Verifier.Admitted} {view : TableView admitted bundle}
  {geometry : PortGeometry}

/-- Without M records, port reports start at zero and only the original commitment opens. -/
private theorem empty_bytecode_follows (scope : shape.configuration.InScope = true)
    (native : Memory.Bytecode.NativeConfiguration admitted) (rows : NativeRows inst native)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (occupied : (schedule placement).occupied = true → native.configuration.zicclsm = true)
    (access : Openings.ColumnAccess view) (claims : MemoryClaims native placement)
    (shared : claims.router.cells.isSome = !(occupiedFamilies geometry).isEmpty) :
    let windows := tableWindows native view geometry
    (emptyBytecode scope native rows trace placement occupied (.original access) claims).Follows
      ((windows.bytecode []).followedBy (windows.finish false false 0)).spec := by
  intro windows
  unfold emptyBytecode
  extract_lets host input
  refine Batches.follows_step ?_ fun output => ?_
  · unfold NativeWindows.bytecode
    dsimp only [windows, tableWindows, Moves.batch]
    rw [← port_windows_eq placement]
    rfl
  · extract_lets tensors
    refine claims.reduction_follows _ none [] tensors (.original access) shared ?_
    exact port_count placement claims.ports output.2.2.1.2 0
      (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2

/-- With no M plan, the header fixes all windows through the occupied ports and native rows. -/
private theorem empty_follows (inst : Spec.Instance shape)
    (scope : shape.configuration.InScope = true) :
    (emptyBatches inst scope).Follows (headerWindows shape ⟨inst⟩).empty.spec := by
  have same := table_windows_eq (native_rows inst) (traceView shape (nativeContext inst))
    rfl rfl rfl ⟨inst⟩
  unfold headerWindows
  rw [← same]
  unfold emptyBatches NativeWindows.empty
  extract_lets
  refine Batches.follows_step rfl fun _ => Batches.follows_step rfl fun result =>
    Batches.follows_step rfl fun _ => Batches.follows_step rfl fun slots => ?_
  extract_lets
  refine Batches.follows_step rfl fun output => ?_
  extract_lets
  refine Batches.follows_step rfl fun _ => memory_follows _ _ _ _ ?_
  intro claims retained
  apply empty_bytecode_follows
  rw [retained]
  apply router_shared

end Empty

open private leaf_kinds enough_reports sparse_kinds endpoint_sizes
  from BinaryJoltQed.Piop.Composition.Proofs.EndpointCounts
open private plan_reads from BinaryJoltQed.Piop.Composition.Proofs.RecordWindows
open private bridge_present from BinaryJoltQed.Piop.Composition.Proofs.Registration

namespace LivePlan

variable (live : LivePlan inst)

/-- The selected capacity fixes the sparse shape for every split. -/
private theorem split_shape (split : live.front.stage.Split) :
    live.front.stage.sparseShape split = live.sparse.shape := by
  have capacity := (admitted_sparse inst _ live.admitted_plan).2.2.2.2.1
  have pinned : live.front.Pinned live.sparse :=
    ⟨congrArg (fun root => (⟨live.sparse.layout, live.sparse.schedule, root⟩ : SparsePlan))
      capacity.symm, rfl⟩
  exact pinned_shape pinned split

/-- The sparse reports have the same windows for every prologue draw. -/
private theorem member_windows (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :
    (live.members split prologue).shapes = sparseWindows live.sparse.shape := by
  let stage := live.front.stage
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split))
    (stage.prologueOutput split prologue).2 (configured_routing stage split).1.valid).choose_spec
  exact (represented_windows _ represents ⟨fun _ _ _ => false, fun _ => false⟩).trans
    (congrArg sparseWindows (live.split_shape split))

/-- The leaf and sparse sources fix the native and advice counts for every outer report. -/
private theorem endpoint_counts (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    {nativeShape : NativeShape}
    (result : HostOutput nativeShape (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := nativeShape) split (stage.sparseShape split)
      (stage.prologueOutput split prologue).2 (live.members split prologue) result
    let windows := recordWindows shape live.integer live.sparse
    endpoints.native.length = windows.endpoints ∧ endpoints.advice.length = windows.advice := by
  intro stage endpoints windows
  let reports := List.ofFn fun index => List.ofFn (result.2.2.2.1 index)
  have enough : (sparseBlocks (stage.sparseShape split)).length ≤ reports.length := by
    unfold reports
    rw [List.length_ofFn, live.member_windows, live.split_shape]
    exact enough_reports _
  obtain ⟨leaves, front, listed⟩ := leaf_kinds stage (stage.originalWeight split) split.values.1
  have members := sparse_kinds result.1 (stage.sparseShape split)
    (stage.prologueOutput split prologue).2 reports enough
  have same := congrArg₂ List.append listed
    (members.trans (congrArg sparseKinds (live.split_shape split)))
  unfold endpoints IntegerStage.endpoints
  rw [front]
  exact endpoint_sizes _ _ _ same

/-- Padding the admitted M ranks preserves the record exponent. -/
private theorem height_eq :
    Nat.clog 2 live.front.packing.placement.ranks = Nat.clog 2 live.integer.ranks := by
  let placed := live.front.packing.placement
  have total := census_sum placed (capacities := shape.placement.integerCapacity) rfl
  obtain ⟨interleave, chunks, padded, _, selected⟩ :=
    selected_parameters (Spec.shapeLayout inst).1
      (Spec.capacityReserved inst (recovered_reserved inst _ live.admitted_plan))
  have integer := Option.some.inj (live.placed.symm.trans selected)
  change Nat.clog 2 placed.ranks = _
  rw [Records.RecordPlacement.ranks, total, integer]
  simp only [reservedLayout, Spec.adviceLayout]
  split_ifs <;> simp only [Nat.clog_pow 2 _ (by decide)]

/-- Registration preserves the prepared read order, counts and pointer widths.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem record_windows {read : bundle.Data → Witness shape} {view : BridgeView bundle}
    (matched : live.Matches read view) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) (stage.prologueOutput split prologue).2
      (live.members split prologue) result
    ∀ (plan : CyclePlan view) (order : EndpointOrder plan endpoints),
      registeredWindows order.registeredView plan.reads endpoints =
        recordWindows shape live.integer live.sparse := by
  intro stage endpoints plan order
  have counts : live.front.packing.placement.capacity = live.sparse.layout.capacities :=
    live.valid.reservation
  have sources : (List.ofFn plan.source).map CycleSource.sourceId =
      preparedComposition live.sparse.layout.capacities := by
    rw [List.map_ofFn, ← counts, ← matched.sources]
    exact plan.prepared
  have reads := plan_reads plan
  rw [sources] at reads
  have count := congrArg List.length sources
  rw [List.length_map, List.length_ofFn] at count
  have height := view.registration.placement.height
  rw [matched.commitment.ranks, live.height_eq] at height
  obtain ⟨native, advice⟩ := live.endpoint_counts split prologue
    (nativeShape := outerShape view.logT) result
  unfold registeredWindows recordWindows
  rw [RecordWindows.mk.injEq]
  exact ⟨height, count, congrArg List.length reads, native, advice, matched.digits⟩

/-- Coverage, routing and memory use the registered windows for either opening branch. -/
private theorem registered_follows (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view)) :
    let windows := tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore)
    (live.registered view placement certificate reads endpoints input opening).Follows
      (windows.registered (registeredWindows view reads endpoints) opening.hasAuxiliary).spec := by
  intro windows
  unfold registered NativeWindows.registered
  extract_lets geometry tables routing
  refine Batches.follows_step rfl fun coverage => Batches.follows_step rfl fun record => ?_
  extract_lets host
  refine Batches.follows_step rfl fun result => ?_
  extract_lets router
  refine Batches.follows_step (preparation_eq view certificate reads endpoints) fun prepared =>
    memory_follows _ _ _ _ ?_
  intro claims retained
  have shared : claims.router.cells.isSome = !(occupiedFamilies geometry).isEmpty := by
    rw [retained]
    apply router_shared
  extract_lets bytecode projected
  unfold NativeWindows.withRecords
  refine Batches.follows_step ?_ fun output => ?_
  · dsimp only [NativeWindows.bytecode, Moves.batch, windows, tableWindows]
    rw [← port_windows_eq placement, ← record_window view certificate reads endpoints]
    rfl
  · extract_lets tensors integer
    have size : integer.length = (registeredWindows view reads endpoints).mirrors + 1 +
        (registeredWindows view reads endpoints).advice := by
      simp only [integer, List.length_append, List.length_ofFn, List.length_map]
      change certificate.mirrorCount + 1 + endpoints.advice.length = _
      rw [mirror_count view certificate reads endpoints]
      rfl
    have present : projected.2.isSome =
        if (registeredWindows view reads endpoints).reads = 0 then false else true :=
      bridge_present _ _ _ _
    rw [← size, ← present]
    refine claims.reduction_follows _ projected.2 integer tensors opening shared ?_
    exact port_count placement claims.ports output.2.2.1.2 1
      (shape := bytecode.batch.shape) (shapes := bytecode.batch.shapes) output.2.2.2

/-- Every outer report leads to the same registered windows and opening branch. -/
private theorem outer_follows {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (auxiliary : Bool) (branch : ∀ result, (opening view result).hasAuxiliary = auxiliary) :
    let windows := headerWindows shape ⟨inst⟩
    (live.outerWithBridge view matched certificate extend split prologue opening).Follows
      ((windows.outer (sparseWindows live.sparse.shape)).followedBy
        (windows.registered (recordWindows shape live.integer live.sparse) auxiliary)).spec := by
  intro windows
  have native : tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore) = windows :=
    table_windows_eq matched.native (committedTable view) rfl matched.sheets
      (live.geometry_eq matched) ⟨inst⟩
  rw [← native]
  unfold outerWithBridge
  extract_lets placement batch tables stage
  refine Batches.follows_step ?_ fun result => ?_
  · rw [← live.member_windows split prologue]
    rfl
  · extract_lets claims orderExists order endpoints
    have records := live.record_windows matched split prologue result orderExists.choose order
    rw [← records, ← branch result]
    exact live.registered_follows order.registeredView placement _
      orderExists.choose.reads endpoints _ (opening view result)

/-- The committed bridge on the original sheets supplies the admitted table dimensions. -/
private theorem after_prologue_follows (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (auxiliary : Bool)
    (branch : ∀ view result, (opening view result).hasAuxiliary = auxiliary) :
    let windows := headerWindows shape ⟨inst⟩
    (live.afterPrologue read extend split prologue opening).Follows
      ((windows.outer (sparseWindows live.sparse.shape)).followedBy
        (windows.registered (recordWindows shape live.integer live.sparse) auxiliary)).spec :=
  live.outer_follows (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split prologue opening auxiliary
      (branch (live.bridge read))

/-- Both prime sources use the same suffix, with an auxiliary opening for multilevel plans. -/
private theorem batches_follows :
    live.batches.Follows (liveMoves shape ⟨inst⟩ live.plan live.integer live.sparse
      live.valid.bounded).spec := by
  unfold batches arithmetic liveMoves
  dsimp only
  split
  case' isTrue single =>
    change live.sparse.schedule.nonterminalCount = 0 at single
    rw [ite_eq_left single]
  case' isFalse multiple =>
    change live.sparse.schedule.nonterminalCount ≠ 0 at multiple
    rw [ite_eq_right multiple]
  all_goals
    cases prime : live.plan.prime <;>
      refine Batches.follows_step ?_ fun result => Batches.follows_step ?_ fun prologue => ?_
    all_goals
      first
      | simp only [frontMoves, modularMoves, prime]; rfl
      | rw [← live.split_shape result.2]; rfl
      | apply live.after_prologue_follows; intros; rfl

end LivePlan

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records
-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- The batches of any admitted instance in scope follow the header schedule for every
sequence of output claims. The configured router terminal changes no window.
The empty branch under RV64I and RV64IM has no port member.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem afterCommit_follows {shape : Spec.Shape} (inst : Spec.Instance shape)
    (scope : shape.configuration.InScope = true) :
    (afterCommit inst scope).Follows (headerMoves shape scope).spec := by
  unfold headerMoves afterCommit
  rw [dite_eq_left (show Nonempty (Spec.Instance shape) from ⟨inst⟩)]
  split
  · exact empty_follows inst scope
  · rename_i plan selected
    let recovered := plan_recovered inst plan selected
    let integer := shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1)
    let sparse := (Integer.Records.arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan).get
      (Option.isSome_iff_exists.mpr recovered.2)
    let live : LivePlan inst :=
      ⟨scope, plan, integer, sparse, selected, (Option.some_get _).symm, (Option.some_get _).symm⟩
    exact live.batches_follows

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- Under mask 3 the configured moves are the mask-3 moves.
The two definitions differ only in proof arguments. -/
theorem headerMoves_eq {shape : Spec.Shape} (mask : shape.configuration.mask = 3) :
    headerMoves shape (inScope_of_mask mask) = Composition.headerMoves shape mask := by
  rfl

end BinaryJoltQed.Piop.Composition.Configured
