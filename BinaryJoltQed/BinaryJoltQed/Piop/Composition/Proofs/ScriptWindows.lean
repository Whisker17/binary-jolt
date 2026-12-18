import BinaryJoltQed.Piop.Composition.Defs.ScriptClaims

/-!
# The windows of the composed script

Some batches compute their specification from the claims of earlier batches. Each theorem
here identifies such a specification with the window that the header fixes.

## Main results

* `MemoryClaims.reduction_window` and `MemoryClaims.opening_window` place the cycle
  reduction and the last opening.
* `NoRecords.bytecode_window` places the bytecode batch without an M reservation.
* `NoRecords.script_window` identifies the native windows with the header schedule.
* `Registration.bytecode_window`, `Registration.reduction_window` and
  `Registration.opening_window` place the batches after record preparation.
* `LivePlan.outer_window` and `LivePlan.registered_window` place the joint outer batch and
  registration for every split, sparse draw and outer report.
* `live_window` identifies the schedule of the selected plan with the header schedule.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Hosted Integer.Bridge Reduce.Ports Reduce.Cycles
open Verifier.Transcript Protocol Router

variable {shape : Spec.Shape}

section

variable {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}
  {placement : PortPlacement geometry view} {native : Memory.Bytecode.NativeConfiguration admitted}

/-- The column window is empty unless a family member deferred its terminal. -/
theorem columns_window (native : Memory.Bytecode.NativeConfiguration admitted)
    (view : TableView admitted bundle) (geometry : PortGeometry) (deferred : Bool) :
    Openings.openingProtocolSpec view deferred =
      ((tableWindows native view geometry).columns deferred).spec := by
  cases deferred <;> rfl

/-- A family claim requires column rounds when the placement extends beyond the
trace sheets. The auxiliary check adds only queries. -/
theorem LastOpening.spec_window (native : Memory.Bytecode.NativeConfiguration admitted)
    (geometry : PortGeometry) (columns families : ℕ) (opening : LastOpening view) :
    opening.spec (reductionShape admitted columns families) =
      (((tableWindows native view geometry).opening families opening.hasAuxiliary).followedBy
        .done).spec := by
  cases opening with
  | original =>
    exact congrArg (fun start : OracleProtocolSpec => start.append fun _ => OracleProtocolSpec.done)
      (columns_window native view geometry _)
  | both =>
    exact congrArg (fun start : OracleProtocolSpec => start.append fun _ => OracleProtocolSpec.done)
      (congrArg (fun start : OracleProtocolSpec => start.append fun _ => OracleProtocolSpec.done)
        (columns_window native view geometry _))

namespace MemoryClaims

variable (claims : MemoryClaims native placement) (bridge : Option (AddedColumnClaim 256))
  (integer ports : List (TensorClaim view))

/-- The cycle reduction has the added columns of the bridge, the load increment and the
shared cells, and one family claim per integer and port claim. -/
theorem reduction_window
    (shared : claims.router.cells.isSome = !(occupiedFamilies geometry).isEmpty)
    (portSize : ports.length = (tableWindows native view geometry).portCount) :
    reduceCyclesProtocolSpec view (claims.reductionShape bridge integer ports) =
      ((tableWindows native view geometry).reduction
        ((tableWindows native view geometry).added bridge.isSome)
        (integer.length + (tableWindows native view geometry).portCount)).spec := by
  unfold reductionShape
  rw [added_count _ _ shared, List.length_append, portSize]
  rfl

/-- The family count and sheet growth determine the column window. The opening
also specifies whether to check auxiliary queries. -/
theorem opening_window (opening : LastOpening view)
    (portSize : ports.length = (tableWindows native view geometry).portCount) :
    opening.spec (claims.reductionShape bridge integer ports) =
      (((tableWindows native view geometry).opening
        (integer.length + (tableWindows native view geometry).portCount)
        opening.hasAuxiliary).followedBy .done).spec := by
  unfold reductionShape
  rw [List.length_append, portSize]
  exact LastOpening.spec_window native geometry _ _ opening

end MemoryClaims

end

namespace NoRecords

variable (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3)

/-- With no record member the bytecode batch hosts the planned port windows. -/
theorem bytecode_window :
    OracleProtocolSpec.challenge (Fin (host inst mask).batch.coefficientCount → F128)
        (host inst mask).batch.afterCoefficientsSpec =
      ((windows inst).bytecode []).spec := by
  unfold NativeWindows.bytecode
  dsimp only [windows, tableWindows, Moves.batch]
  rw [← port_windows_eq (placement inst)]
  rfl

/-- The router supplies shared cells exactly for the occupied links. -/
theorem shared (slots : SlotOutput inst) (cycles : CycleOutput inst) (read : ReadOutput inst)
    (value : ValueOutput inst) :
    (claims inst slots cycles read value).router.cells.isSome =
      !(occupiedFamilies (geometry inst)).isEmpty :=
  router_shared (cycleInput inst slots) _ _ _ _

/-- One port claim per endpoint of each occupied family. -/
theorem port_size (claims : MemoryClaims (nativeConfiguration inst) (placement inst))
    (output : (host inst mask).batch.Output) :
    (tensors inst mask claims output).length = (windows inst).portCount :=
  port_count (placement inst) _ _ 0 _

/-- Without an M reservation, the native windows agree with the header schedule. -/
theorem script_window (selected : shape.bitzPlan = none) :
    (windows inst).empty.spec = remainingSpec shape mask := by
  have same := table_windows_eq (native_rows inst) (traceView shape (nativeContext inst))
    rfl rfl rfl ⟨inst⟩
  unfold remainingSpec headerMoves
  rw [dite_eq_left (show Nonempty (Spec.Instance shape) from ⟨inst⟩)]
  split
  · unfold windows view geometry
    rw [same]
    rfl
  · rename_i _ present
    cases selected.symm.trans present

end NoRecords

namespace Registration

variable {inst : Spec.Instance shape} {bundle : OracleBundle} (reg : Registration inst bundle)
  (live : LivePlan inst) (coverage : reg.Coverage) (record : SlotRecord reg.view)
  (cycles : reg.CycleOutput coverage record) (prepared : reg.Prepared) (read : reg.ReadOutput)
  (value : reg.ValueOutput) (output : (reg.bytecodeHost coverage record prepared).batch.Output)

/-- The certificate and the column reads share one draw. -/
theorem preparation_window :
    Ledger.sharedRecordProtocolSpec reg.view reg.certificate reg.reads.length =
      reg.records.preparation.spec :=
  preparation_eq reg.view reg.certificate reg.reads reg.endpoints

/-- The record member precedes the planned port windows even at zero rounds. -/
theorem bytecode_window :
    OracleProtocolSpec.challenge
        (Fin (reg.bytecodeHost coverage record prepared).batch.coefficientCount → F128)
        (reg.bytecodeHost coverage record prepared).batch.afterCoefficientsSpec =
      (reg.windows.bytecode [reg.records.member]).spec := by
  dsimp only [NativeWindows.bytecode, Moves.batch, Registration.windows, Registration.records,
    Registration.geometry, tableWindows]
  rw [← port_windows_eq reg.placement,
    ← record_window reg.view reg.certificate reg.reads reg.endpoints]
  rfl

/-- The router supplies shared cells exactly for the occupied links. -/
theorem shared :
    (reg.claims coverage record cycles read value).router.cells.isSome =
      !(occupiedFamilies reg.geometry).isEmpty :=
  router_shared _ _ _ _ _

/-- The gather reads add a column claim exactly when there is at least one read. -/
theorem column_present :
    (reg.projected coverage record cycles prepared read value).2.isSome =
      if reg.records.reads = 0 then false else true := by
  show (bridgeColumnClaim reg.reads.get _ _ _).isSome =
    if reg.reads.length = 0 then false else true
  unfold bridgeColumnClaim
  split <;> rfl

/-- The pointer claims number the direct and mirror reads plus one. -/
theorem integer_size :
    (reg.integer live coverage record prepared output).length =
      reg.records.mirrors + 1 + reg.records.advice := by
  simp only [Registration.integer, List.length_append, List.length_map]
  show (List.ofFn ((reg.bytecodeHost coverage record prepared).finish output)).length +
    reg.endpoints.advice.length = _
  rw [List.length_ofFn]
  change reg.certificate.mirrorCount + 1 + reg.endpoints.advice.length = _
  rw [mirror_count reg.view reg.certificate reg.reads reg.endpoints]
  rfl

/-- One port claim per endpoint of each occupied family. -/
theorem port_size :
    (reg.tensors coverage record cycles prepared read value output).length =
      reg.windows.portCount :=
  port_count reg.placement _ _ 1 _

/-- The cycle reduction of the registered claims uses the windows of the registered widths. -/
theorem reduction_window :
    reduceCyclesProtocolSpec (committedTable reg.view)
        ((reg.claims coverage record cycles read value).reductionShape
          (reg.projected coverage record cycles prepared read value).2
          (reg.integer live coverage record prepared output)
          (reg.tensors coverage record cycles prepared read value output)) =
      (reg.windows.reduction (reg.windows.added (if reg.records.reads = 0 then false else true))
        (reg.records.mirrors + 1 + reg.records.advice + reg.windows.portCount)).spec := by
  rw [← reg.column_present coverage record cycles prepared read value,
    ← reg.integer_size live coverage record prepared output]
  exact MemoryClaims.reduction_window _ _ _ _ (reg.shared coverage record cycles read value)
    (reg.port_size coverage record cycles prepared read value output)

/-- The registered opening counts both M and port claims when testing for a deferred
family check. The auxiliary flag is independent of sheet growth. -/
theorem opening_window :
    reg.opening.spec ((reg.claims coverage record cycles read value).reductionShape
        (reg.projected coverage record cycles prepared read value).2
        (reg.integer live coverage record prepared output)
        (reg.tensors coverage record cycles prepared read value output)) =
      ((reg.windows.opening (reg.records.mirrors + 1 + reg.records.advice + reg.windows.portCount)
        reg.opening.hasAuxiliary).followedBy .done).spec := by
  rw [← reg.integer_size live coverage record prepared output]
  exact MemoryClaims.opening_window _ _ _ _ reg.opening
    (reg.port_size coverage record cycles prepared read value output)

end Registration

namespace LivePlan

open Integer.Records

variable {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The joint outer batch hosts the sparse windows of the recovered plan. -/
theorem outer_window {bundle : OracleBundle} {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :
    OracleProtocolSpec.challenge (Fin (6 + view.logT) → F128)
        (hostProtocolSpec (outerShape view.logT) (live.members split prologue).shapes) =
      ((headerWindows shape ⟨inst⟩).outer (sparseWindows live.sparse.shape)).spec := by
  have native : tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore) = headerWindows shape ⟨inst⟩ :=
    table_windows_eq matched.native (committedTable view) rfl matched.sheets
      (live.geometry_eq matched) ⟨inst⟩
  rw [← native, ← live.member_windows split prologue]
  rfl

/-- Registration at any joint outer report uses the record windows of the header. -/
theorem registered_window {bundle : OracleBundle} {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view)
    (certificate : PointerCertificateView view) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (auxiliary : Bool) (branch : ∀ result, (opening view result).hasAuxiliary = auxiliary)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    let registration := live.registration view matched certificate split prologue opening result
    (registration.windows.registered registration.records
        registration.opening.hasAuxiliary).spec =
      ((headerWindows shape ⟨inst⟩).registered (recordWindows shape live.integer live.sparse)
        auxiliary).spec := by
  intro registration
  have native : tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore) = headerWindows shape ⟨inst⟩ :=
    table_windows_eq matched.native (committedTable view) rfl matched.sheets
      (live.geometry_eq matched) ⟨inst⟩
  have orderExists := live.order_exists matched split prologue result
  have records := live.record_windows matched split prologue result orderExists.choose
    orderExists.choose_spec.1 (Classical.choice orderExists.choose_spec.2.2)
  rw [← native, ← records, ← branch result]
  rfl

/-- The sparse draw has the count of the recovered plan for every split. -/
theorem prologue_window (split : live.front.stage.Split) :
    sparseDrawProtocolSpec (live.front.stage.sparseShape split).drawCount =
      (Moves.batch (sparseDrawProtocolSpec live.sparse.shape.drawCount)).spec := by
  rw [live.split_shape split]
  rfl

/-- The fixed prime and the logical argument of a single-level plan. -/
theorem single_fixed_window (prime : live.plan.prime = .fixed) :
    live.front.stage.singleProtocolSpec
        (Integer.bitzFrontProtocolSpec (fixedSource live.plan.rank) live.front.stage.plan.system) =
      (frontMoves live.plan live.sparse live.valid.bounded false).spec := by
  simp only [frontMoves, modularMoves, prime]
  rfl

/-- The sampled prime and the logical argument of a single-level plan. -/
theorem single_sampled_window {choice : Fin 5} (prime : live.plan.prime = .sampled choice) :
    live.front.stage.singleProtocolSpec
        (Integer.idealBitzFrontProtocolSpec (idealInterval live.plan.rank choice)
          live.front.stage.plan.system) =
      (frontMoves live.plan live.sparse live.valid.bounded false).spec := by
  simp only [frontMoves, modularMoves, prime]
  rfl

/-- The fixed prime and the payload commitment of a multilevel plan. -/
theorem multiple_fixed_window (prime : live.plan.prime = .fixed) :
    Integer.configuredProtocolSpec live.front.stage.levels live.front.stage.sources
        (Integer.bitzFrontProtocolSpec (fixedSource live.plan.rank) live.front.stage.plan.system) =
      (frontMoves live.plan live.sparse live.valid.bounded true).spec := by
  simp only [frontMoves, modularMoves, prime]
  rfl

/-- The sampled prime and the payload commitment of a multilevel plan. -/
theorem multiple_sampled_window {choice : Fin 5}
    (prime : live.plan.prime = .sampled choice) :
    Integer.configuredProtocolSpec live.front.stage.levels live.front.stage.sources
        (Integer.idealBitzFrontProtocolSpec (idealInterval live.plan.rank choice)
          live.front.stage.plan.system) =
      (frontMoves live.plan live.sparse live.valid.bounded true).spec := by
  simp only [frontMoves, modularMoves, prime]
  rfl

/-- A single-level plan has no payload commitment and no auxiliary opening. -/
theorem single_window (single : live.front.levels.nonterminalCount = 0) :
    (live.levelMoves false).spec =
      (liveMoves shape ⟨inst⟩ live.plan live.integer live.sparse live.valid.bounded).spec := by
  have one : live.sparse.schedule.nonterminalCount = 0 := single
  unfold liveMoves
  dsimp only
  rw [ite_eq_left one]
  rfl

/-- A multilevel plan commits the payload and opens the auxiliary partials. -/
theorem multiple_window (multiple : live.front.levels.nonterminalCount ≠ 0) :
    (live.levelMoves true).spec =
      (liveMoves shape ⟨inst⟩ live.plan live.integer live.sparse live.valid.bounded).spec := by
  have many : live.sparse.schedule.nonterminalCount ≠ 0 := multiple
  unfold liveMoves
  dsimp only
  rw [ite_eq_right many]
  rfl

end LivePlan

/-- The schedule for the reserved M ranks agrees with the header schedule. -/
theorem live_window (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3)
    (plan : Spec.BitzPlan) (selected : shape.bitzPlan = some plan) :
    let live := livePlan inst mask plan selected
    (liveMoves shape ⟨inst⟩ live.plan live.integer live.sparse live.valid.bounded).spec =
      remainingSpec shape mask := by
  intro live
  unfold remainingSpec headerMoves
  rw [dite_eq_left (show Nonempty (Spec.Instance shape) from ⟨inst⟩)]
  split
  · rename_i absent
    cases selected.symm.trans absent
  · rename_i other present
    obtain rfl := Option.some.inj (selected.symm.trans present)
    rfl

end BinaryJoltQed.Piop.Composition
