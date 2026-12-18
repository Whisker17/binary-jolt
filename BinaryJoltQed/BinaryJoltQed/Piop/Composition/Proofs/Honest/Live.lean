import BinaryJoltQed.Piop.Composition.Proofs.Honest.Arithmetic
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Coverage
import BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveOuter
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Suffix
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Tensors
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces

/-!
# Completeness of the live integer branch

The original sheets supply every registered read. A multilevel front also keeps
the auxiliary payload and checks its partials from the joint outer report.
-/

namespace BinaryJoltQed.Piop.Composition.LivePlan

open Interactive Integer Integer.Bridge Integer.Records Hosted Reduce.Cycles Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  (live : LivePlan inst)

/-- On the original bundle the bridge numbers every committed cell as in the native opening. -/
private theorem original_table {admitted : Verifier.Admitted}
    (table : TableView admitted (original shape)) (first : table.logTraceSheets = 0)
    (size : table.logCommittedSheets = shape.placement.logSheets)
    (reads : ∀ data j z, table.cells data j z =
      if cell (shape := shape) data j z then 1 else 0) :
    table = traceView shape admitted := by
  obtain ⟨trace, sheets, fits, cells⟩ := table
  change trace = 0 at first
  change sheets = shape.placement.logSheets at size
  subst trace sheets
  have same : cells = (traceView shape admitted).cells := by
    funext data j z
    exact reads data j z
  rw [same]
  rfl

-- The registered view and the sparse host use dependent types indexed by the same report.
set_option maxHeartbeats 1000000 in
/-- Register the native endpoints in the prepared order and open advice on the original sheets. -/
private theorem outer_bridge_complete {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (data : bundle.Data) (honest : HonestProverInput inst (read data))
    (unchanged : (extend data).1 = read data)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (opens : ∀ result, (∀ pending, live.front.stage.pendingOpening
        (nativeShape := outerShape view.logT) split (live.members split prologue) result =
          some pending → pending.Holds (extend data).2) →
      (opening view result).Holds data) :
    (live.outerWithBridge view matched certificate extend split prologue opening).CompleteAt data := by
  unfold outerWithBridge
  extract_lets placement batch tables
  have native := honest.nativeChecks live.mask matched.native (view.trace data)
    (matched.commitment.trace data)
  have lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (tables.witness view.straddleLoad data) row cycle = 0 := by
    unfold tables
    rw [matched.records, matched.load]
    exact native.lanes
  refine live.outer_complete tables view.straddleLoad data extend split prologue lanes valid ?_ ?_
  · rw [unchanged]
    exact (live.arithmetic_input honest).2
  intro stage members draws result slots endpoints pending
  rw [unchanged] at endpoints
  let existsOrder := live.order_exists matched split prologue result
  let order := Classical.choice existsOrder.choose_spec.2.2
  have coverage := live.coverage_input matched data honest split (stage.sparseShape split)
    draws batch (nativeShape := outerShape view.logT) result existsOrder.choose order endpoints
  have advice := live.advice_tensors matched data split (stage.sparseShape split)
    draws batch (nativeShape := outerShape view.logT) result endpoints
  have rectangles := port_rectangles (view := committedTable view) matched.native matched.sheets
    (live.geometry_eq matched)
  let claims := stage.endpoints (nativeShape := outerShape view.logT) split
    (stage.sparseShape split) draws batch result
  let input := slotInput (domain := ⟨view.logT⟩) (shapes := batch.shapes) result
  exact live.registered_complete order.registeredView (live.registered_matches matched order)
    placement rectangles ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩
    existsOrder.choose.reads claims input (opening view result) data honest
    (registered_reads order) coverage slots advice (opens result pending)

/-- The prologue prepares the same bridge on the original projection of either bundle. -/
private theorem after_prologue_complete (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (data : bundle.Data) (honest : HonestProverInput inst (read data))
    (unchanged : (extend data).1 = read data)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (opens : ∀ view : BridgeView bundle, live.Matches read view → ∀ result,
      (∀ pending, live.front.stage.pendingOpening (nativeShape := outerShape view.logT) split
        (live.members split prologue) result = some pending → pending.Holds (extend data).2) →
      (opening view result).Holds data) :
    (live.afterPrologue read extend split prologue opening).CompleteAt data :=
  live.outer_bridge_complete (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split prologue opening data honest unchanged valid
    (opens _ (live.bridge_matches read))

-- The two arithmetic continuations specialize the same bridge at different oracle bundles.
set_option maxHeartbeats 800000 in
/-- Both exponent schedules finish with the openings authenticated by their outer report. -/
theorem complete {sheets : Witness shape} (honest : HonestProverInput inst sheets) :
    live.batches.CompleteAt sheets := by
  have input := (live.arithmetic_input honest).1
  unfold batches
  dsimp only
  refine live.arithmetic_complete _ _ sheets input ?_ ?_
  · intro _ split prologue valid
    refine live.after_prologue_complete (bundle := original shape) id
      (fun data => (data, fun _ => false)) split prologue _ sheets honest rfl valid ?_
    intro view matched _ _
    change (originalAccess (committedTable view)).Agrees
    have same := original_table (shape := shape) (committedTable view) rfl matched.sheets
      (fun data j z => congrArg boolField (matched.cells data j z))
    rw [same]
    exact original_agrees view.bytecode matched.native
  · intro multiple split prologue payload valid
    refine live.after_prologue_complete (bundle := live.front.stage.extended) Prod.fst id
      split prologue _ (sheets, payload) honest rfl valid ?_
    intro view matched result pending
    have present := live.auxiliary_present multiple split prologue
      (nativeShape := outerShape view.logT) result
    have report := pending _ (Option.some_get (Option.isSome_iff_exists.mpr present)).symm
    exact ⟨extended_agrees live view matched, partial_answers report⟩

end BinaryJoltQed.Piop.Composition.LivePlan
