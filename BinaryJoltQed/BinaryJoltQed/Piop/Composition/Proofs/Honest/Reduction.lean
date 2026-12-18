import BinaryJoltQed.Piop.Composition.Proofs.Honest.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Memory
import BinaryJoltQed.Piop.Composition.Defs.Reduction
import BinaryJoltQed.Piop.Openings.Proofs.Security
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Refinement
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security

/-!
# Honest memory reports and the last opening

The read and value batches preserve the original sheets. The cycle reduction
combines their native claims with the additional columns and tensor claims.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM Spec Ledger

open OracleComp Reduce.Cycles Openings
open private runHost projectHost from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security

variable {bundle : OracleBundle}
variable {admitted : Verifier.Admitted} {view : TableView admitted bundle}
  {batchShape : BatchShape admitted}

/-- The column query agrees with the commitment and any pending partials open on the same data. -/
def LastOpening.Holds (data : bundle.Data) : LastOpening view → Prop
  | .original access => access.Agrees
  | .both access claim auxiliary => access.Agrees ∧
      ∀ low, (auxiliarySlot _).I.answer (auxiliary.f data) (low, claim.highPoint) =
        claim.partials low

/-- True cycle outputs and the pending partials suffice for either sequence of final queries. -/
private theorem LastOpening.complete {opening : LastOpening view} {data : bundle.Data}
    (valid : opening.Holds data) (output : CyclesOutput view batchShape)
    (reported : (output, data) ∈ outputLanguage view batchShape) :
    (opening.run batchShape output).CompleteAt data := by
  cases opening with
  | original access =>
    have perfect := perfect_of_complete (configured_opening_complete view batchShape access valid)
    refine Batches.complete_step fun o ho => ⟨?_, Batches.complete_finish _⟩
    exact (perfect (output, data) () reported o ho).1
  | both access claim auxiliary =>
    have perfect := perfect_of_complete
      (opening_with_auxiliary_complete view batchShape access id auxiliary valid.1)
    refine Batches.complete_step fun o ho => ⟨?_, Batches.complete_finish _⟩
    exact (perfect ((claim, output), data) () ⟨reported, valid.2⟩ o ho).1

/-- Projecting the family context out of the host preserves the entire commitment bundle. -/
private theorem reduction_preserves_data (input : ConfiguredInput view batchShape)
    (data : bundle.Data) :
    ∀ o ∈ support ((reduceCycles view batchShape input).jointRunAux () data true),
      o.2.1.1.2 = data := by
  intro o ho
  change o ∈ support ((Choreo.challenge (MemberCoefficients batchShape)
    (fun c => (runHost input c).bind (projectHost input c))).jointRunAux () data true) at ho
  simp only [Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho
  obtain ⟨c, _, result, supported, rfl⟩ := ho
  obtain ⟨first, hf, last, hl, he⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => OracleProtocolSpec.done) (runHost input c) (fun _ => projectHost input c)
    () data true result supported
  unfold runHost hostedBatch at hf
  rw [Choreo.jointRunAux_mapBundle] at hf
  let context : (HostOracle view (familySize batchShape)).Data :=
    (data, input.family, c.2.2.2.2)
  have kept : first.2.1.1.2 = context := by
    let native := nativePart view batchShape input c
    let members := familyMembers view batchShape
    let claims := hostClaims view batchShape input c
    rw [Choreo.jointRunAux_claim_eq_evalClaim (Hosted.hostProtocol native members claims)
      () context true first hf]
    exact host_data native members claims context first.1
  rw [kept, projectHost, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at hl
  subst last
  rw [he]
  rfl

/-- The cycle reduction establishes the opening claims without changing the auxiliary oracle. -/
private theorem reduction_complete (input : ConfiguredInput view batchShape)
    (opening : LastOpening view) (data : bundle.Data)
    (claims : InputClaimsHold view batchShape input data) (valid : opening.Holds data) :
    (Batches.applyBatch (reduceCycles view batchShape) input (PhaseMap.hosted .reduceCycles 2)
      (fun output => opening.run batchShape output)).CompleteAt data := by
  have perfect := perfect_of_complete (reduceCycles_complete view batchShape)
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, reported⟩ := perfect (input, data) () claims o ho
  refine ⟨accepted, LastOpening.complete ?_ _ reported⟩
  rw [reduction_preserves_data input data o ho]
  exact valid

open Verifier.Transcript Memory Reduce.Ports

/-- Regard a cycle input as its own upstream record without changing the order of claims. -/
private def cycleUpstream : Upstream (ConfiguredInput view batchShape) view batchShape where
  values input :=
    let base := input.base
    let claims := base.claims
    ⟨base.x, base.r₃, claims.variantBits, claims.posRa0, claims.posRa1, claims.shouldBranch,
      base.r₄, base.aRam, claims.ramRaRead, base.r₅, claims.ramRaVal, claims.inc, base.aBc,
      claims.addressClaim⟩
  folds input := input.base.folds
  added input := input.added
  family input := input.family

/-- The one-hot chunks make every mirror residual vanish at the router and digit points. -/
private theorem cycle_claims (input : ConfiguredInput view batchShape) (data : bundle.Data)
    (native : CanonicalClaimsHold input.base (fun j => sheetZero (view.traceRow data j)))
    (chunks : Protocol.ChunksOneHot admitted.widths (fun j => sheetZero (view.traceRow data j)))
    (columns : ∀ i, (input.added i).value =
      ∑ j, Protocol.eq (pointOf input.base.r₃) (Protocol.bits j) *
        ∑ y, (input.added i).columnWeight y * view.traceRow data j y)
    (family : ∀ i, (input.family i).value =
      ∑ j, ∑ z, (input.family i).weight j z * view.cells data j z) :
    InputClaimsHold view batchShape input data := by
  refine (reduceCycles_input_claims_iff view batchShape cycleUpstream input data).mpr
    ⟨native, columns, family, ?_⟩
  intro k
  rw [(Protocol.chunksOneHot_iff_mirrorResidual _ _).mp chunks, map_zero]

/-- Extending the column weights by zero reads the same 256 cells on sheet zero. -/
private theorem column_sum {width : ℕ} (size : width = 256)
    (claim : AddedColumnClaim 256) (row : Fin width → F128) :
    (∑ y : Fin width, (if h : y.val < 256 then claim.columnWeight ⟨y, h⟩ else 0) * row y) =
      ∑ y, claim.columnWeight y * sheetZero row y := by
  subst width
  refine Finset.sum_congr rfl fun y _ => ?_
  simp only [sheetZero, dite_eq_left y.isLt]

variable {geometry : PortGeometry} {placement : PortPlacement geometry view}
  {native : Bytecode.NativeConfiguration admitted}

/-- The joint family includes the integer claims first and the port claims second. -/
theorem MemoryClaims.complete_reduction (claims : MemoryClaims native placement)
    {occupancy : Bytecode.Occupancy} (output : Bytecode.ConfiguredOutput admitted native occupancy)
    (bridge : Option (AddedColumnClaim 256)) (integer ports : List (TensorClaim view))
    (opening : LastOpening view) (data : bundle.Data)
    (size : view.logTraceSheets = 0)
    (canonical : CanonicalClaimsHold (claims.nativeInput output)
      (fun j => sheetZero (view.traceRow data j)))
    (chunks : Protocol.ChunksOneHot admitted.widths (fun j => sheetZero (view.traceRow data j)))
    (columns : ∀ c ∈ addedColumns claims.router bridge, c.value =
      ∑ j, Protocol.eq claims.router.cycle (Protocol.bits j) *
        ∑ y, c.columnWeight y * sheetZero (view.traceRow data j) y)
    (family : ∀ c ∈ integer ++ ports, c.value =
      ∑ j, ∑ z, c.weight j z * view.cells data j z)
    (valid : opening.Holds data) :
    (claims.reduction output bridge integer ports opening).CompleteAt data := by
  unfold MemoryClaims.reduction
  extract_lets added families shape input
  refine reduction_complete input opening data (cycle_claims input data canonical chunks ?_ ?_) valid
  · intro i
    have width : view.traceColumns = 256 := by simp [TableView.traceColumns, size]
    have cycle : pointOf input.base.r₃ = claims.router.cycle := by
      funext j
      change (Vector.ofFn claims.router.cycle)[j] = _
      simp
    rw [cycle]
    refine (columns (added.get i) (added.get_mem i)).trans ?_
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    exact (column_sum width (added.get i) (view.traceRow data j)).symm
  · intro i
    have count : familySize shape = families.length := by
      simp only [shape, reductionShape, familySize]
      split <;> simp_all only [Option.getD_none, Option.getD_some]
    exact family _ (families.get_mem (Fin.cast count i))

/-- The memory continuation can use both reports at their original shared slot point. -/
theorem memory_complete (trace : bundle.Data → BitTable admitted)
    (router : RouterClaims admitted geometry) (rest : MemoryClaims native placement → Batches bundle)
    (data : bundle.Data)
    (same : (valueTables native placement).trace data = fieldTable (trace data))
    (valid : (router.readInput native, data) ∈ Read.configuredInputLanguage (readConfig native)
      bundle trace (memoryPlan geometry) (readHooks native placement))
    (continueWith : ∀ claims : MemoryClaims native placement,
      claims.router = router →
      claims.reads.p = (fun index => router.slot (Fin.castLE (by decide) index)) →
      (claims.read, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle trace
        (memoryPlan geometry) (readHooks native placement) →
      (Value.pendingOutput (valueView native placement router) (claims.reads, claims.value), data) ∈
        Value.outputLanguage (valueTables native placement) →
      (rest claims).CompleteAt data) :
    (memory native placement trace router rest).CompleteAt data := by
  unfold memory
  extract_lets
  refine Batches.complete_step fun first hf => ?_
  obtain ⟨accepted, kept, point, reads⟩ :=
    memory_read_honest native placement trace router data valid first hf
  refine ⟨accepted, ?_⟩
  rw [kept]
  refine Batches.complete_step fun second hs => ?_
  obtain ⟨accepted, kept, _, values⟩ :=
    memory_value_honest native placement trace router data _ same point reads second hs
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact continueWith ⟨router, first.2.1.1.1, second.2.1.1.1.2⟩ rfl point reads values

end BinaryJoltQed.Piop.Composition
