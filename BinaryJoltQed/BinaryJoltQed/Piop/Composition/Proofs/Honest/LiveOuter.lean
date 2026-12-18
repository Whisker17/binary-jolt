import BinaryJoltQed.Piop.Composition.Proofs.Honest.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Outer
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Binding

/-!
# The joint outer report on a live integer plan

The sparse draw supplies both the member sums and the sign-extension checks.
The host reports the native slot input, every sparse endpoint and, on a
multilevel plan, the pending partials of the same payload.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Hosted Integer Integer.Records Router.Slots Verifier.Transcript

variable (stage : IntegerStage) (split : stage.Split) (data : stage.extended.Data)

/-- Correct comparisons and sign extensions supply the record checks omitted by the front. -/
private theorem sparse_claims (earlier : stage.Stage)
    (valid : ((earlier, split), data) ∈ stage.outputLanguage)
    (checks : ∀ opcode index, index < stage.plan.layout.counts opcode →
      SparseChecksHold opcode (stage.plan.recordsOf (stage.witness data.1) opcode index))
    (draws : Fin (stage.sparseShape split).drawCount → F128) :
    (stage.sparseShape split).SparseClaimsHold (stage.sparseInput split)
      (stage.sourcesForSparse (stage.sparseShape split) data) draws := by
  have before : (earlier, data) ∈ stage.beforePrologue split :=
    ⟨⟨valid.1, checks⟩, valid.2⟩
  have relations := ((prologue_input_exact stage split earlier data).mp before).2
  exact (DrawProof.relations _ (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split) data)
    (configured_routing stage split).1.valid).1 relations draws

/-- The split supplies the original values, while the host supplies the sparse and auxiliary reports. -/
private theorem outer_endpoints (earlier : stage.Stage)
    (valid : ((earlier, split), data) ∈ stage.outputLanguage)
    (draws : Fin (stage.sparseShape split).drawCount → F128)
    (batch : SparseBatch stage.extended) (native : NativeShape)
    (output : HostOutput native batch.shapes)
    (represents : batch.Represents (stage.sparseShape split) (stage.sparseInput split)
      (stage.sourcesForSparse (stage.sparseShape split)) draws)
    (claims : (stage.sparseShape split).SparseClaimsHold (stage.sparseInput split)
      (stage.sourcesForSparse (stage.sparseShape split) data) draws)
    (reported : ∀ member, output.2.2.2.1 member = (batch.members member).outputs data
      (tailPoint (batch.shapes.get member).windowLength output.1)) :
    (stage.endpoints (nativeShape := native) split (stage.sparseShape split) draws batch output).Holds
      stage.plan (stage.plan.recordsOf (stage.witness data.1)) ∧
    ∀ pending, stage.pendingOpening (nativeShape := native) split batch output = some pending →
      pending.Holds data.2 := by
  have values := (StageProof.claims_iff stage.catalogue.binding stage.levels split.query.point
    split.leaf split.coefficients split.values (stage.bits data.1)
    (stage.levels.tablesOf data.2)).mp valid.2
  constructor
  · refine (registered_endpoints_exact stage data _ (stage.sparseInput split) draws batch native
      output split rfl represents).mpr ⟨?_, fun i _ => reported i, claims.2⟩
    intro piece _
    exact congrFun (congrArg Prod.fst values) piece
  · intro pending present
    have auxiliary := auxiliary_host_endpoint stage split data draws batch native output represents
    have multiple := auxiliary.1.not.mp (by rw [present]; simp)
    obtain ⟨member, other, _, _, _, _, same, truth⟩ := auxiliary.2 (Nat.pos_of_ne_zero multiple)
    obtain rfl := Option.some.inj (present.symm.trans same)
    exact truth.mpr (reported member)

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {domain : TraceDomain} {oracles : MachineOracles domain}

-- The outer host projects the members to either the original or the extended commitment.
set_option maxHeartbeats 650000 in
/-- The continuation receives true slot, record and optional auxiliary claims on the same data. -/
theorem LivePlan.outer_complete (live : LivePlan inst)
    (tables : MachineTables oracles) (load : Bool) (data : oracles.bundle.Data)
    (extend : oracles.bundle.Data → live.front.stage.extended.Data)
    (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (tables.witness load data) row cycle = 0)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (checks : ∀ opcode index, index < live.front.stage.plan.layout.counts opcode →
      SparseChecksHold opcode
        (live.front.stage.plan.recordsOf (live.front.stage.witness (extend data).1) opcode index))
    {rest : HostOutput (outerShape domain.logT) (live.members split prologue).shapes →
      Batches oracles.bundle}
    (continueWith :
      let stage := live.front.stage
      let batch := live.members split prologue
      let draws := (stage.prologueOutput split prologue).2
      ∀ result : HostOutput (outerShape domain.logT) batch.shapes,
        (slotInput (domain := domain) (shapes := batch.shapes) result, data) ∈
          inputLanguage (NativeRouting.configured tables load) →
        (stage.endpoints (nativeShape := outerShape domain.logT) split (stage.sparseShape split)
          draws batch result).Holds stage.plan (stage.plan.recordsOf (stage.witness (extend data).1)) →
        (∀ pending, stage.pendingOpening (nativeShape := outerShape domain.logT) split batch result =
          some pending → pending.Holds (extend data).2) →
        (rest result).CompleteAt data) :
    (outer tables load (projectMembers (bundle := oracles.bundle)
      (extended := live.front.stage.extended) extend (live.members split prologue).members)
      (live.members split prologue).claims rest).CompleteAt data := by
  let stage := live.front.stage
  let draws := (stage.prologueOutput split prologue).2
  let batch := live.members split prologue
  have wellFormed := (configured_routing stage split).1.valid
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split)) draws
    wellFormed).choose_spec
  have claims := sparse_claims stage split (extend data) () valid checks draws
  have reports := outer_sparse_honest tables load data lanes (extended := stage.extended)
    extend (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) draws batch wellFormed represents claims
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, output, slots⟩ := reports o ho
  obtain ⟨endpoints, pending⟩ := outer_endpoints stage split (extend data) () valid draws batch
    (outerShape domain.logT) o.2.1.1.1 represents claims output.2.1
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact continueWith _ slots endpoints pending

/-- The high point keeps column bit seven and all the rows of the auxiliary opening. -/
theorem partial_answers {logBits : ℕ} {levels : ExponentSchedule logBits}
    {payload : levels.Payload} {pending : PendingAuxiliary levels}
    (valid : pending.Holds payload) :
    let coordinates := List.ofFn pending.columns ++ List.ofFn pending.rows
    ∀ low, (partialSlot levels).I.answer (partialTable levels payload)
      (low, fun index => coordinates.getD (7 + index.val) 0) = pending.partials low := by
  intro coordinates low
  let point := fun index : Fin levels.payloadVariables =>
    if column : index.val < 8 then pending.columns ⟨index.val, column⟩
    else if row : index.val - 8 < levels.payloadVariables - 8 then
      pending.rows ⟨index.val - 8, row⟩ else 0
  have high : (fun index : Fin (levels.payloadVariables - 7) =>
      coordinates.getD (7 + index.val) 0) = subPoint point 7 (levels.payloadVariables - 7) := by
    funext index
    have within : 7 + index.val < levels.payloadVariables := by omega
    dsimp only [coordinates, subPoint, point, List.getD]
    rw [dite_eq_left within]
    by_cases column : 7 + index.val < 8
    · rw [List.getElem?_append_left (by simpa only [List.length_ofFn] using column)]
      rw [List.getElem?_eq_getElem (by rw [List.length_ofFn]; exact column),
        List.getElem_ofFn, dite_eq_left column]
      rfl
    · have row : 7 + index.val - 8 < levels.payloadVariables - 8 := by omega
      rw [List.getElem?_append_right (by rw [List.length_ofFn]; omega)]
      simp [column, row]
  rw [high]
  unfold PendingAuxiliary.Holds at valid
  exact (congrFun valid low).symm

end BinaryJoltQed.Piop.Composition
