import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Input
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1

/-!
# From the placed slot folds to the checked cycle input

The slot and cycle polynomials use the same per-cycle products. The placement bounds
every decoded cycle index, even before a one-hot check. On live ranks the remaining
row condition is agreement with the trace on kind and address.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)
open EvalContext (mleAt)
open private cycle_sum selector_product from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open Integer.Bridge.AdapterProofs
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

namespace Native

private theorem families_eq {bundle : OracleBundle} (g : PortGeometry)
    (lo st : Option (Join.CrossingGather bundle))
    (hl : ∀ c ∈ lo, c.family = .load) (hs : ∀ c ∈ st, c.family = .store)
    (order : (lo.toList ++ st.toList).map (·.family) = occupiedFamilies g)
    (dim : ∀ c ∈ lo.toList ++ st.toList, c.table.logRecords = g.recordBits c.family) :
    Join.Families.crossingOnly lo st = cycleFamilies g false := by
  cases lo <;> cases st <;>
    cases h₁ : g.occupied .load <;> cases h₂ : g.occupied .store <;>
      simp_all [occupiedFamilies, List.filter_cons, Join.Families.crossingOnly, cycleFamilies,
        crossingLinks]

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (plan : Native oracles placement)

/-- The admitted layout fixes the native wire and the crossing draw, including the case
that only the store has reserved ranks. -/
theorem families : plan.host.families = cycleFamilies (portGeometry placement.frame)
    placement.frame.placement.integer.isSome := by
  rw [plan.absent]
  exact families_eq _ plan.load plan.store plan.loadKind plan.storeKind plan.layout.1
    (fun c hc => (plan.layout.2 c hc).2.2)

/-- The cycle source uses the original placement, including its growth sheets. -/
def source : CycleSource plan.host placement where
  contract _ _ _ := ⟨rfl, rfl, rfl⟩
  native := plan.program
  configuration := plan.configuration
  families := plan.families
  layout := plan.layout

/-- Interpolation commutes with summing the weighted source-selector products of the
decoded rows. In particular the RAM factor uses the committed store increments. -/
theorem fold (slots : Router.Slots.Output ⟨admitted.logT⟩) (data : oracles.bundle.Data)
    (router : Protocol.Router) :
    plan.source.routing.foldValue data slots.input.cyclePoint slots.claims.slotPoint router =
      let z := plan.program.configuration.zicclsm
      let x := fun i => slots.claims.slotPoint (Router.Slots.sourceSlot z router i)
      let y := fun i => slots.claims.slotPoint (Router.Slots.selectSlot router i)
      let bits := fieldTable (plan.trace data)
      let src := Constraints.Run.Epoch1.source admitted.widths bits (plan.rows data)
        plan.program.pub z ((portGeometry placement.frame).occupied .load) router.toLane
      ∑ j, Router.Slots.cycleWeight slots.input.cyclePoint j *
        mleAt x (fun i => src i j) *
        mleAt y (fun i => Tables.select admitted.widths bits plan.program.pub router.toLane i j) := by
  unfold Router.Slots.NativeRouting.foldValue
  rw [Router.Slots.eval_two_blocks]
  exact Router.Slots.fold_product _ _ (Router.Slots.cycleWeight slots.input.cyclePoint)
    (Constraints.Run.Epoch1.source admitted.widths (fieldTable (plan.trace data))
      (plan.rows data) plan.program.pub plan.program.configuration.zicclsm
      ((portGeometry placement.frame).occupied .load) router.toLane)
    (Tables.select admitted.widths (fieldTable (plan.trace data)) plan.program.pub router.toLane)

open CPoly in
/-- Each of the five degree-five products sums to its slot fold. This identity holds at
every link draw and uses no assumption about pending link targets. -/
theorem routers_input (linked : LinkedStatement plan.host.Statement plan.host.phase)
    (data : oracles.bundle.Data)
    (reported : (Join.slotOutput (exit := plan.host.exit) plan.registered.gathers
      linked.statement, data) ∈ Router.Slots.outputLanguage plan.source.routing) :
    (linked, data) ∈ plan.routers.toMemberBatch.inputLanguage := by
  intro index
  let slots := Join.slotOutput (domain := ⟨admitted.logT⟩) (exit := plan.host.exit)
    plan.registered.gathers linked.statement
  let router := memberCatalogueRouter index
  let col := plan.factors (plan.input linked.statement) index data
  have claim : slots.claims.folds router =
      plan.source.routing.foldValue data slots.input.cyclePoint slots.claims.slotPoint router :=
    reported router
  change (∑ v : Fin admitted.logT → Fin 2,
    (Router.Cycles.cycleProduct (FixedCycleCoordinates.initial admitted) col).eval
      (![0, 1] ∘ v)) = slots.claims.folds router
  rw [cycle_sum, claim, plan.fold]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fin.prod_univ_five]
  let sel := selectors plan.program slots.claims.slotPoint (plan.trace data) router.toLane
  change col 0 j * col 1 j * sel 0 j * sel 1 j * sel 2 j =
    col 0 j * col 1 j * mleAt (fun i => slots.claims.slotPoint (router.toLane.selectSlot i))
      (fun a => Tables.select admitted.widths (fieldTable (plan.trace data))
        plan.program.pub router.toLane a j)
  rw [selector_product plan.program]
  simp only [sel, mul_assoc]

/-- No Keccak flags or bigint classes add a port link on this branch. The crossing links
are separate members after the optional join. -/
theorem portPair_input (output : plan.Statement) (data : oracles.bundle.Data)
    (reported : (Join.slotOutput plan.registered.gathers output, data) ∈
      Router.Slots.outputLanguage plan.source.routing)
    (linked : LinkedStatement plan.host.Statement plan.host.phase)
    (same : linked.statement = output) :
    (linked, data) ∈ plan.host.portPair.inputLanguage := by
  subst output
  let P (a : F128) (m : CycleMember admitted oracles.bundle) :=
    ((a, FixedCycleCoordinates.initial admitted), data) ∈ m.toSummand.language ![0, 1] admitted.logT
  exact (forall_append P (plan.routers.claim linked) (plan.host.portLinks.claim linked)
    (plan.routers.member linked) (plan.host.portLinks.member linked)).mpr
      ⟨plan.routers_input linked data reported, fun i => Fin.elim0 i⟩

private def digit (read : Spec.PointerIndicator → Bool) (shift width : ℕ) : ℕ :=
  match (Spec.digitChoices shift width).find? read with
  | none => 0
  | some d => d.value * 2 ^ d.shift

private theorem digit_bound (read : Spec.PointerIndicator → Bool) (shift width : ℕ) :
    digit read shift width + 2 ^ shift ≤ 2 ^ (shift + width) := by
  unfold digit
  cases h : (Spec.digitChoices shift width).find? read with
  | none =>
    simp only [Nat.zero_add]
    exact Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ _)
  | some d =>
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp (List.mem_of_find?_eq_some h)
    have bound := List.mem_range.mp hi
    unfold Layout.indicators at bound
    change (i + 1) * 2 ^ shift + 2 ^ shift ≤ 2 ^ (shift + width)
    rw [← Nat.succ_mul, pow_add, Nat.mul_comm (2 ^ shift)]
    exact Nat.mul_le_mul_right _ (by omega)

private theorem digits_bound (read : Spec.PointerIndicator → Bool) (widths : List ℕ)
    (shift : ℕ) :
    (widths.zipIdx.map fun wi =>
      digit read (shift + (widths.take wi.2).sum) wi.1).sum + 2 ^ shift ≤
        2 ^ (shift + widths.sum) := by
  induction widths generalizing shift with
  | nil => simp
  | cons w ws ih =>
    simp only [List.zipIdx_cons, List.zipIdx_succ, List.map_cons, List.map_map,
      Function.comp_def, List.take_zero, List.sum_nil, List.sum_cons, Nat.add_zero,
      List.take_succ_cons, ← Nat.add_assoc]
    rw [Nat.add_comm (digit read shift w), Nat.add_assoc]
    exact le_trans (Nat.add_le_add_left (digit_bound read shift w) _) (ih (shift + w))

/-- Even on malformed digits the decoder picks at most one nonzero value per digit.
This bound alone makes no claim about the one-hot checks. -/
theorem cycle_bound (data : oracles.bundle.Data) (family : StraddleFamily) (i : ℕ) :
    ((plan.tables data family).table.row i).cycle < 2 ^ admitted.logT := by
  let read := fun d => placement.frame.readRecord (placement.witness data)
    (.crossing (.cycle family i d))
  have h := digits_bound read (Spec.straddleWidths placement.frame.logT) 0
  simp only [Nat.zero_add, pow_zero, Spec.straddleSum] at h
  change Spec.readPointer (Spec.straddleWidths placement.frame.logT) read < 2 ^ admitted.logT
  rw [← placement.trace, Spec.readPointer, Spec.pointerIndicators, List.map_map]
  exact h

/-- Admission bounds the two reserved tables independently of the sheet contents. -/
theorem valid (data : oracles.bundle.Data) (family : StraddleFamily) :
    (plan.tables data family).table.Valid :=
  ⟨placement.frame.census_live_le_ranks family, placement.frame.ranks_le_pow family⟩

/-- At every live pointer the trace supplies the class code and lifted relative address.
Both columns are read at the slot point used in the record target. -/
def KeysAgree (output : plan.Statement) (data : oracles.bundle.Data) : Prop :=
  ∀ family ∈ occupiedFamilies (portGeometry placement.frame),
    let table := (plan.tables data family).table
    let b := EvalContext.slice (plan.input output).slotPoint 0 6
    ∀ i < table.census.live,
      let j : Fin (2 ^ admitted.logT) := ⟨(table.row i).cycle, plan.cycle_bound data family i⟩
      Tables.fetch admitted.widths (fieldTable (plan.trace data))
        (Memory.Bytecode.straddleRowTable plan.program) j = table.recordCode i ∧
      addressValue admitted.widths b (plan.trace data j) = table.recordAddress b i

/-- The actual slot claims and the live key matches suffice for the full checked input.
The conclusion includes the split check, before the cycle protocol draws its challenges. -/
theorem input_of_slots (output : plan.Statement) (data : oracles.bundle.Data)
    (honest : (output, data) ∈ Router.Slots.Virtual.configuredHonestOutputLanguage
      plan.source.routing plan.host.exit plan.registered.gathers)
    (count : Counted (domain := ⟨admitted.logT⟩) (exit := plan.host.exit)
      plan.registered.gathers output)
    (agrees : plan.KeysAgree output data) :
    plan.registered.splits output = true ∧
      (plan.binding.statement output, data) ∈ configuredInputLanguage plan.host.phase
        plan.source.checkedBatch.toNativeConfiguration none := by
  obtain ⟨reported, split, joint⟩ := plan.slot_claims plan.source.routing output data honest count
  exact ⟨split, plan.source.input_of_native (plan.binding.statement output) data
    (fun f _ => plan.valid data f) (fun f _ => plan.valid data f)
    (fun f _ i _ => plan.cycle_bound data f i) agrees
    (fun linked same _ => plan.portPair_input output data reported linked same) joint⟩

end Native

namespace Original

variable {frame : Spec.Epoch1.PlacedHeader} {admitted : Admitted}
    {time : frame.logT = admitted.logT} {ram : frame.logKRam = admitted.logKRam}
    {widths : frame.widths = admitted.widths}
    (plan : Native (oracles frame admitted time) (placement frame admitted time ram widths))

/-- The original no-M script with its cycle host and slot binding fixed by the registrations. -/
def nativeScript : Batches (bundle frame) :=
  script frame admitted time ram widths plan.source plan.binding plan.absent

/-- The native factors use all and only the decoded live crossing rows in the original sheets. -/
theorem native_rows (data : frame.Sheets) :
    plan.rows data = (frame.decodeTable data .load).live ++ (frame.decodeTable data .store).live := by
  change (frame.decodeTable ((placement frame admitted time ram widths).witness data) .load).live ++
    (frame.decodeTable ((placement frame admitted time ram widths).witness data) .store).live = _
  rw [witness_eq]

end Original

end BinaryJoltQed.Piop.Composition.Epoch1
