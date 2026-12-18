import BinaryJoltQed.Piop.Composition.Defs.Reduction
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Host
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.PortTensor

/-!
# Deferred evaluation of straddle ports

The verifier can combine the linear reads of each family before evaluating the record
and cycle points. This gives the same input, trace terminal and growth weights as one
tensor per field, with the same coefficient at every position.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Deferred

open Interactive Hosted Verifier Verifier.Transcript Cycles
open BinaryJoltQed.Protocol (EvalContext)

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
  {geometry : PortGeometry} {n : ℕ}

/-- A position in the coefficient vector. The verifier retains the M tensors and
identifies a deferred read by its family and first-use index.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::split_ordered` -/
inductive Position (width : StraddleFamily → ℕ) (view : TableView admitted O) where
  /-- One pointer or advice claim. -/
  | regular (claim : TensorClaim view)
  /-- One sent linear value, even if several members use it. -/
  | port (family : StraddleFamily) (index : Fin (width family))

/-- Each occupied family has one position per field of its endpoint plan. -/
abbrev Entry (geometry : PortGeometry) (view : TableView admitted O) :=
  Position (fun f => (endpointPlan geometry f).length) view

/-- The checked placement, points and reports shared by the two evaluations.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::DeferredPortFamily::from_deferred` -/
structure Plan (geometry : PortGeometry) (view : TableView admitted O) where
  /-- The same admitted rectangles apply to every read. -/
  placement : PortPlacement geometry view
  /-- Earlier router and memory claims. -/
  input : PortInput geometry
  /-- The public parameters that the bytecode host already drew. -/
  draws : ParameterDraws geometry
  /-- Lane followed by the family's record point. -/
  point : (f : StraddleFamily) → Fin (geometry.recordBits f + 1) → F128
  /-- Linear values in endpoint order. -/
  values : (f : StraddleFamily) → Fin (endpointPlan geometry f).length → F128

namespace Plan

variable (p : Plan geometry view)

/-- The final reduction uses the tail of each port window. The first port follows
zero or one M record members.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` -/
def ofHost (placement : PortPlacement geometry view) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (preceding : ℕ) {shape : NativeShape}
    {shapes : List MemberShape} (output : HostOutput shape shapes) : Plan geometry view :=
  { placement, input, draws
    point := fun f => tailPoint (geometry.recordBits f + 1) output.1
    values := fun f i =>
      let reports := List.ofFn fun index => List.ofFn (output.2.2.2.1 index)
      let first := familyPosition (O := O) geometry (pointerReads geometry) placement.tables
        input draws preceding f
      (reports.getD first []).getD i.val 0 }

/-- The order is M pointers, M advice, occupied loads, occupied stores.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::split_ordered` -/
def schedule (geometry : PortGeometry) (pointers advice : List (TensorClaim view)) :
    List (Entry geometry view) :=
  (pointers ++ advice).map Position.regular ++
    (occupiedFamilies geometry).flatMap fun f => List.ofFn (Position.port f)

/-- A straddle report already excludes the affine constant. Neither pointer stores
a zero indicator, so there is no suffix correction to the reported value.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs::straddle_family`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortGeometry::stored_zero_columns` -/
def value : Entry geometry view → F128
  | .regular claim => claim.value
  | .port f i => p.values f i

/-- Expand a field into its tensor on unit cell tables.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::DeferredPortFamily::materialize_claims` -/
def materialize : Entry geometry view → TensorClaim view
  | .regular claim => claim
  | .port f i =>
    { value := p.values f i
      weight := fun j z =>
        let table := p.placement.tablesOf fun row bit => row.val == j.val && bit.val == z.val
        endpointOutputs p.input (familyParameters geometry p.draws f) table (p.point f) i }

/-- Materializing in draw order recovers the entire list, including repeated values.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::build` -/
theorem ordered (pointers advice : List (TensorClaim view)) :
    (schedule geometry pointers advice).map p.materialize =
      (pointers ++ advice) ++ portClaims p.placement p.input p.draws p.point p.values := by
  have regular : p.materialize ∘ Position.regular = id := rfl
  simp only [schedule, List.map_append, List.map_map, regular, List.map_id,
    List.map_flatMap, List.map_ofFn, portClaims]
  rfl

/-- The same host output gives exactly the list that the configured reduction indexes.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` -/
theorem host_order (placement : PortPlacement geometry view) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (preceding : ℕ) {shape : NativeShape}
    {shapes : List MemberShape} (output : HostOutput shape shapes)
    (pointers advice : List (TensorClaim view)) :
    (schedule geometry pointers advice).map
        (ofHost placement input draws preceding output).materialize =
      (pointers ++ advice) ++ Composition.portTensors placement input draws preceding output :=
  (ofHost placement input draws preceding output).ordered pointers advice

/-- Every field consumes one coefficient. Deferral preserves the number of draws
even for an empty M prefix or two different record heights.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::bind` -/
theorem draw_count (pointers advice : List (TensorClaim view)) :
    (schedule geometry pointers advice).length =
      ((pointers ++ advice) ++ portClaims p.placement p.input p.draws p.point p.values).length := by
  rw [← p.ordered, List.length_map]

/-- Indexing the configured list assigns each draw to the same entry on both paths.
The equality also applies when the caller chooses powers of a single field element.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::bind` -/
theorem indexed_order (pointers advice : List (TensorClaim view))
    (claims : Fin n → TensorClaim view)
    (order : List.ofFn claims =
      (pointers ++ advice) ++ portClaims p.placement p.input p.draws p.point p.values) :
    ∃ entries : Fin n → Entry geometry view,
      List.ofFn entries = schedule geometry pointers advice ∧ claims = p.materialize ∘ entries := by
  rw [← p.ordered] at order
  have len : n = (schedule geometry pointers advice).length := by
    simpa only [List.length_ofFn, List.length_map] using congrArg List.length order
  subst n
  refine ⟨(schedule geometry pointers advice).get, List.ofFn_get _, List.ofFn_injective ?_⟩
  rw [← List.map_ofFn, List.ofFn_get, order]

/-- Each M entry contributes its original cell weight. -/
def regularWeight (j : Fin (2 ^ admitted.logT)) (z : Fin view.committedColumns) :
    Entry geometry view → F128
  | .regular claim => claim.weight j z
  | .port _ _ => 0

/-- Evaluate only the linear part on one record, before multiplying by the rank weight.
A field of another family contributes zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::DeferredPortFamily::accumulate_segment_weights` -/
def linear (f : StraddleFamily) (row : RecordRow f (geometry.shape f)) :
    Entry geometry view → F128
  | .regular _ => 0
  | .port g i =>
    if h : g = f then
      let read := (endpointPlan geometry g).get i
      let params := familyParameters geometry p.draws g
      read.atPoint p.input params (p.point g 0) (h.symm ▸ row) -
        read.constant p.input params (p.point g 0)
    else 0

/-- Combine fields at a record before extending over the reserved ranks. At a virtual
rank the stored bits are zero, hence the affine read equals its public constant.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::DeferredPortFamily::evaluate_with_scratch` -/
def portWeight (f : StraddleFamily) (j : Fin (2 ^ admitted.logT))
    (z : Fin view.committedColumns) (mix : (Entry geometry view → F128) → F128) : F128 :=
  let table := p.placement.tablesOf fun row bit => row.val == j.val && bit.val == z.val
  ∑ s : Vertex (geometry.recordBits f) with vertexIndex s < geometry.recordCapacity f,
    equalityWeight (Fin.tail (p.point f)) (vertexPoint s) * mix (p.linear f (table f s))

private theorem single_weight (j : Fin (2 ^ admitted.logT)) (z : Fin view.committedColumns)
    (e : Entry geometry view) :
    (p.materialize e).weight j z = regularWeight j z e +
      p.portWeight .load j z (· e) + p.portWeight .store j z (· e) := by
  cases e with
  | regular claim => simp [materialize, regularWeight, portWeight, linear]
  | port f i =>
    change endpointOutputs p.input (familyParameters geometry p.draws f)
      (p.placement.tablesOf fun row bit => row.val == j.val && bit.val == z.val) (p.point f) i = _
    rw [endpoint_reserved]
    cases f <;> simp [regularWeight, portWeight, linear, StraddleFamily.load, StraddleFamily.store]

variable (entries : Fin n → Entry geometry view) (γ : Fin n → F128)

/-- Use each coefficient at its original position, without restarting at a family boundary.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::input_claim` -/
def mix (read : Entry geometry view → F128) : F128 :=
  ∑ i, γ i * read (entries i)

/-- The input sum is unchanged for arbitrary claimed values and arbitrary coefficients. -/
theorem input_eq :
    familyInput (p.materialize ∘ entries) γ = mix entries γ p.value := by
  apply Finset.sum_congr rfl
  intro i _
  simp only [Function.comp_apply]
  cases entries i <;> rfl

private theorem mix_port (f : StraddleFamily) (j : Fin (2 ^ admitted.logT))
    (z : Fin view.committedColumns) :
    p.portWeight f j z (mix entries γ) =
      ∑ i, γ i * p.portWeight f j z (· (entries i)) := by
  simp only [portWeight, mix, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- The deferred cell weight combines the ordinary M tensors with the two rank sums.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::evaluate_deferred_ports` -/
def cell (j : Fin (2 ^ admitted.logT)) (z : Fin view.committedColumns) : F128 :=
  mix entries γ (regularWeight j z) +
    p.portWeight .load j z (mix entries γ) + p.portWeight .store j z (mix entries γ)

/-- Mixing fields commutes with rank extension, including the affine virtual suffix. -/
theorem cell_eq (j : Fin (2 ^ admitted.logT)) (z : Fin view.committedColumns) :
    p.cell entries γ j z = ∑ i, γ i * (p.materialize (entries i)).weight j z := by
  rw [cell, p.mix_port, p.mix_port]
  simp only [mix, p.single_weight, mul_add, Finset.sum_add_distrib]

variable (r : Fin admitted.logT → F128)

/-- The verifier extends the combined cell weights along the cycle coordinates.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::DeferredPortFamily::evaluate_weights_with_scratch` -/
def weight (z : Fin view.committedColumns) : F128 :=
  EvalContext.mleAt r (fun j => p.cell entries γ j z)

/-- At any cycle point and on every sheet the two column weights agree. -/
theorem weight_eq (z : Fin view.committedColumns) :
    p.weight entries γ r z =
      ∑ i, γ i * EvalContext.mleAt r (fun j => (p.materialize (entries i)).weight j z) := by
  simp only [weight, EvalContext.mleAt, p.cell_eq, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

private theorem terminal {m : ℕ} (column : Fin m → Fin view.committedColumns)
    (C : Fin m → F128) :
    (∑ i, γ i * ∑ y, EvalContext.mleAt r
      (fun j => (p.materialize (entries i)).weight j (column y)) * C y) =
      ∑ y, p.weight entries γ r (column y) * C y := by
  simp only [p.weight_eq, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]

/-- The native terminal agrees for every reported trace vector, including a false one.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::trace_terminal` -/
theorem trace_terminal (C : Fin view.traceColumns → F128) :
    familyTerm view (p.materialize ∘ entries) γ r C =
      ∑ y, p.weight entries γ r (view.traceColumn y) * C y :=
  p.terminal entries γ r view.traceColumn C

/-- The combined weights evaluate the cycle summand at any point, on all sheets. -/
theorem polynomial (data : O.Data) :
    MvPolynomial.eval r (familyPolynomial view (p.materialize ∘ entries) γ data) =
      ∑ z, p.weight entries γ r z * committedValuesAt view r data z := by
  rw [eval_family]
  exact p.terminal entries γ r id (committedValuesAt view r data)

/-- With growth, the same host weight and residual satisfy exactly the same equation.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::Closure` -/
theorem growth_residual (data : O.Data) (scale residual : F128) :
    residual = scale * familyGrowthValue view (p.materialize ∘ entries) γ r data ↔
    residual = scale * ∑ z, p.weight entries γ r z * committedValuesAt view r data z := by
  rw [familyGrowthValue]
  exact iff_of_eq (congrArg (fun x => residual = scale * x)
    (p.terminal entries γ r id (committedValuesAt view r data)))

/-- The column reduction adds the same trace coefficients to the weighted family.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::psi_at` -/
theorem growth_column {shape : BatchShape admitted}
    (es : Fin (familySize shape) → Entry geometry view) (out : CyclesOutput view shape)
    (endpoint : FamilyEndpoint view (familySize shape)) (present : out.endpoint = some endpoint)
    (claims : endpoint.claims = p.materialize ∘ es) (δ : Fin view.traceColumns → F128)
    (vertex : Fin (2 ^ Openings.columnRounds view)) :
    let z := Openings.committedColumn view vertex
    Openings.columnWeight out δ vertex = endpoint.weight * p.weight es endpoint.gammas out.point z +
      if h : z.val < view.traceColumns then δ ⟨z.val, h⟩ else 0 := by
  simp only [Openings.columnWeight, present, Option.map_some, Option.getD_some, claims,
    Function.comp_apply, p.weight_eq]

end Plan

end BinaryJoltQed.Piop.Reduce.Ports.Deferred
