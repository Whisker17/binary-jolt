import BinaryJoltQed.Piop.Composition.Proofs.Honest.Ports
import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues

/-!
# Link claims at the port batch

The weight and count at a cycle point are the same sum of cycle selectors, with
and without the equality weight of the slot. The table target uses the word point
carried from the slot router.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Rv64i Reduce.Ports Memory Protocol Hosted
open Integer.Bridge (straddleFamilies StraddleLinks)
open private Integer.Endpoints.sumLookup from BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Ranks
open private word_bit_slice from BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput

variable {geometry : PortGeometry} {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle}

/-- The router counts the writer's entries of this family at the indicated cycle. -/
private theorem family_count (family : StraddleFamily) (original records : List StraddleRecord)
    (order : records.Perm (original.map StraddleRecord.committed))
    {t : ℕ} (j : Fin (2 ^ t)) :
    Constraints.Run.familyCount records (family == .store) j =
      ((original.filter fun r => Spec.headerFamily r.family = family.headerFamily).map
        fun r => if j.val = r.cycle then (1 : F128) else 0).sum := by
  unfold Constraints.Run.familyCount StraddleRecord.recordsAt
  rw [((order.filter (fun r => r.cycle == j.val)).filter
    (fun r => r.kind.isStore == (family == .store))).length_eq]
  clear order
  induction original with
  | nil => simp
  | cons r rest ih =>
    have cycle : r.committed.cycle = r.cycle := by
      unfold StraddleRecord.committed
      split <;> rfl
    have store : r.committed.kind = r.kind := by
      unfold StraddleRecord.committed
      split <;> rfl
    cases family <;> cases h : r.kind.isStore <;> by_cases atCycle : j.val = r.cycle <;>
      simp only [List.map_cons, List.filter_cons, cycle, store, beq_iff_eq,
        eq_comm (a := r.cycle), atCycle, h, StraddleRecord.family, Spec.headerFamily,
        StraddleFamily.headerFamily, StraddleFamily.store, Bool.false_eq_true, ↓reduceIte,
        decide_eq_true_eq, reduceCtorEq, List.sum_cons] at ih ⊢ <;>
      simp [add_comm] at ih ⊢ <;> exact ih

/-- A table of padded slots has precisely the cycle multiplicities of the committed list. -/
private theorem slot_count (tables : PortTables geometry) (records : List StraddleRecord)
    (census : PortCensus tables records) (family : StraddleFamily)
    (occupied : family ∈ occupiedFamilies geometry) {t : ℕ} (time : geometry.logCycles = t)
    (j : Fin (2 ^ t)) :
    Constraints.Run.familyCount records (family == .store) j =
      ∑ s, (tables family s).selectorSum * cycleProduct (pointerReads geometry family)
        (indexPoint geometry.logCycles j.val) (tables family s) := by
  obtain ⟨original, order, all⟩ := census
  obtain ⟨fits, decoded⟩ := all family occupied
  let entries := original.filter fun r => Spec.headerFamily r.family = family.headerFamily
  rw [family_count family original records order j, ← Integer.Endpoints.sumLookup entries _ _ fits,
    ← Equiv.sum_comp finFunctionFinEquiv]
  refine Finset.sum_congr rfl fun s _ => ?_
  change (entries[vertexIndex s]?.map (fun r => if j.val = r.cycle then (1 : F128) else 0)).getD 0 = _
  specialize decoded s
  dsimp only at decoded
  cases atSlot : entries[vertexIndex s]? with
  | none =>
    rw [atSlot] at decoded
    simp [RecordRow.selectorSum, RecordRow.flagValue, decoded.1, bitValue]
  | some r =>
    rw [atSlot] at decoded
    rw [selector_live decoded, cycle_product_at decoded time j, one_mul]
    rfl

/-- Interpolating the Boolean cycle selections recovers the cycle product at any point. -/
private theorem interpolate_slots (family : StraddleFamily) (tables : PortTables geometry)
    (records : List StraddleRecord) (ports : PortRecords tables records)
    (occupied : family ∈ occupiedFamilies geometry) {t : ℕ} (time : geometry.logCycles = t)
    (point : Fin t → F128) (weight : Vertex (geometry.recordBits family) → F128) :
    EvalContext.mleAt point (fun j => ∑ s, weight s * (tables family s).selectorSum *
      cycleProduct (pointerReads geometry family)
        (indexPoint geometry.logCycles j.val) (tables family s)) =
      ∑ s, weight s * (tables family s).selectorSum *
        cycleProduct (pointerReads geometry family) (point ∘ Fin.cast time) (tables family s) := by
  subst t
  obtain ⟨decoded, table, _⟩ := ports family occupied
  simp only [EvalContext.mleAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  specialize table s
  cases atSlot : decoded s with
  | none =>
    rw [atSlot] at table
    simp [RecordRow.selectorSum, RecordRow.flagValue, table.1, bitValue]
  | some r =>
    rw [atSlot] at table
    let cycle : Fin (2 ^ geometry.logCycles) := ⟨r.cycle, table.cycleBound⟩
    rw [Finset.sum_eq_single cycle]
    · rw [cycle_product_at table rfl cycle, ite_eq_left (show cycle.val = r.cycle from rfl),
        mul_one, (pointer_reads_of_decodes _ _ _ _ _ table).1]
      simp only [equalityWeight, indexPoint, Nat.mod_eq_of_lt table.cycleBound]
      exact mul_comm _ _
    · intro j _ different
      rw [cycle_product_at table rfl j, ite_eq_right (fun h => different (Fin.ext h)), mul_zero,
        mul_zero]
    · simp

/-- The occupied family's position in the cycle report selects its own weight. -/
private theorem reported_weight (native : Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (tables : bundle.Data → PortTables geometry)
    (input : Router.Cycles.Input admitted)
    (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry))
    (point : Fin admitted.logT → F128) (data : bundle.Data) (family : StraddleFamily)
    (occupied : family ∈ occupiedFamilies geometry) :
    let opening := (links (bundle := bundle) geometry native trace tables input).openingAt
      linked point data
    (List.ofFn opening.weights).getD ((occupiedFamilies geometry).idxOf family) 0 =
      EvalContext.mleAt point (fun j => ∑ s,
        equalityWeight (recordPoint geometry (List.ofFn linked.links.draws) family) (vertexPoint s) *
          (tables data family s).selectorSum * cycleProduct (pointerReads geometry family)
            (indexPoint geometry.logCycles j.val) (tables data family s)) := by
  intro opening
  have order : straddleFamilies (geometry.occupied .load) (geometry.occupied .store) =
      occupiedFamilies geometry := by
    simp only [straddleFamilies, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases geometry.occupied .load <;> cases geometry.occupied .store <;> rfl
  have bound : (occupiedFamilies geometry).idxOf family <
      (straddleFamilies (geometry.occupied .load) (geometry.occupied .store)).length := by
    rw [order]
    exact List.idxOf_lt_length_iff.mpr occupied
  have selected : (occupiedFamilies geometry).getD ((occupiedFamilies geometry).idxOf family)
      .load = family := by
    have lt := List.idxOf_lt_length_iff.mpr occupied
    rw [List.getD, List.getElem?_eq_getElem lt, List.getElem_idxOf lt]
    rfl
  simp only [List.getD, List.getElem?_ofFn, bound, ↓reduceDIte, Option.getD_some]
  simp only [opening, StraddleLinks.openingAt, links, Straddle.tableValue,
    Router.Cycles.eval_table_eq_mleAt]
  exact congrArg (fun f => EvalContext.mleAt point (fun j => ∑ s,
    equalityWeight (recordPoint geometry (List.ofFn linked.links.draws) f) (vertexPoint s) *
      (tables data f s).selectorSum * cycleProduct (pointerReads geometry f)
        (indexPoint geometry.logCycles j.val) (tables data f s))) selected

variable (native : Bytecode.NativeConfiguration admitted) (placement : PortPlacement geometry view)
  (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List StraddleRecord)
  (claims : MemoryClaims native placement) (data : bundle.Data)
  (input : Router.Cycles.Input admitted) (point : Fin admitted.logT → F128)
  (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry)) (advice : Bool)

/-- Honest router reports give the weight, count and table target of each port family. -/
theorem port_link_claims
    (reported : claims.router = routerClaims geometry input point
      (routerValues (bundle := bundle) native trace records input (geometry.occupied .load) advice
        (geometry.occupied .store) point data) linked
      ((links (bundle := bundle) geometry native trace placement.tables input).openingAt linked point data))
    (pending : (nativeRouter (bundle := bundle) geometry native trace records placement.tables input advice).pendingLinks
      input.slotPoint linked.links data)
    (bits : claims.reads.p = fun i => claims.router.slot (Fin.castLE (by decide) i))
    (ports : PortRecords (placement.tables data) (records data))
    (census : PortCensus (placement.tables data) (records data))
    (family : StraddleFamily) (occupied : family ∈ occupiedFamilies geometry) :
    let upstream := claims.ports.family family
    let reads := pointerReads geometry family
    upstream.linkWeight = cubeSum ((linkWeightsMember geometry family reads placement.tables
      claims.ports).summand data) ∧
    upstream.linkCount = cubeSum ((linkCountMember geometry family reads placement.tables
      claims.ports).summand data) ∧
    upstream.linkValue = cubeSum ((linkTableMember geometry family reads placement.tables
      claims.ports).summand data) := by
  intro upstream reads
  have time := congrArg PortGeometry.logCycles placement.dimensions
  have cycle : claims.ports.shared.link = point ∘ Fin.cast time := by
    change claims.router.cycle ∘ _ = _
    rw [reported]
    rfl
  have record : upstream.linkPoint = recordPoint geometry (List.ofFn linked.links.draws) family := by
    change claims.router.point family = _
    rw [reported]
    rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [weightsSum, cycle, show (claims.ports.family family).linkPoint = _ from record]
    change claims.router.weight family = _
    rw [reported]
    refine (reported_weight native trace placement.tables input linked point data family occupied).trans ?_
    exact interpolate_slots family _ _ ports occupied time point
      (fun slot => equalityWeight (recordPoint geometry (List.ofFn linked.links.draws) family)
        (vertexPoint slot))
  · rw [link_count_sum_eq, cycle]
    have count : upstream.linkCount =
        EvalContext.mleAt point (Constraints.Run.familyCount (records data) (family == .store)) := by
      change claims.router.count family = _
      rw [reported]
      have live := (List.mem_filter.mp occupied).2
      cases family <;> simp only [routerClaims, dite_eq_left live] <;> rfl
    rw [count]
    have bySlot := interpolate_slots family _ _ ports occupied time point (fun _ => 1)
    simp only [one_mul] at bySlot
    exact (congrArg (EvalContext.mleAt point)
      (funext (slot_count _ _ census family occupied time))).trans bySlot
  · rw [link_table_sum_eq]
    have word : claims.ports.shared.wordBits = EvalContext.slice input.slotPoint 0 6 := by
      change claims.reads.p = _
      rw [bits, reported, word_bit_slice]
      rfl
    have link : (claims.ports.family family).link =
        coefficients geometry (List.ofFn linked.links.draws) family := by
      change claims.router.link family = _
      rw [reported]
      rfl
    rw [word, link, show (claims.ports.family family).linkPoint = _ from record]
    change claims.router.target family = _
    rw [reported]
    exact pending family occupied

end BinaryJoltQed.Piop.Composition
