import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Products
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native

/-!
# Terminal values of the placed native routers

The slot point fixes each source and its selector columns before the cycle interpolation.
The two extra Variant entries count decoded rows. Memory reads the RAM history of those
same rows, including committed updates strictly before the read cycle.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Native

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)
open EvalContext (mleAt slice eqAt)
open Constraints.Run.Epoch1 (CrossingRow familyCount)
open private extend_eq extend_constant extend_add extend_scale extend_indicator from
  BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
open private bridge_mle variant_source variant_distribute shift_source compare_source
  branch_source memory_digit from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private Configured.memory_pair from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Products
open private initial_table from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (plan : Native oracles placement)

/-- The public class of a live rank identifies its reservation even on arbitrary sheets. -/
private theorem row_reserved (data : oracles.bundle.Data) (family : Straddle.Family)
    (row : CrossingRow) (mem : row ∈ (plan.tables data family).table.live) :
    (portGeometry placement.frame).occupied (if row.1.kind.isStore then .store else .load) =
      true := by
  unfold Straddle.Table.live at mem
  obtain ⟨i, hi, entry⟩ := List.mem_filterMap.mp mem
  obtain ⟨⟨flag, _⟩, _, rfl⟩ := Option.map_eq_some_iff.mp entry
  have kinds : ∀ p ∈ family.pairs,
      (if p.kind.isStore then StraddleFamily.store else .load) = family := by
    cases family <;> decide
  have reserved : i < placement.frame.ranks family :=
    lt_of_lt_of_le (List.mem_range.mp hi) (plan.valid data family).1
  change (portGeometry placement.frame).occupied
    (if (family.pair flag).kind.isStore then .store else .load) = true
  rw [kinds (family.pair flag) (List.get_mem _ _)]
  exact bne_iff_ne.mpr (Nat.ne_zero_of_lt reserved)

private theorem absent_count (data : oracles.bundle.Data) (store : Bool)
    (missing : (portGeometry placement.frame).occupied (if store then .store else .load) ≠ true)
    {T : ℕ} (j : Fin T) : (familyCount (plan.rows data) store j : F128) = 0 := by
  have empty : ((plan.rows data).filter fun row =>
      row.2.cycle == j.val && row.1.kind.isStore == store) = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro row h
    obtain ⟨mem, hit⟩ := List.mem_filter.mp h
    have kind := beq_iff_eq.mp (Bool.and_eq_true_iff.mp hit).2
    apply missing
    rw [← kind]
    rcases List.mem_append.mp mem with lo | st
    · exact plan.row_reserved data .load row lo
    · exact plan.row_reserved data .store row st
  simp only [familyCount, empty, List.length_nil, Nat.cast_zero]

/-- Only absent reservations suppress a count cell. A reserved but empty table
still has a cell whose actual interpolation is zero. -/
private theorem count_at (data : oracles.bundle.Data) (store : Bool)
    (x : Fin 10 → F128) (r : Fin admitted.logT → F128) (k : ℕ) (hk : k < 2 ^ 10) :
    mleAt r (fun j => mleAt x (fun s =>
      if s.val = k then familyCount (plan.rows data) store j else 0)) =
    (if (portGeometry placement.frame).occupied (if store then .store else .load)
     then eqAt x k * mleAt r (familyCount (plan.rows data) store) else 0) := by
  have single (c : F128) : mleAt x (fun s => if s.val = k then c else 0) = eqAt x k * c := by
    rw [← extend_indicator x k hk]
    simp only [mleAt, Finset.sum_mul, mul_assoc, ite_mul, zero_mul, one_mul]
  simp only [single, extend_scale]
  by_cases active : (portGeometry placement.frame).occupied (if store then .store else .load) = true
  · rw [ite_eq_left active]
  · rw [ite_eq_right active]
    simp only [show (familyCount (plan.rows data) store : Fin (2 ^ admitted.logT) → F128) =
      fun _ => 0 from funext (plan.absent_count data store active), extend_constant, mul_zero]

private def sourceColumn (input : Input admitted) (data : oracles.bundle.Data)
    (z : Bool) (router : Protocol.Router) :=
  cycleFactor admitted (Constraints.Run.Epoch1.source admitted.widths (fieldTable (plan.trace data))
    (plan.rows data) plan.program.pub z ((portGeometry placement.frame).occupied .load) router.toLane)
    (fun i => input.slotPoint (Router.Slots.sourceSlot z router i))

private theorem variant_words_ram (v : Verifier.Stages.Router.Cycles.Values) (ram : F128) :
    variantWordValues { v with ramRead := ram } = variantWordValues v := by
  rfl

private theorem variant_ordinary (native : Memory.Bytecode.NativeConfiguration admitted)
    (x : Fin 17 → F128) (r : Fin admitted.logT → F128) (w : BitTable admitted) (ram : F128) :
    let base := nativeValues native [] x r w
    let v := { base with ramRead := ram }
    mleAt r (cycleFactor admitted
      (Tables.source admitted.widths (fieldTable w) native.pub .variant)
      (fun i => x (Router.Slots.sourceSlot true .variant i))) =
      (∑ n, variantWordWeight x n * variantWordValues v n) +
        v.variantBits + variantOneWeight x := by
  intro base v
  rw [show variantWordValues v = variantWordValues base from variant_words_ram base ram]
  exact variant_source native x r w []

private theorem variant_split (input : Input admitted) (r : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) (z : Bool) :
    let x := input.slotPoint
    let count := fun (store : Bool) (k : ℕ) =>
      if (portGeometry placement.frame).occupied (if store then .store else .load)
      then eqAt (slice x 0 10) k * mleAt r (familyCount (plan.rows data) store) else 0
    mleAt r (plan.sourceColumn input data z .variant) =
      mleAt r (cycleFactor admitted
        (Tables.source admitted.widths (fieldTable (plan.trace data)) plan.program.pub .variant)
        (fun i => x (Router.Slots.sourceSlot true .variant i))) +
        (count false (64 * 13) + count true (64 * 14)) := by
  intro x count
  have pt : (fun i => x (Router.Slots.sourceSlot true .variant i)) = slice x 0 10 := by
    funext i; fin_cases i <;> rfl
  change mleAt r (cycleFactor admitted (Constraints.Run.Epoch1.source admitted.widths
    (fieldTable (plan.trace data)) (plan.rows data) plan.program.pub true
    ((portGeometry placement.frame).occupied .load) .variant)
    (fun i => x (Router.Slots.sourceSlot true .variant i))) = _
  unfold cycleFactor
  erw [pt]
  simp only [Constraints.Run.Epoch1.source, Constraints.Run.sourceBits, Tables.LaneRouter.sourceBits,
    count, extend_add, plan.count_at data false _ r (64 * 13) (by decide),
    plan.count_at data true _ r (64 * 14) (by decide), add_assoc]

private theorem count_cell {mask active : Bool} (same : mask = active) (k c : F128)
    (cell : mask = true → F128) (value : ∀ h, cell h = c) :
    (if active then k * c else 0) = (if h : mask then k * cell h else 0) := by
  subst active
  by_cases h : mask = true
  · rw [ite_eq_left h, dite_eq_left h, value]
  · rw [ite_eq_right h, dite_eq_right h]

/-- Variant uses the two count indices of the same ten-bit address as the ordinary source.
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::VARIANT_COUNT_SOURCES` -/
private theorem variant_at (input : Input admitted) (r : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) (z : Bool) :
    let x := input.slotPoint
    let v := (plan.opening input r data).cells
    let count := eqAt (slice x 0 10)
    mleAt r (plan.sourceColumn input data z .variant) =
      (∑ n, variantWordWeight x n * variantWordValues v.base n) +
        v.base.variantBits + variantOneWeight x +
        ((if h : (plan.load.map (·.table.logRecords)).isSome then count (64 * 13) * v.loadCount h
          else 0) +
         (if h : (plan.store.map (·.table.logRecords)).isSome then count (64 * 14) * v.storeCount h
          else 0)) := by
  intro x v count
  have fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced placement.frame)
    plan.families
  have hl : (plan.load.map (·.table.logRecords)).isSome =
      (portGeometry placement.frame).occupied .load := fit.load
  have hs : (plan.store.map (·.table.logRecords)).isSome =
      (portGeometry placement.frame).occupied .store := fit.store
  let ram := tableAt admitted (Constraints.Run.Epoch1.ramRead admitted.widths
    (fieldTable (plan.trace data)) (plan.rows data) plan.program.pub) (slice x 0 6) r
  refine (plan.variant_split input r data z).trans (congrArg₂ (· + ·) ?_ ?_)
  · exact variant_ordinary plan.program x r (plan.trace data) ram
  · exact congrArg₂ (· + ·)
      (count_cell hl (count (64 * 13)) (mleAt r (familyCount (plan.rows data) false))
        v.loadCount (fun _ => rfl))
      (count_cell hs (count (64 * 14)) (mleAt r (familyCount (plan.rows data) true))
        v.storeCount (fun _ => rfl))

/-- At width seven, slot 9 chooses between the updated RAM history and RdPre.
No address in this cube selects word two. -/
private theorem memory_narrow_at (input : Input admitted) (r : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) :
    let x := input.slotPoint
    let v := (plan.opening input r data).cells.base
    mleAt r (plan.sourceColumn input data false .memory) =
      memoryWordWeight x 0 * v.ramRead + memoryWordWeight x 1 * v.rdPre := by
  intro x v
  let y := slice x 9 1
  have pt : (fun i => x (Router.Slots.sourceSlot false .memory i)) =
      Fin.append (slice x 0 6) y := by funext i; fin_cases i <;> rfl
  let bits := fieldTable (plan.trace data)
  let load := (portGeometry placement.frame).occupied .load
  let ram := Constraints.Run.Epoch1.ramRead admitted.widths bits (plan.rows data) plan.program.pub
  let rd := Tables.rdPre admitted.widths bits plan.program.pub
  let word := fun (t : Fin 64 → Fin (2 ^ admitted.logT) → F128) (j : Fin (2 ^ admitted.logT)) =>
    mleAt (slice x 0 6) fun a => t a j
  have digit (j : Fin (2 ^ admitted.logT)) :
      mleAt (Fin.append (slice x 0 6) y) (fun s =>
        Constraints.Run.Epoch1.source admitted.widths bits (plan.rows data) plan.program.pub
          false load .memory s j) =
      eqAt y 0 * word ram j + eqAt y 1 * word rd j := by
    refine Eq.trans ?_ (Configured.memory_pair (slice x 0 6) y (fun a => ram a j) (fun a => rd a j))
    apply congrArg (mleAt _)
    funext s
    have small : s.val < 128 := s.isLt
    simp only [Constraints.Run.Epoch1.source, ram, rd, show s.val / 64 ≠ 2 by omega,
      false_and, ↓reduceIte]
  change mleAt r (cycleFactor admitted
    (Constraints.Run.Epoch1.source admitted.widths bits (plan.rows data) plan.program.pub
      false load .memory) (fun i => x (Router.Slots.sourceSlot false .memory i))) = _
  unfold cycleFactor
  erw [pt]
  refine (congrArg (mleAt r) (funext digit)).trans ?_
  simp only [extend_add, extend_scale]
  rfl

private theorem enabled_word (admitted : Admitted) (x : Fin 6 → F128)
    (r : Fin admitted.logT → F128) (t : Fin 64 → Fin (2 ^ admitted.logT) → F128) (load : Bool) :
    mleAt r (fun j => mleAt x (fun a => if load then t a j else 0)) =
      if load then tableAt admitted t x r else 0 := by
  cases load
  · simp only [Bool.false_eq_true, ↓reduceIte, extend_constant]
  · rfl

/-- At width eight, slots 9 and 10 select the optional third word. The wire includes
that word exactly for a load reservation, independently of the store count.
`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleMemorySymbolic` -/
private theorem memory_wide_at (input : Input admitted) (r : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) :
    let x := input.slotPoint
    let v := (plan.opening input r data).cells
    let y := slice x 9 2
    mleAt r (plan.sourceColumn input data true .memory) =
      eqAt y 0 * v.base.ramRead + eqAt y 1 * v.base.rdPre + eqAt y 2 * v.incrementValue := by
  intro x v y
  have pt : (fun i => x (Router.Slots.sourceSlot true .memory i)) =
      Fin.append (slice x 0 6) y := by funext i; fin_cases i <;> rfl
  let bits := fieldTable (plan.trace data)
  let load := (portGeometry placement.frame).occupied .load
  let ram := Constraints.Run.Epoch1.ramRead admitted.widths bits (plan.rows data) plan.program.pub
  let rd := Tables.rdPre admitted.widths bits plan.program.pub
  let inc := Tables.incTable bits
  let word := fun (t : Fin 64 → Fin (2 ^ admitted.logT) → F128) (j : Fin (2 ^ admitted.logT)) =>
    mleAt (slice x 0 6) fun a => t a j
  have digit (j : Fin (2 ^ admitted.logT)) :
      mleAt (Fin.append (slice x 0 6) y) (fun s =>
        Constraints.Run.Epoch1.source admitted.widths bits (plan.rows data) plan.program.pub
          true load .memory s j) =
      eqAt y 0 * word ram j + eqAt y 1 * word rd j + eqAt y 2 *
        mleAt (slice x 0 6) (fun a => if load then inc a j else 0) := by
    refine Eq.trans ?_ (memory_digit (slice x 0 6) y (fun a => ram a j) (fun a => rd a j)
      (fun a => if load then inc a j else 0))
    apply congrArg (mleAt _)
    funext s
    simp only [Constraints.Run.Epoch1.source, ite_and, ram, rd, inc]
  have hl : (plan.load.map (·.table.logRecords)).isSome = load :=
    (matchesGeometry_of_families plan.host (geometry := .ofPlaced placement.frame)
      plan.families).load
  have cell : v.incrementValue =
      (if load then tableAt admitted inc (slice x 0 6) r else 0) := by
    rw [← hl]
    unfold CycleValues.incrementValue
    by_cases h : (plan.load.map (·.table.logRecords)).isSome = true <;>
      simp only [h, ↓reduceIte, ↓reduceDIte] <;> rfl
  change mleAt r (cycleFactor admitted
    (Constraints.Run.Epoch1.source admitted.widths bits (plan.rows data) plan.program.pub
      true load .memory) (fun i => x (Router.Slots.sourceSlot true .memory i))) = _
  unfold cycleFactor
  erw [pt]
  rw [cell]
  refine (congrArg (mleAt r) (funext digit)).trans ?_
  simp only [extend_add, extend_scale]
  rw [enabled_word admitted (slice x 0 6) r inc load]
  rfl

private def LaneProduct (input : Input admitted) (point : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) (z : Bool) (index : Fin 5) : Prop :=
  let router := memberCatalogueRouter index
  let sel := selectors plan.program input.slotPoint (plan.trace data) router.toLane
  let weight := Protocol.eq input.outerCyclePoint point
  weight * mleAt point (plan.sourceColumn input data z router) *
    mleAt point (sel 0) * mleAt point (sel 1) * mleAt point (sel 2) =
    weight * Configured.routerTerm z input.slotPoint (plan.opening input point data).cells index

private theorem ordinary_term {advice load store : Bool} (z : Bool) (x : Fin 17 → F128)
    (v : CycleValues advice load store) (i : Fin 5) (hi : i ≠ 2) :
    Configured.routerTerm z x v i = Composition.routerTerm x v i := by
  exact ite_eq_right (fun h => hi h.2)

private theorem product_three (w a b c d : F128) :
    w * a * b * c * d = w * (a * b * c * d) := by
  simp only [mul_assoc]

private theorem product_two (w a b c : F128) :
    w * a * b * c * 1 = w * (a * b * c) := by
  simp only [mul_one, mul_assoc]

section Lanes

variable (input : Input admitted) (point : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) (z : Bool)

private theorem variant_product : plan.LaneProduct input point data z 0 := by
  let v := (plan.opening input point data).cells
  let w := Protocol.eq input.outerCyclePoint point
  change w * mleAt point (plan.sourceColumn input data z .variant) * v.base.variant *
    mleAt point (fun _ => 1) * mleAt point (fun _ => 1) =
    w * Configured.routerTerm z input.slotPoint v 0
  rw [ordinary_term _ _ _ 0 (by decide), plan.variant_at, extend_constant, mul_one, mul_one]
  exact variant_distribute _ _ _ _

private theorem shift_product : plan.LaneProduct input point data z 1 := by
  let v := (plan.opening input point data).cells
  let w := Protocol.eq input.outerCyclePoint point
  have src : mleAt point (plan.sourceColumn input data z .shift) = v.base.rs2 :=
    shift_source plan.program input.slotPoint point (plan.trace data) [] true
  change w * mleAt point (plan.sourceColumn input data z .shift) * v.base.pos0 *
    v.base.pos1 * v.base.shiftKind = w * Configured.routerTerm z input.slotPoint v 1
  rw [ordinary_term _ _ _ 1 (by decide), src]
  exact product_three _ _ _ _ _

private theorem memory_product : plan.LaneProduct input point data z 2 := by
  let v := (plan.opening input point data).cells
  let w := Protocol.eq input.outerCyclePoint point
  change w * mleAt point (plan.sourceColumn input data z .memory) * v.base.pos0 *
    v.base.accessKind * mleAt point (fun _ => 1) = w * Configured.routerTerm z input.slotPoint v 2
  rw [extend_constant]
  cases z with
  | false =>
    rw [plan.memory_narrow_at]
    exact product_two _ _ _ _
  | true =>
    rw [plan.memory_wide_at]
    exact product_two _ _ _ _

private theorem compare_product : plan.LaneProduct input point data z 3 := by
  let x := input.slotPoint
  let v := (plan.opening input point data).cells
  let w := Protocol.eq input.outerCyclePoint point
  have src : mleAt point (plan.sourceColumn input data z .compare) =
      compareWordWeight x 0 * v.base.rs1 + compareWordWeight x 1 * v.base.rs2 +
        compareWordWeight x 2 * v.base.imm + compareOneWeight x :=
    compare_source plan.program x point (plan.trace data) [] true
  change w * mleAt point (plan.sourceColumn input data z .compare) * v.base.pos0 *
    v.base.pos1 * v.base.keyKind = w * Configured.routerTerm z x v 3
  rw [ordinary_term _ _ _ 3 (by decide), src]
  exact product_three _ _ _ _ _

private theorem branch_product : plan.LaneProduct input point data z 4 := by
  let x := input.slotPoint
  let v := (plan.opening input point data).cells
  let w := Protocol.eq input.outerCyclePoint point
  have src : mleAt point (plan.sourceColumn input data z .branch) =
      branchWordWeight x 0 * v.base.fallThroughPC + branchWordWeight x 1 * v.base.pcPlusImm :=
    branch_source plan.program x point (plan.trace data) [] true
  change w * mleAt point (plan.sourceColumn input data z .branch) * v.base.branch *
    v.base.shouldBranch * mleAt point (fun _ => 1) = w * Configured.routerTerm z x v 4
  rw [ordinary_term _ _ _ 4 (by decide), src, extend_constant]
  exact product_two _ _ _ _

end Lanes

/-- Each product uses the source and three selectors at the slot point of this input.
All five factors are extended separately to the common cycle point.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term` -/
theorem router_product (input : Input admitted) (point : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) (index : Fin 5) :
    let f := plan.factors input index data
    mleAt point (f 0) * mleAt point (f 1) * mleAt point (f 2) *
      mleAt point (f 3) * mleAt point (f 4) =
      Protocol.eq input.outerCyclePoint point * Configured.routerTerm
        plan.program.configuration.zicclsm input.slotPoint (plan.opening input point data).cells
          index := by
  intro f
  let router := memberCatalogueRouter index
  let sel := selectors plan.program input.slotPoint (plan.trace data) router.toLane
  change mleAt point (equalityTable admitted input.outerCyclePoint) *
    mleAt point (plan.sourceColumn input data plan.program.configuration.zicclsm router) *
    mleAt point (sel 0) * mleAt point (sel 1) * mleAt point (sel 2) = _
  have he : mleAt point (equalityTable admitted input.outerCyclePoint) =
      Protocol.eq input.outerCyclePoint point := extend_eq _ _
  rw [he]
  change plan.LaneProduct input point data plan.program.configuration.zicclsm index
  fin_cases index
  · exact plan.variant_product input point data _
  · exact plan.shift_product input point data _
  · exact plan.memory_product input point data _
  · exact plan.compare_product input point data _
  · exact plan.branch_product input point data _

open CPoly in
/-- The native part of the crossing-only host satisfies the terminal contract before
the optional gather and key members are attached. No input or link truth is required. -/
theorem routers_terminal : plan.host.native.batch.toMemberBatch.TerminalAgrees := by
  change plan.routers.toMemberBatch.TerminalAgrees
  intro linked point values data reported index
  let input := plan.input linked.statement
  change values = plan.opening input point data at reported
  subst values
  refine (plan.router_product input point data index).symm.trans ?_
  change _ = (Router.Cycles.cycleProduct (FixedCycleCoordinates.initial admitted)
    (plan.factors input index data)).eval point
  simp only [Router.Cycles.cycleProduct, restrictedCycleTable, FixedCycleCoordinates.initial,
    CMvPolynomial.eval_mul, initial_table, bridge_mle]

end BinaryJoltQed.Piop.Composition.Epoch1.Native
