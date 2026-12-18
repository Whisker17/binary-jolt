import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Proofs.Honest.CycleHost

/-!
# Native products at the configured Memory width

These lemmas prove that the configured router terminal recovers the five native summands at the
Memory width that the Zicclsm bit selects, and that the gather reads the shared native values.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

section

open Interactive Interaction Hosted Verifier.Transcript Integer.Bridge Router Memory Reduce.Ports
open Protocol
open EvalContext (mleAt slice eqAt)
open Router.Cycles CPoly
open Integer (multilinearAt)
open private extend_eq extend_constant extend_add extend_scale extend_word from
  BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
open private initial_table from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private bridge_mle variant_counts shift_source compare_source branch_source memory_source
  source_column variant_distribute gather_sources column_answer from
  BinaryJoltQed.Piop.Composition.Proofs.Interfaces

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {shape : Spec.Shape} {inst : Spec.Instance shape}
  {geometry : PortGeometry} {view : Reduce.Cycles.TableView admitted bundle}
  (native : Bytecode.NativeConfiguration admitted) (trace : bundle.Data → BitTable admitted)

/-- The high bit of a two-word address selects the RAM word or the old destination. -/
private theorem memory_pair (x : Fin 6 → F128) (y : Fin 1 → F128) (a b : Fin 64 → F128) :
    mleAt (Fin.append x y) (fun s =>
      let bit : Fin 64 := ⟨s.val % 64, Nat.mod_lt _ (by decide)⟩
      if s.val / 64 = 0 then a bit else if s.val / 64 = 1 then b bit else 0) =
    eqAt y 0 * mleAt x a + eqAt y 1 * mleAt x b := by
  rw [← extend_word x y 0 (by decide), ← extend_word x y 1 (by decide), ← extend_add]
  apply congrArg (mleAt _)
  funext s
  have high : (Tables.slice s 6 1).val = s.val / 64 := by
    change s.val / 64 % 2 = s.val / 64
    exact Nat.mod_eq_of_lt (by omega)
  have low : Tables.slice s 0 6 = ⟨s.val % 64, Nat.mod_lt _ (by decide)⟩ := by
    apply Fin.ext
    simp [Tables.slice]
  rw [high, low]
  split_ifs <;> first | omega | simp

/-- Without Zicclsm the source domain excludes the increment word. -/
private theorem memory_narrow (x : Fin 17 → F128) (r : Fin admitted.logT → F128)
    (w : BitTable admitted) (recs : List Rv64i.StraddleRecord) (load : Bool) :
    let v := nativeValues native recs x r w
    mleAt r (cycleFactor admitted (Constraints.Run.source admitted.widths (fieldTable w)
      recs native.pub false load .memory) (fun i => x (Slots.sourceSlot false .memory i))) =
    memoryWordWeight x 0 * v.ramRead + memoryWordWeight x 1 * v.rdPre := by
  have pt : (fun i => x (Slots.sourceSlot false .memory i)) =
      Fin.append (slice x 0 6) (slice x 9 1) := by funext i; fin_cases i <;> rfl
  unfold cycleFactor
  erw [pt]
  let ram := Constraints.Run.ramRead admitted.widths (fieldTable w) recs native.pub
  let rd := Tables.rdPre admitted.widths (fieldTable w) native.pub
  let word := fun (table : Fin 64 → Fin (2 ^ admitted.logT) → F128) (j : Fin (2 ^ admitted.logT)) =>
    mleAt (slice x 0 6) fun a => table a j
  let y := slice x 9 1
  have digit (j : Fin (2 ^ admitted.logT)) :
      mleAt (Fin.append (slice x 0 6) y) (fun s =>
        Constraints.Run.source admitted.widths (fieldTable w) recs native.pub false load .memory s j) =
      eqAt y 0 * word ram j + eqAt y 1 * word rd j := by
    refine Eq.trans ?_ (memory_pair (slice x 0 6) y (fun a => ram a j) (fun a => rd a j))
    apply congrArg (mleAt _)
    funext s
    have small : s.val < 128 := s.isLt
    simp only [Constraints.Run.source, ram, rd, show s.val / 64 ≠ 2 by omega,
      false_and, ↓reduceIte]
  change mleAt r (fun j => mleAt (Fin.append (slice x 0 6) y) (fun s =>
    Constraints.Run.source admitted.widths (fieldTable w) recs native.pub false load .memory s j)) = _
  simp only [digit, extend_add, extend_scale]
  rfl

/-- Only the Memory source changes width when crossing accesses are enabled. -/
private theorem source_width (z load : Bool) (index : Fin 5) (x : Fin 17 → F128)
    (w : BitTable admitted) (recs : List Rv64i.StraddleRecord) :
    source_column native z load (memberCatalogueRouter index) x w recs =
      source_column native (if index = 2 then z else true) load
        (memberCatalogueRouter index) x w recs := by
  fin_cases index <;> cases z <;> rfl

-- Specializing the five selectors also unfolds both possible Memory openings.
set_option maxHeartbeats 650000 in
/-- The five products at the cycle point use precisely the reported native cells. -/
private theorem router_product (inst : Spec.Instance shape)
    (read : bundle.Data → Witness shape) (input : Cycles.Input admitted) (advice : Bool)
    (point : Fin admitted.logT → F128) (data : bundle.Data) (index : Fin 5) :
    let occ := (PortGeometry.ofAdmitted inst.admitted).occupied
    let records := inst.decodeStraddle ∘ read
    let f := factors native trace records input (occ .load) index data
    let values := routerValues native trace records input (occ .load) advice (occ .store) point data
    mleAt point (f 0) * mleAt point (f 1) * mleAt point (f 2) *
      mleAt point (f 3) * mleAt point (f 4) =
      Protocol.eq input.outerCyclePoint point * routerTerm native.configuration.zicclsm input.slotPoint values index := by
  intro occ records f values
  let router := memberCatalogueRouter index
  let sel := selectors native input.slotPoint (trace data) router.toLane
  change mleAt point (equalityTable admitted input.outerCyclePoint) *
    mleAt point (source_column native native.configuration.zicclsm (occ .load) router
      input.slotPoint (trace data) (records data)) *
    mleAt point (sel 0) * mleAt point (sel 1) * mleAt point (sel 2) = _
  have he : mleAt point (equalityTable admitted input.outerCyclePoint) =
      Protocol.eq input.outerCyclePoint point := extend_eq _ _
  rw [he]
  have variant := variant_counts native input.slotPoint point (trace data) inst (read data)
  have shift := shift_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  have compare := compare_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  have branch := branch_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  have memory := memory_source native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  have narrow := memory_narrow native input.slotPoint point (trace data) (inst.decodeStraddle (read data))
  dsimp only [sel, router, values, records, occ]
  rw [source_width]
  fin_cases index
  · simp [source_column, memberCatalogueRouter, Protocol.Router.toLane, selectors, extend_constant,
      routerTerm, Composition.routerTerm, routerValues, memberOutput, variant, -mul_eq_mul_left_iff]
    exact variant_distribute _ _ _ _
  · simp [source_column, memberCatalogueRouter, Protocol.Router.toLane, selectors,
      routerTerm, Composition.routerTerm, routerValues, memberOutput, shift, -mul_eq_mul_left_iff]
    simp only [mul_assoc]
    rfl
  · cases native.configuration.zicclsm <;>
      simp [source_column, memberCatalogueRouter, Protocol.Router.toLane, selectors, extend_constant,
        routerTerm, Composition.routerTerm, routerValues, memberOutput, CycleValues.incrementValue,
        memory, narrow, -mul_eq_mul_left_iff] <;>
      simp only [mul_assoc] <;> rfl
  all_goals
    simp [source_column, memberCatalogueRouter, Protocol.Router.toLane, selectors, extend_constant,
      routerTerm, Composition.routerTerm, routerValues, memberOutput, compare, branch,
      -mul_eq_mul_left_iff]
    simp only [mul_assoc]
    rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles
/-- The configured terminal recovers the five summands. The Zicclsm bit determines
the Memory width. Only the families of this header can have nonzero counts. -/
theorem router_terminal (_scope : shape.configuration.InScope = true) (_rows : NativeRows inst native)
    (read : bundle.Data → Witness shape) (input : Cycles.Input admitted)
    (placement : PortPlacement (PortGeometry.ofAdmitted inst.admitted) view) (advice : Bool) :
    let configured := nativeRouter native trace (inst.decodeStraddle ∘ read) input
      (PortGeometry.ofAdmitted inst.admitted) placement.tables advice
    configured.OutputContract ∧ configured.batch.toMemberBatch.HonestOpenings ∧
      configured.batch.toMemberBatch.TerminalAgrees := by
  refine ⟨fun _ _ _ => ⟨rfl, rfl, rfl⟩, fun _ _ _ => rfl, ?_⟩
  intro linked point opening data reported index
  let occ := (PortGeometry.ofAdmitted inst.admitted).occupied
  let records := inst.decodeStraddle ∘ read
  change opening = routerValues native trace records input (occ .load) advice (occ .store)
    point data at reported
  subst opening
  refine (router_product native trace inst read input advice point data index).symm.trans ?_
  change _ = (Cycles.cycleProduct (FixedCycleCoordinates.initial admitted)
    (factors native trace records input (occ .load) index data)).eval point
  simp only [Cycles.cycleProduct, restrictedCycleTable, FixedCycleCoordinates.initial,
    CMvPolynomial.eval_mul, initial_table, bridge_mle, records, occ]

/-- The gather reads the shared native values. The bridge read plan supplies only
the additional openings and the straddle families contribute no advice count. -/
theorem gather_openings (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (bridge : BridgeView bundle) (_matched : live.Matches read bridge)
    (placement : PortPlacement (portGeometry inst bridge.straddleLoad bridge.straddleStore)
      (committedTable bridge))
    (coverage : CoverageOutput bridge.logRecords bridge.sourceCount bridge.registration.endpointCount)
    (record : SlotRecord bridge) (reads : List BridgeRead)
    (ordered : ReadPlanMatches bridge reads.get) :
    (gatherHost inst bridge placement coverage record reads).OpeningsAgree := by
  refine ⟨ordered, ?_, ?_⟩
  · intro linked point opening data reported
    change opening = routerValues bridge.bytecode bridge.trace bridge.straddles
      record.projectInput bridge.straddleLoad true bridge.straddleStore point data at reported
    subst opening
    exact ⟨gather_sources bridge record point data, shared_words bridge.bytecode bridge.trace
      bridge.straddles placement record.projectInput true linked point data⟩
  · intro output data reported _
    change output.native.2.1 = routerValues bridge.bytecode bridge.trace bridge.straddles
      record.projectInput bridge.straddleLoad true bridge.straddleStore output.native.1 data at reported
    change output.native.2.1.adviceValue = multilinearAt output.native.1
      (bridge.adviceTable data) ∧ 0 = multilinearAt output.native.1 (bridge.otherCountTable data)
    rw [reported, bridge_mle, bridge_mle]
    exact ⟨rfl, (extend_constant output.native.1 0).symm⟩

/-- The column query of the two-oracle branch still reads the original sheets. -/
theorem extended_agrees (live : LivePlan inst) (bridge : BridgeView live.front.stage.extended)
    (matched : live.Matches Prod.fst bridge) : (live.extendedAccess bridge).Agrees := by
  intro data x r
  refine (column_answer (shape := shape) matched.sheets matched.native.1 data.1 x r).trans ?_
  apply congrArg (mleAt x)
  funext z
  apply congrArg (mleAt r)
  funext j
  exact congrArg (fun b : Bool => if b then (1 : F128) else 0)
    (matched.cells data j (Openings.committedColumn (committedTable bridge) z)).symm

end

end BinaryJoltQed.Piop.Composition.Configured
