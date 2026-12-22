import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedPorts
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EpochReadChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedBind
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PacketClaims
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedCount
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReturnedLinks

/-!
# The occupied slot and crossing claims at one evaluated history

The read input protects the slot's RAM fields at the earlier bit point. The
returned memory claims supply the port members at the selected cycle point.
Only the combined weight equation is needed at the sampled crossing scale.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Protocol EvalContext Router.Cycles Integer.Bridge
open Router.Slots.Virtual (VirtualOutput honestPortFields)
open Reduce.Cycles (TableView CanonicalClaimsHold sheetZero pointOf AddedColumnClaim)
open Reduce.Ports (occupiedFamilies)
open Reduce.Ports.Epoch1 (Draws kinds placedRows portProtocolSpec)
open private occupied_gathers from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedBind
open private bound_projection virtual_type from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
open private Native.noPortGroups from BinaryJoltQed.Piop.Composition.Defs.Reduction.Native
open private low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private increment_columns from BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns

variable {a : Admitted} {o : ConfiguredOracles a} {view : TableView a o.bundle}
    {p : Placement view}

private theorem cycle_wire {host : JoinHost a o} (s : CycleSource host p)
    (stmt : host.Statement) (d : o.bundle.Data) (tr : OracleTranscript s.checkedSpec)
    (passed : ∀ chk ∈ ((s.run stmt).eval d tr).1, chk.holds = true) :
    ((s.run stmt).eval d tr).2.1.after.output.linked.statement = stmt ∧
      host.registered.splits (host.slots stmt) = true := by
  let spec := host.runSpec (keyBatch host s.links).toBatch
  let after := FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done
  obtain ⟨u, v, rfl⟩ : ∃ u v, Generic.Transcript.append spec (fun _ => after) u v = tr :=
    ⟨_, _, Generic.Transcript.append_split spec (fun _ => after) tr⟩
  obtain ⟨post, ⟨⟩, rfl⟩ :
      ∃ (post : OracleTranscript host.afterBatchSpec) (last : OracleTranscript OracleProtocolSpec.done),
        Generic.Transcript.append host.afterBatchSpec (fun _ => OracleProtocolSpec.done) post last = v :=
    ⟨_, _, Generic.Transcript.append_split _ _ v⟩
  unfold CycleSource.run at passed ⊢
  erw [Choreo.eval_bind] at passed
  erw [Choreo.eval_bind]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval_bind]
  obtain ⟨_, _, _, _, same, _, link, _⟩ := s.runWith_shape stmt d u
  exact ⟨(congrArg (fun l : LinkedStatement host.Statement host.phase => l.statement) link).trans same,
    (s.runWith_pass stmt d u (fun chk hc => passed chk (List.mem_append_left _ hc))).1⟩

private theorem read_input (c : Memory.Read.ReadConfig) (B : OracleBundle)
    (trace : B.Data → Memory.Read.ReadBits c) (r : Memory.Read.ReadInput c) (target : Option F128)
    (plan : Memory.Read.PortPlan) (hooks : Memory.Read.PortHooks c B plan) (d : B.Data)
    (h : (EpochReadChecked.configuredClaims c r target plan, d) ∈
      Memory.Read.configuredInputLanguage c B trace plan hooks) :
    Memory.Read.ConfiguredInputHolds c trace hooks r (fun _ => target.getD 0) d := by
  cases plan with
  | cons => exact h
  | nil =>
    have eq : Memory.Read.ConfiguredInput.memory (config := c) []
        (EpochReadChecked.configuredClaims c r target []) =
        (fun _ => target.getD 0) := by
      funext i
      exact Fin.elim0 i
    rw [← eq]
    exact h

section History

open Memory.Read.Epoch1
open Ports.Epoch1 (portWrite CommittedRecord)
open Constraints.Run.Epoch1 (crossingPort)
open private ignore_loads writer_list from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
open private Reduce.Ports.Epoch1.live_length from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Memory
open private Memory.Read.Epoch1.charP_of_two from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records

-- This is an identity of field tables. It needs no exclusion between readers and writers.
private theorem ram_history (plan : Native o p) (d : o.bundle.Data)
    (s : MemorySources o.bundle) (same : s.records = plan.source.records) :
    Memory.Read.portRamRead (readConfig plan.program)
      (readHooks (geometry := portGeometry p.frame) plan.program s) (plan.trace d) d =
    Constraints.Run.Epoch1.ramRead a.widths (fieldTable (plan.trace d)) (plan.rows d)
      plan.program.pub := by
  let g := portGeometry p.frame
  have writers : allWrites (fun (_ : Fin (Memory.Read.writerCount (readPlan g).toPortPlan))
      data => s.records .store data) d = plan.source.records .store d := by
    rw [same, allWrites]
    apply writer_list g (plan.source.records .store d)
    intro absent
    have noRanks : p.frame.ranks .store = 0 := by
      simpa [g, portGeometry] using absent
    have empty := p.frame.census_live_le_ranks .store
    rw [noRanks] at empty
    apply List.eq_nil_of_length_eq_zero
    rw [plan.source.records_eq d, Reduce.Ports.Epoch1.live_length]
    exact Nat.eq_zero_of_le_zero empty
  have writes (l w : ℕ) :
      portWrite ((plan.rows d).map crossingPort) l w =
        portWrite (plan.source.records .store d) l w := by
    rw [Native.rows, List.map_append]
    refine ignore_loads _ _ _ _ ?_
    intro r hr
    obtain ⟨row, hm, rfl⟩ := List.mem_map.mp hr
    obtain ⟨rank, _, found⟩ := List.mem_filterMap.mp hm
    obtain ⟨⟨flag, _⟩, _, rfl⟩ := Option.map_eq_some_iff.mp found
    have loads : ∀ pair ∈ Straddle.Family.load.pairs, pair.kind.isStore = false := by decide
    rw [crossingPort, CommittedRecord.writeAt_ofCrossing]
    simp [loads (Straddle.Family.load.pair flag) (List.get_mem _ _)]
  have : CharP F128 2 := Memory.Read.Epoch1.charP_of_two CharTwo.add_self_eq_zero
  have inc (k : Fin (2 ^ a.logKRam)) (i : Fin 64) (j : Fin (2 ^ a.logT)) :
      Memory.Read.portWrites (readConfig plan.program) (readHooks (geometry := g) plan.program s)
        d k i j = Constraints.Run.Epoch1.recordIncrement (R := F128) a.widths (plan.rows d) k i j := by
    refine (portWrites_recordHooks (config := readConfig plan.program) (oracle := o.bundle)
      CharTwo.add_self_eq_zero (readPlan g) (fun l data => s.reads (readerFamily g l) data)
      (fun _ data => s.records .store data) d k i j).trans ?_
    rw [writers, Constraints.Run.Epoch1.recordIncrement_eq, Constraints.Run.Epoch1.recordDelta, writes]
    rfl
  funext i j
  unfold Memory.Read.portRamRead Constraints.Run.Epoch1.ramRead
  refine Finset.sum_congr rfl fun k _ => congrArg (_ * ·) ?_
  unfold Memory.Read.portRamVal Constraints.Run.Epoch1.ramVal
  refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun l _ => ?_)
  exact congrArg₂ (· * ·) rfl (inc k i l)

end History

section Openings

private theorem cycle_value {k : ℕ} (x : Fin k → F128) (r : Fin a.logT → F128)
    (f : Fin (2 ^ k) → Fin (2 ^ a.logT) → F128) :
    Memory.Read.twoPartValue x r f = Router.Cycles.tableAt a f x r :=
  (sum_table x r f).symm

variable (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data)
    (m : MemoryClaims (geometry := portGeometry p.frame) plan.source.native view
      ((Crossings.fromRouter y.after).sources plan.source.records))

set_option maxHeartbeats 1500000 in
private theorem base_opening
    (read : Memory.Read.ConfiguredReadsHold (readConfig plan.program) plan.trace
      (readHooks (geometry := portGeometry p.frame) plan.program
        ((Crossings.fromRouter y.after).sources plan.source.records))
      (y.reads plan.program).toInput
      (fun _ => (slotTarget (portGeometry p.frame) y.fields).getD 0) d)
    (bc : Memory.Bytecode.ConfiguredClaimsHold a plan.source.native (bytecodeOccupancy p.frame)
      (plan.source.bytecode y m) (plan.trace d))
    (output : Memory.Bytecode.ConfiguredOutput a plan.source.native (bytecodeOccupancy p.frame))
    (canonical : CanonicalClaimsHold (plan.source.nativeInput y m output)
      (fieldTable (plan.trace d))) :
    let out := (keyBatch plan.host plan.source.links).joinOutput y.result
    (plan.host.cells out).base =
      (plan.opening (plan.input out.linked.statement) out.point d).cells.base := by
  dsimp only
  rw [← y.same]
  have unpack {n : ℕ} (x : Fin n → F128) : pointOf (Vector.ofFn x) = x := by
    funext i
    simp [pointOf]
  unfold CanonicalClaimsHold at canonical
  simp only [CycleSource.nativeInput, unpack] at canonical
  have point : (y.reads plan.program).toInput.p = slice (plan.source.slotPoint y) 0 6 :=
    low_bits (plan.source.slotPoint y)
  have h₁ := read.rs1
  have h₂ := read.rs2
  have h₃ := read.rdPre
  have h₄ := read.ramRead
  rw [point] at h₁ h₂ h₃ h₄
  rw [ram_history plan d ((Crossings.fromRouter y.after).sources plan.source.records) rfl] at h₄
  apply (Verifier.Stages.Router.Cycles.Values.mk.injEq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _).mpr
  refine ⟨h₁.trans (cycle_value (a := a) _ _ _), h₂.trans (cycle_value (a := a) _ _ _),
    h₃.trans (cycle_value (a := a) _ _ _), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    h₄.trans (cycle_value (a := a) _ _ _),
    ?_, ?_, ?_, canonical.2.2.2.2.2.2.1⟩
  · exact congrArg (fun c => c.imm) bc.1
  · exact congrArg (fun c => c.fallThroughPC) bc.1
  · exact congrArg (fun c => c.pcPlusImm) bc.1
  · exact congrArg (fun c => c.pc) bc.1
  · exact congrArg (fun c => c.nextPC) bc.1
  · exact canonical.2.2.2.1.trans (cycle_value (a := a) _ _ _)
  · exact congrArg (fun c => c.variant) bc.1
  · exact congrArg (fun c => c.shiftKind) bc.1
  · exact canonical.2.2.2.2.1.trans (cycle_value (a := a) _ _ _)
  · exact canonical.2.2.2.2.2.1.trans (cycle_value (a := a) _ _ _)
  · exact congrArg (fun c => c.accessKind) bc.1
  · exact congrArg (fun c => c.keyKind) bc.1
  · exact congrArg (fun c => c.branch) bc.1

private theorem cast_shared {advice l s l' s' : Bool} (hl : l = l') (hs : s = s')
    (values : CycleValues advice l s) (keys : StraddleOpening l s)
    (inc code address : F128) :
    let v := cast (congrArg₂ (CycleValues advice) hl hs) values
    let k := cast (congrArg₂ StraddleOpening hl hs) keys
    (∀ h, v.increment h = inc) →
    (∀ h, (k.cells h).code = code) →
    (∀ h, (k.cells h).address = address) →
    values.increment = (fun _ => inc) ∧ keys.cells = (fun _ => ⟨code, address⟩) := by
  subst l'
  subst s'
  intro v k hi hc ha
  refine ⟨funext hi, funext fun h => ?_⟩
  exact (Straddle.RouterCells.mk.injEq _ _ _ _).mpr ⟨hc h, ha h⟩

set_option maxHeartbeats 800000 in
private theorem shared_columns
    (bc : Memory.Bytecode.ConfiguredClaimsHold a plan.source.native (bytecodeOccupancy p.frame)
      (plan.source.bytecode y m) (plan.trace d))
    (rows : (fun j => sheetZero (view.traceRow d j)) = fieldTable (plan.trace d))
    (bridge : p.frame.placement.integer.isSome = true → Option (AddedColumnClaim 256))
    (added : PacketClaims.Added view (plan.source.addedColumns y bridge) d
      (plan.host.cyclePoint y.after.output)) :
    let r := plan.host.cyclePoint y.after.output
    let x := slice (plan.host.native.batch.outputSlotPoint (plan.host.nativeOut y.after.output)) 0 6
    let bits := fieldTable (plan.trace d)
    (∀ h, (plan.source.keyOpenings y).values.increment h =
      Router.Cycles.tableAt a (Tables.incTable bits) x r) ∧
    (∀ h, ((plan.source.keyOpenings y).cells.cells h).code =
      Straddle.tableValue (Tables.fetch a.widths bits (Memory.Bytecode.straddleRowTable plan.program)) r) ∧
    (∀ h, ((plan.source.keyOpenings y).cells.cells h).address =
      Straddle.tableValue (fun j => addressValue a.widths x (plan.trace d j)) r) := by
  intro r x bits
  have columns (c) (mem : c ∈ plan.source.addedColumns y bridge) :
      c.value = ∑ j, Protocol.eq r (Protocol.bits j) * ∑ i, c.columnWeight i * bits j i := by
    unfold bits
    rw [← rows]
    exact added c mem
  refine ⟨?_, ?_, ?_⟩
  · intro h
    refine (columns ⟨(BridgeRead.weight x · .increment),
      (plan.source.keyOpenings y).values.increment h⟩ ?_).trans ?_
    · apply List.mem_append_left
      apply List.mem_append_left
      rw [dite_eq_left (show (portGeometry p.frame).occupied .load = true from h)]
      exact List.mem_cons_self
    · refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
      exact (increment_columns bits j x).symm
  · intro h
    rw [Straddle.tableValue, Router.Cycles.eval_table_eq_mleAt]
    exact (plan.source.bytecode_kind y m h).symm.trans (bc.2.2 h)
  · intro h
    rw [Straddle.tableValue, Router.Cycles.eval_table_eq_mleAt]
    refine (columns ⟨(fun i => addressValue p.frame.widths x (fun b => b == i)),
      ((plan.source.keyOpenings y).cells.cells h).address⟩ ?_).trans ?_
    · apply List.mem_append_right
      rw [dite_eq_left (show (bytecodeOccupancy p.frame).straddle = true from h)]
      exact List.mem_cons_self
    · rw [p.widths]
      refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
      exact (address_linear a.widths x (plan.trace d j)).symm

-- Align the two source functions before evaluating the shared polynomials.
private theorem shared_tables (out : plan.host.Output) :
    let r := plan.host.cyclePoint out
    let x := slice (plan.host.native.batch.outputSlotPoint (plan.host.nativeOut out)) 0 6
    let bits := fieldTable (plan.trace d)
    (plan.source.links.openingAt out.linked out.point d).cells = fun _ =>
      ⟨Straddle.tableValue (Tables.fetch a.widths bits (Memory.Bytecode.straddleRowTable plan.program)) r,
        Straddle.tableValue (fun j => addressValue a.widths x (plan.trace d j)) r⟩ := by
  intro r x bits
  have code : plan.source.links.shared out.linked d .code =
      Tables.fetch a.widths bits (Memory.Bytecode.straddleRowTable plan.program) := by
    funext j
    rfl
  have address : plan.source.links.shared out.linked d .address =
      fun j => addressValue a.widths x (plan.trace d j) := by
    funext j
    rfl
  have point : r = out.point := rfl
  dsimp only [KeyLinks.openingAt, StraddleLinks.openingAt, KeyLinks.toStraddleLinks]
  rw [code, address, point]

private theorem project_shared (inc code address : F128)
    (h : (∀ l, (plan.source.keyOpenings y).values.increment l = inc) ∧
      (∀ b, ((plan.source.keyOpenings y).cells.cells b).code = code) ∧
      (∀ b, ((plan.source.keyOpenings y).cells.cells b).address = address)) :
    let k := keyBatch plan.host plan.source.links
    let out := k.joinOutput y.result
    (plan.host.cells out).increment = (fun _ => inc) ∧
      (k.crossing y.result).cells = (fun _ => ⟨code, address⟩) := by
  intro k out
  let fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced p.frame) y.families
  exact cast_shared fit.load fit.store (plan.host.cells out) (k.crossing y.result)
    inc code address h.1 h.2.1 h.2.2

private theorem increment_table (out : plan.host.Output) :
    let r := plan.host.cyclePoint out
    let x := slice (plan.host.native.batch.outputSlotPoint (plan.host.nativeOut out)) 0 6
    (plan.opening (plan.input out.linked.statement) out.point d).cells.increment =
      (fun _ => Router.Cycles.tableAt a (Tables.incTable (fieldTable (plan.trace d))) x r) := by
  rfl

set_option maxHeartbeats 800000 in
private theorem shared_opening
    (bc : Memory.Bytecode.ConfiguredClaimsHold a plan.source.native (bytecodeOccupancy p.frame)
      (plan.source.bytecode y m) (plan.trace d))
    (rows : (fun j => sheetZero (view.traceRow d j)) = fieldTable (plan.trace d))
    (bridge : p.frame.placement.integer.isSome = true → Option (AddedColumnClaim 256))
    (added : PacketClaims.Added view (plan.source.addedColumns y bridge) d
      (plan.host.cyclePoint y.after.output)) :
    let k := keyBatch plan.host plan.source.links
    let out := k.joinOutput y.result
    (plan.host.cells out).increment =
      (plan.opening (plan.input out.linked.statement) out.point d).cells.increment ∧
    (k.crossing y.result).cells = (plan.source.links.openingAt out.linked out.point d).cells := by
  intro k out
  have h := shared_columns plan y d m bc rows bridge added
  have reported := project_shared plan y _ _ _ h
  have same : y.after.output = out := y.same
  exact ⟨reported.1.trans ((increment_table plan d y.after.output).symm.trans
      (congrArg (fun u : plan.host.Output =>
        (plan.opening (plan.input u.linked.statement) u.point d).cells.increment) same)),
    reported.2.trans ((shared_tables plan d y.after.output).symm.trans
      (congrArg (fun u : plan.host.Output =>
        (plan.source.links.openingAt u.linked u.point d).cells) same))⟩

private theorem native_fields {l s : Bool} (x y : NativeCells false l s false)
    (base : x.cells.base = y.cells.base)
    (load : x.cells.loadCount = y.cells.loadCount)
    (store : x.cells.storeCount = y.cells.storeCount)
    (inc : x.cells.increment = y.cells.increment) : x = y := by
  apply (NativeCells.mk.injEq _ _ _ _).mpr
  refine ⟨(CycleValues.mk.injEq _ _ _ _ _ _ _ _ _ _).mpr
    ⟨base, ?_, load, store, inc⟩, ?_⟩ <;> funext h <;> cases h

private theorem empty_ports {f c : ℕ} {flavours : Fin f → ℕ} {owned : Bool}
    (hf : f = 0) (hc : c = 0) (ho : owned = false)
    (x y : PortLinkCells f flavours c owned) : x = y := by
  subst f
  subst c
  subst owned
  apply (PortLinkCells.mk.injEq _ _ _ _ _ _).mpr
  refine ⟨funext (fun i => Fin.elim0 i), funext (fun i => Fin.elim0 i), ?_⟩
  funext h
  cases h

private theorem native_claims (out : plan.host.Output)
    (base : (plan.host.cells out).base =
      (plan.opening (plan.input out.linked.statement) out.point d).cells.base)
    (load : (plan.host.cells out).loadCount =
      (plan.opening (plan.input out.linked.statement) out.point d).cells.loadCount)
    (store : (plan.host.cells out).storeCount =
      (plan.opening (plan.input out.linked.statement) out.point d).cells.storeCount)
    (inc : (plan.host.cells out).increment =
      (plan.opening (plan.input out.linked.statement) out.point d).cells.increment) :
    (out, d) ∈ plan.host.openingClaims := by
  have native := native_fields out.nativeOpening
    (plan.opening (plan.input out.linked.statement) out.point d) base load store inc
  obtain ⟨hf, hc, ho⟩ := Native.noPortGroups plan.load plan.store
  have ports := empty_ports hf hc ho out.portOpening
    (plan.host.ports.openingAt out.linked out.point d)
  exact ⟨native, ports, native, ports⟩

end Openings

set_option maxHeartbeats 1000000 in
/-- The cycle fields from one common memory return. The canonical address
witness can be retained existentially before the host draws. Only the two
links and the count are projected from the late equations. -/
theorem weight_post_of_returns (plan : Native o p)
    (y : CycleResult plan.host plan.source.links p) (data : o.bundle.Data)
    (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec
      (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))
    (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)))
    (z : Draws (.ofPlaced p.frame))
    (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1)
    (route : Route plan.source data) (dec : Decode plan.source data) :
    let source := plan.source
    let g := portGeometry p.frame
    let rp := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Memory.Read.Epoch1.readProtocol (readConfig source.native) o.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native sources)
      (reads.toInput, target)).eval data trRead
    let values := (Memory.Value.recordProtocol _
      (valueView (geometry := g) source.native view sources reads)
      (Memory.Read.ConfiguredOutput.native rp rd.2.1)).eval rd.2.2 trValue
    let claims : MemoryClaims (geometry := g) source.native view sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    Memory.Read.ConfiguredReadsHold (readConfig source.native) source.trace
      (readHooks (geometry := g) source.native sources) reads.toInput
      (fun _ => target.getD 0) data →
    CheckedPorts.BeforeCoefficients source y claims data →
    (∃ output, PacketClaims.Canonical view (source.nativeInput y claims output) data) →
    (∃ bridge : p.frame.placement.integer.isSome = true → Option (AddedColumnClaim 256),
      PacketClaims.Added view (source.addedColumns y bridge) data
        (plan.host.cyclePoint y.after.output)) →
    WeightPost source y data := by
  intro source g rp sources reads target rd values claims read before witness added
  obtain ⟨output, canonical⟩ := witness
  have rows : (fun j => sheetZero (view.traceRow data j)) = fieldTable (plan.trace data) :=
    RecordValueChecked.same_trace source y data binary
  have baseClaims := canonical.1
  rw [rows] at baseClaims
  obtain ⟨native, allMembers⟩ := (CheckedPorts.before_iff source y claims data).mp before
  have bc := native.2.1.1
  have base := base_opening plan y data claims read bc output baseClaims
  obtain ⟨bridge, columns⟩ := added
  obtain ⟨inc, shared⟩ := shared_opening plan y data claims bc rows bridge columns
  have links := source.links_of_members y data trRead trValue z dec (allMembers z)
  have counts := plan.counts_of_members y data claims z dec (by
    intro f on
    exact allMembers z f (List.mem_filter.mpr ⟨by cases f <;> simp, on⟩)
      .linkCount (by cases f <;> simp [kinds]))
  have openings := native_claims plan data ((keyBatch plan.host source.links).joinOutput y.result)
    base counts.1 counts.2 inc
  refine ⟨⟨openings, ?_, shared, links.1, route, dec⟩, links.2⟩
  intro _
  let out := (keyBatch plan.host source.links).joinOutput y.result
  change (List.ofFn out.values).take 0 =
    (plan.registered.honestOutputs data (plan.host.bitPoint out) (plan.host.cyclePoint out)).take 0
  simp only [List.take_zero]

variable {placed : Placement view}

set_option maxHeartbeats 1200000 in
/-- For the occupied continuation of `occupied_bind`, recover both protected
claims on the same history. The cycle checks supply the split, the full read
input supplies the universal folded claim, and the final reduction supplies
the native and added columns. Neither a positive live count nor a nonzero
crossing coefficient is needed.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
theorem occupied_slot_weights (base : Native o placed)
    (occupied : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (route : Straddle.Family → ℕ → ℕ) (samples : Selections placed.frame)
    (v : VirtualOutput ⟨a.logT⟩ (families placed.frame).exitShape) (data : o.bundle.Data) :
    let src := Placed.fixed placed base.program route
    let first := noM (oracles := o) placed base.absent
    let p : Native o placed :=
      { program := base.program
        configuration := base.configuration
        scope := base.scope
        absent := base.absent
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout first src samples }
    let same : p.host.exit = (families placed.frame).exitShape :=
      congrArg Join.Families.exitShape p.families
    let pack := virtual_type (domain := ⟨a.logT⟩) same (occupied_gathers p occupied)
    let stmt := p.binding.statement (cast pack v)
    let ports := v.port = honestPortFields a.logT p.host.registered.gathers
      (families placed.frame).exitShape v.alpha v.prefixPoint data
    let source := p.source
    let g := portGeometry placed.frame
    let rp := (readPlan g).toPortPlan
    (∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1) →
    (∀ f ∈ occupiedFamilies g, ∀ i < (placed.frame.census f).live,
      route f i = ((source.tables data f).table.row i).cycle) →
    Decode source data →
    (∀ j, ∀ c ∈ Layout.bytecodeChunks a.widths ++ Layout.ramChunks a.widths,
      Tables.OneHot (p.trace data j) c.1 c.2) →
    ∀ tr : OracleTranscript source.checkedSpec,
      let r := (source.run stmt).eval data tr
      let y := r.2.1
      (∀ chk ∈ r.1, chk.holds = true) →
      ∀ (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec rp a.logKRam a.logT))
        (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec a.logT
          (Memory.Read.writerCount rp)))
        (trBytecode : OracleTranscript (OracleProtocolSpec.challenge source.AddressCoefficients
          (FreeM.append (portProtocolSpec (.ofPlaced placed.frame) (addressShape a) [])
            fun _ => OracleProtocolSpec.done))),
        let sources := (Crossings.fromRouter y.after).sources source.records
        let reads := y.reads source.native
        let target := slotTarget g y.fields
        let hooks := readHooks (geometry := g) source.native sources
        let rd := (Memory.Read.Epoch1.readProtocol (readConfig source.native) o.bundle
          source.trace (readPlan g) hooks (reads.toInput, target)).eval data trRead
        let values := (Memory.Value.recordProtocol _
          (valueView (geometry := g) source.native view sources reads)
          (Memory.Read.ConfiguredOutput.native rp rd.2.1)).eval rd.2.2 trValue
        let claims : MemoryClaims (geometry := g) source.native view sources :=
          ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
        let out := ((source.bytecodeProtocol y claims [] ()).eval values.2.2 trBytecode).2.1
        let integer : placed.frame.placement.integer.isSome = true → IntegerClaims view :=
          fun h => False.elim (Bool.false_ne_true (base.absent.symm.trans h))
        (EpochReadChecked.configuredClaims (readConfig source.native) reads.toInput target rp, data) ∈
          Memory.Read.configuredInputLanguage (readConfig source.native) o.bundle source.trace rp hooks →
        CheckedPorts.BeforeCoefficients source y claims data →
        PacketClaims.Canonical view (source.nativeInput y claims out.address) data →
        PacketClaims.Added view (source.addedColumns y (fun i => (integer i).bridge)) data
          (p.host.cyclePoint y.after.output) →
        WeightPost source y data ∧ ports := by
  intro src first p same pack stmt ports source g rp binary agree dec hot tr r y passed
    trRead trValue trBytecode sources reads target hooks rd values claims out integer input before
    canonical added
  have routeOK : Route source data :=
    CrossingWeight.route_of_registration source data first route samples rfl agree
  have read := read_input (readConfig source.native) o.bundle source.trace reads.toInput target
    rp hooks data input
  refine ⟨weight_post_of_returns p y data trRead trValue out.ports.draws binary routeOK dec
    read.toConfiguredReadsHold before ⟨out.address, canonical⟩
    ⟨fun i => (integer i).bridge, added⟩, ?_⟩
  obtain ⟨wire, pass⟩ := cycle_wire source stmt data tr passed
  have present := occupied_gathers p occupied
  obtain ⟨_, split, parts⟩ := bound_projection p.binding same present pack v
  have existsSplit : (p.host.registered.ofOutput v).isSome := split.symm.trans pass
  obtain ⟨xs, hx⟩ := Option.isSome_iff_exists.mp existsSplit
  have hj : p.host.joined stmt = xs := parts.trans (by rw [hx]; rfl)
  have actual : p.registered.split v.pending v.portExit = some (p.host.joined stmt) := by
    rw [hj]
    exact hx
  exact slot_ports_of_folded (o := o) placed base.program base.configuration base.scope
    base.absent route samples y _ same present pack v data wire actual dec hot read.portReads

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
