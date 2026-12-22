import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Machine.Run.Proofs.Complete
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.EncodingReplay
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.CycleReturns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.SlotPrefix

/-!
# The honest memory input with empty live crossing ranges

The census controls the record sums. Capacity still controls registration,
the slot exit and the draws in the configured read. The original machine
sheets supply native protection and final output even for an idle writer.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.IdleReadInput

open Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle Committed reader)
open CrossingRegistration

section Execution

open Constraints.Run.Epoch1 (selectedRowsOfFrame)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open private Machine.Run.Replay.outputs from BinaryJoltQed.Machine.Run.Proofs.Complete
open private Machine.Run.AlignedEncoding.outputs from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.EncodingReplay

variable {s : Shape} (i : Instance s) (d : (Bundle s).Data)

private def NativeIO (t : ℕ) (w : ChunkWidths) (pub : PublicRows (logKRam w) (logKBytecode w))
    (ws : List (ℕ × ℕ)) (table : Fin (2 ^ t) → Fin 256 → Bool) : Prop :=
  let b := fun j c => (ofBool (table j c) : F128)
  Protocol.ProtectedStoresKeep w b pub ws ∧ Constraints.Run.Epoch1.OutputsAgree w b [] pub

-- Project only the columns used by the two native checks. Spare columns
-- of sheet zero can contain the reserved tables.
private theorem transfer {t : ℕ} {w : ChunkWidths}
    {pub : PublicRows (logKRam w) (logKBytecode w)} {ws : List (ℕ × ℕ)}
    {B C : Fin (2 ^ t) → Fin 256 → Bool}
    (agree : Constraints.Run.NativeAgree w B C) (io : NativeIO t w pub ws C) :
    NativeIO t w pub ws B := by
  have reads := agree.reads F128
  constructor
  · unfold Protocol.ProtectedStoresKeep Protocol.Tables.store
    rw [reads.ramEq, reads.incEq, reads.fetchEq]
    exact io.1
  · unfold Constraints.Run.Epoch1.OutputsAgree Constraints.Run.Epoch1.ramFinal
      Protocol.Tables.ramFinal Protocol.Tables.store
    rw [reads.ramEq, reads.incEq, reads.fetchEq]
    exact io.2

-- The history permutation bounds the executed list even when the physical
-- table has room for records. Both scans have empty crossing updates.
private theorem replay (off : s.placement.integer = none)
    (idle : ∀ f, (i.frame.census f).live = 0) (h : Committed i d) :
    NativeIO s.logT i.frame.widths (rows i) i.base.protectedWords
      (d.2 ⟨0, Nat.two_pow_pos _⟩) := by
  obtain ⟨tab, rs, ms, enc, _, fits, _, proj, bundle, _⟩ := h.encoding
  have empty : rs = [] := by
    have scan : Placed.rows (IndexedOuter.placement i) d = [] := by
      rw [Placed.rows, (bundle.2.idle .load (idle .load)).1,
        (bundle.2.idle .store (idle .store)).1, List.nil_append]
    apply List.eq_nil_of_length_eq_zero
    have perm := bundle.2.history.length_eq.symm
    rw [scan, List.length_map, List.length_nil] at perm
    exact perm
  have noM : ms = [] := by
    cases ms with
    | nil => rfl
    | cons x xs =>
      have zero := (fits.1 x.op).trans
        (((IndexedOuter.unreserved off i).2.2.2 (Integer.Records.MOpcode.index x.op)).2)
      simp at zero
  subst rs ms
  refine transfer (t := s.logT) (w := i.frame.widths) (C := tab) proj.native ?_
  obtain ⟨_, prem⟩ := h.execution.finalState
  have normal := MachineProof.noExpansion (cfg := s.configuration) i.scope
  cases enabled : s.configuration.zicclsm with
  | true =>
    exact ⟨(Machine.Run.Replay.protection ⟨enabled, normal⟩ prem enc.toHonestEncoding
        F128 _ h.execution.keeps).1,
      Machine.Run.Replay.outputs ⟨enabled, normal⟩ prem enc.toHonestEncoding F128⟩
  | false =>
    have lines : s.configuration.BaseLines ∧ i.source.Aligned :=
      ⟨⟨enabled, normal⟩, h.execution.valid.programAligned⟩
    exact ⟨(Machine.Run.AlignedEncoding.protection lines prem enc.toHonestEncoding
        F128 _ h.execution.keeps).1,
      Machine.Run.AlignedEncoding.outputs lines prem enc.toHonestEncoding F128⟩

private theorem reader_io (off : s.placement.integer = none)
    (idle : ∀ f, (i.frame.census f).live = 0) (h : Committed i d) :
    let r := reader i
    NativeIO r.admitted.logT r.admitted.widths r.program.pub r.admitted.protectedWords
      (MachineRows.nativeTrace i d) := by
  intro r
  obtain ⟨pub, _⟩ := selectedRowsOfFrame i.frame i.base i.source i.sourceProgram
    rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1
  have move (t : ℕ) (w : ChunkWidths) (p : PublicRows (logKRam w) (logKBytecode w))
      (ht : t = s.logT) (hw : w = i.frame.widths) (hp : HEq p (rows i)) :
      NativeIO t w p i.base.protectedWords
        (fun j => d.2 ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) ht) j)) := by
    subst t w
    obtain rfl := eq_of_heq hp
    exact replay i d off idle h
  have trace : MachineRows.nativeTrace i d =
      (Original.oracles i.frame r.admitted r.time).trace d.2 :=
    (r.physical d.2).2.2.2.1
  rw [r.protection, trace]
  exact move _ _ r.program.pub r.time.symm r.widths.symm (r.pub.trans pub.symm)

end Execution

open Interactive Verifier
open Router.Cycles (ConfiguredOracles)
open Reduce.Cycles (TableView)

variable {a : Admitted} {o : ConfiguredOracles a} {view : TableView a o.bundle}
    {p : Placement view} (plan : Native o p)
    (y : CycleResult plan.host plan.source.links p) (d : o.bundle.Data)

section Exit

open Router.Cycles
open Router.Slots.Virtual
open VirtualOperands (ExitShape routedSum)
open private CrossingRegistration.lane_eval CrossingRegistration.parts_sum from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
open private CrossingRegistration.paired from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges
open private CrossingRegistration.field_at from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory
open private Native.honest_parts from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin

-- Only the two RAM products contribute to this route. Their live weights
-- vanish before evaluation, independently of either old-word table.
private theorem idle_pair {B : OracleBundle} (logT : ℕ) (data : B.Data)
    (c : Join.CrossingGather B) (alpha : F128) (x : Fin 6 → F128) (idle : c.table.live = 0) :
    routedSum (gatherParts logT [c.gather, c.ram] alpha x data) .memory = 0 := by
  let src := fun l : Fin 2 =>
    c.ramSources.old data (Ports.PortId.ofStraddle c.family).familyIndex l.val
  let poly := fun l : Fin 2 =>
    bitPolynomial c.table.logRecords (liveWeight c.table (c.laneWeight l)) (src l)
  have pair : routedSum (gatherParts logT [c.gather, c.ram] alpha x data) .memory =
      alpha * MvPolynomial.eval x (poly 0) + alpha * MvPolynomial.eval x (poly 1) := by
    simp [routedSum, gatherParts, Join.CrossingGather.gather, Join.CrossingGather.ram,
      RoutedGather.ofRam, OffsetWeight.products, Product.polynomial, Product.indexedWeight,
      Product.logLength, poly, src, Bool.beq_eq_decide_eq]
  have fits : c.table.live ≤ 2 ^ c.table.logRecords := c.valid.1.trans c.valid.2
  rw [pair]
  unfold poly
  rewrite [CrossingRegistration.lane_eval _ _ _ _ _ fits,
    CrossingRegistration.lane_eval _ _ _ _ _ fits, idle]
  simp

include y in
private theorem idle_sum (idle : ∀ f, (p.frame.census f).live = 0)
    (alpha : F128) (x : Fin 6 → F128) :
    routedSum (gatherParts a.logT plan.host.registered.gathers alpha x d) .memory = 0 := by
  have pairs : plan.host.registered.gathers = plan.host.registered.crossings.flatMap
      (fun c => [c.gather, c.ram]) :=
    CrossingRegistration.paired a.logT plan.load plan.store plan.loadKind plan.storeKind
  rw [pairs, CrossingRegistration.parts_sum, ← (plan.host.crossingInputs_order y.after).1,
    List.map_map]
  refine List.sum_eq_zero fun z hz => ?_
  obtain ⟨c, mem, rfl⟩ := List.mem_map.mp hz
  refine idle_pair a.logT d c.crossing alpha x ?_
  change c.crossing.shape.census.live = 0
  rw [(y.layout.2 c mem).1]
  exact idle c.crossing.family

private theorem field_zero (e : ExitShape) (b : Bool) (shape : e = .slots 0 b)
    (parts : List (VirtualOperands.Route × F128)) (zero : routedSum parts .memory = 0)
    (j : Fin e.fieldCount) :
    (VirtualOperands.honestExit e parts).fields.getD j.val 0 = 0 := by
  subst e
  cases b with
  | false => exact Fin.elim0 j
  | true =>
    change Fin 1 at j
    fin_cases j
    exact zero

private theorem target_of_fields (g : Reduce.Ports.PortGeometry)
    (fields : Fin (memoryExitShape g).fieldCount → F128) (zero : ∀ j, fields j = 0) :
    slotTarget g fields =
      if g.occupied .load || g.occupied .store then some 0 else none := by
  rw [show fields = fun _ => 0 from funext zero]
  unfold slotTarget memoryExitShape
  cases g.occupied .load <;> cases g.occupied .store <;> rfl

/-- An occupied family keeps the shared memory field, including the store-only
case. The slot message is read through this cycle's own linked statement.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
theorem idle_target (idle : ∀ f, (p.frame.census f).live = 0)
    (honest : (plan.host.slots y.after.output.linked.statement, d) ∈
      configuredHonestOutputLanguage plan.source.routing plan.host.exit
        plan.host.registered.gathers) :
    let g := portGeometry p.frame
    slotTarget g y.fields = if g.occupied .load || g.occupied .store then some 0 else none := by
  intro g
  have shape : plan.host.exit = memoryExitShape g :=
    (congrArg Join.Families.exitShape y.families).trans (cycleFamilies_exit _ _)
  apply target_of_fields
  intro j
  dsimp only [CycleResult.fields, Function.comp_apply]
  rw [CrossingRegistration.field_at]
  cases pre : Join.prefixOf (domain := ⟨a.logT⟩) (exit := plan.host.exit)
      plan.host.registered.gathers (plan.host.slots y.after.output.linked.statement) with
  | none => rfl
  | some v =>
    have truth := (Native.honest_parts (exit := plan.host.exit) plan.source.routing
      plan.host.registered.gathers (plan.host.slots y.after.output.linked.statement) d honest).2 v pre
    have sent : v.port = honestPortFields a.logT plan.host.registered.gathers plan.host.exit
        v.alpha v.prefixPoint d := truth.2.2
    change v.port (Fin.cast (congrArg ExitShape.fieldCount shape.symm) j) = 0
    rw [sent]
    exact field_zero plan.host.exit (g.occupied .load || g.occupied .store) shape
      (gatherParts a.logT plan.host.registered.gathers v.alpha v.prefixPoint d)
      (idle_sum plan y d idle v.alpha v.prefixPoint)
      (Fin.cast (congrArg ExitShape.fieldCount shape.symm) j)

end Exit

open Memory.Read
open MachineTail (hooksAt FourOpenings InputAt)

section Access

open Memory.Read.Epoch1 (readShare writeBits readTable_toPortPlan
  foldedReadsHold_iff_virtualReadsHold)

/-- These are the accessors and writers of the reserved plan, at every draw
of that plan. Only the zero memory claim is asserted for a virtual reader. -/
structure EmptyAccess : Prop where
  rows : plan.rows d = []
  records : ∀ f, plan.source.records f d = []
  virtual : ∀ i k j, (hooksAt plan y).virtualRead i d k j = 0
  accesses : ∀ draws i k j, (hooksAt plan y).readTable draws i d k j = 0
  writers : ∀ i k z j, (hooksAt plan y).writeTable i d k z j = 0
  writes : ∀ k z j, portWrites (readConfig plan.program) (hooksAt plan y) d k z j = 0
  separated : PortReadsDisjoint (readConfig plan.program) (hooksAt plan y) (plan.trace d) d
  writeSeparated : WriteSupportsDisjoint (readConfig plan.program) (hooksAt plan y) (plan.trace d) d
  folded : ∀ x, FoldedReadsHold (readConfig plan.program) (hooksAt plan y)
    (plan.trace d) d x (fun _ => 0)

-- Reduce the two projections before instantiating the router weights.
private theorem empty_hooks {B : OracleBundle} (g : Reduce.Ports.PortGeometry)
    (n : Memory.Bytecode.NativeConfiguration a) (src : MemorySources B) (data : B.Data)
    (empty : ∀ f, src.records f data = []) :
    let h := readHooks (geometry := g) n src
    (∀ i k j, h.virtualRead i data k j = 0) ∧
    (∀ i k z j, h.writeTable i data k z j = 0) := by
  intro h
  constructor
  · intro i k j
    change readShare (src.records (readerFamily g i) data)
      (src.reads (readerFamily g i) data).memoryWeight k.val j.val = 0
    rewrite [empty]
    unfold readShare
    exact Finset.sum_eq_zero fun r _ => Fin.elim0 r
  · intro _ k z j
    change writeBits (src.records .store data) k.val z.val j.val = 0
    rewrite [empty]
    change (Straddle.wordBits (0 : BitVec 64) z.val : F128) = 0
    simp [Straddle.wordBits, Straddle.boolF]

/-- The public census cuts off both access sums. The same selected cycle
still supplies the weights and the store writer still uses its own address.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
theorem empty_access (idle : ∀ f, (p.frame.census f).live = 0) : EmptyAccess plan y d := by
  have live (f : Straddle.Family) : (plan.source.tables d f).table.live = [] := by
    have count : (plan.source.tables d f).table.census.live = 0 := idle f
    simp [Straddle.Table.live, count]
  have records (f : Straddle.Family) : plan.source.records f d = [] := by
    rw [CycleSource.records, live f, List.map_nil]
  let g := portGeometry p.frame
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  have shares := empty_hooks g plan.program src d records
  have virt : ∀ i k j, (hooksAt plan y).virtualRead i d k j = 0 := shares.1
  have access : ∀ draws i k j, (hooksAt plan y).readTable draws i d k j = 0 := by
    intro draws i k j
    rw [readTable_toPortPlan (readPlan g), virt, mul_zero]
  have writer : ∀ i k z j, (hooksAt plan y).writeTable i d k z j = 0 := shares.2
  have writes : ∀ k z j, portWrites (readConfig plan.program) (hooksAt plan y) d k z j = 0 :=
    fun k z j => Finset.sum_eq_zero fun i _ => writer i k z j
  refine ⟨?_, records, virt, access, writer, writes, ?_, ?_, ?_⟩
  · change (plan.source.tables d .load).table.live ++ (plan.source.tables d .store).table.live = []
    rw [live, live, List.nil_append]
  · intro draws i k z j
    rw [access, zero_mul]
  · exact fun j => Or.inr fun k z => writes k z j
  · intro x
    apply (foldedReadsHold_iff_virtualReadsHold (readPlan g) (hooksAt plan y)
      (plan.trace d) d x (fun _ => 0)).mpr
    intro target
    simp [virt]

end Access

section Input

open Protocol
open private read_residuals from BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
open private low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private MachineTail.table_value from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.MachineTail

private theorem native_values (four : FourOpenings plan y d) :
    let r := (y.reads plan.program).toInput
    let b := fieldTable (plan.trace d)
    let pub := plan.program.pub
    r.rs1Value = twoPartValue r.p r.r₃ (Tables.rs1 a.widths b pub) ∧
    r.rs2Value = twoPartValue r.p r.r₃ (Tables.rs2 a.widths b pub) ∧
    r.rdPreValue = twoPartValue r.p r.r₃ (Tables.rdPre a.widths b pub) ∧
    r.ramReadValue = twoPartValue r.p r.r₃
      (Constraints.Run.Epoch1.ramRead a.widths b (plan.rows d) pub) := by
  intro r b pub
  have point : r.p = EvalContext.slice (plan.source.slotPoint y) 0 6 :=
    low_bits (plan.source.slotPoint y)
  have cell (v : F128) (t : Fin 64 → Fin (2 ^ a.logT) → F128) :
      v = twoPartValue r.p r.r₃ t ↔
        v = Router.Cycles.tableAt a t (EvalContext.slice (plan.source.slotPoint y) 0 6) r.r₃ := by
    rw [point]
    exact iff_of_eq (congrArg (v = ·) (MachineTail.table_value a _ _ t))
  exact ⟨(cell r.rs1Value (Tables.rs1 a.widths b pub)).mpr four.1,
    (cell r.rs2Value (Tables.rs2 a.widths b pub)).mpr four.2.1,
    (cell r.rdPreValue (Tables.rdPre a.widths b pub)).mpr four.2.2.1,
    (cell r.ramReadValue (Constraints.Run.Epoch1.ramRead a.widths b (plan.rows d) pub)).mpr
      four.2.2.2⟩

private theorem input_of_openings
    (io : NativeIO a.logT a.widths plan.program.pub a.protectedWords (plan.trace d))
    (access : EmptyAccess plan y d)
    (target : (slotTarget (portGeometry p.frame) y.fields).getD 0 = 0)
    (four : FourOpenings plan y d) : InputAt plan y d := by
  let c := readConfig plan.program
  let h := hooksAt plan y
  let r := (y.reads plan.program).toInput
  let g := portGeometry p.frame
  have inc (k : Fin (2 ^ c.logKRam)) (z : Fin 64) (j : Fin (2 ^ c.logT)) :
      portWrites c h d k z j = Constraints.Run.Epoch1.recordIncrement a.widths [] k z j :=
    access.writes k z j
  have stable : ∀ k z j, Tables.protectedMask c.protectedWords k * portWrites c h d k z j = 0 := by
    intro k z j
    rw [access.writes, mul_zero]
  have outputs : ConfiguredOutputsAgree c h (plan.trace d) d := by
    intro k z
    simp only [portRamFinal, inc]
    exact io.2 k z
  have ram : portRamRead c h (plan.trace d) d =
      Constraints.Run.Epoch1.ramRead a.widths (fieldTable (plan.trace d))
        (plan.rows d) plan.program.pub := by
    rw [access.rows]
    funext z j
    simp only [portRamRead, portRamVal, inc]
    rfl
  obtain ⟨rs1, rs2, rd, old⟩ := native_values plan y d four
  have zeros := read_residuals c h (plan.trace d) d r.p r.r₃ io.1 stable outputs
  have value : r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (plan.trace d) d) := by
    rw [ram]
    exact old
  have folded : FoldedReadsHold c h (plan.trace d) d r.p
      (fun _ => (slotTarget g y.fields).getD 0) := by
    rw [target]
    exact access.folded r.p
  exact (ReadSupport.configured_iff c o.bundle plan.source.trace r
    (slotTarget g y.fields) (readPlan g).toPortPlan h d).mpr
      ⟨⟨rs1, rs2, rd, value, access.separated, folded⟩, zeros.1, zeros.2⟩

end Input

section Supported

open Interaction OracleComp PFunctor

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)
    (out : ResumeCycles.Result off i route xs) (data : (Bundle s).Data)

set_option maxHeartbeats 800000 in
/-- The slot return supplies the honest port field. The cycle return supplies
the linked statement and the four native cells at its actual point. This is
the input needed in the continuation of `CycleReturns.complete_from_input`. -/
theorem of_returned (idle : ∀ f, (i.frame.census f).live = 0) (committed : Committed i data)
    (slot : SlotHandoff.Returned (ResumeCycles.plan off i route xs) data.2
      (cast (ResumeCycles.result_eq off i route xs) out)) :
    let plan := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    let g := portGeometry i.frame
    ∀ tr y, CycleReturns.Returned plan stmt data.2 tr y →
      FourOpenings plan y data.2 ∧ EmptyAccess plan y data.2 ∧
      slotTarget g y.fields = (if g.occupied .load || g.occupied .store then some 0 else none) ∧
      InputAt plan y data.2 := by
  intro plan stmt g tr y returned
  obtain ⟨link, _, _, _, _, _, four⟩ := CycleReturns.openings plan stmt data.2 tr y returned
  have honest : (plan.host.slots y.after.output.linked.statement, data.2) ∈
      Router.Slots.Virtual.configuredHonestOutputLanguage plan.source.routing
        plan.host.exit plan.host.registered.gathers := by
    rewrite [link, ResumeCycles.keeps off i route xs out]
    exact slot.honest
  have target : slotTarget g y.fields =
      (if g.occupied .load || g.occupied .store then some 0 else none) :=
    idle_target plan y data.2 idle honest
  have zero : (slotTarget g y.fields).getD 0 = 0 := by
    rw [target]
    split <;> rfl
  have access := empty_access plan y data.2 idle
  exact ⟨four, access, target,
    input_of_openings plan y data.2 (reader_io i data off idle committed) access zero four⟩

set_option maxHeartbeats 800000 in
/-- Every supported cycle observation of a ready slot return retains its
checked draws, claim and original sheets. The configured input includes
protection and output at those sheets, before the read draws.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
theorem read_of_committed (idle : ∀ f, (i.frame.census f).live = 0)
    (committed : Committed i data) (ready : SlotPrefix.Ready off i route data xs out) :
    let plan := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    let script := plan.source.run stmt
    let g := portGeometry i.frame
    ∀ obs ∈ support (script.jointRunAux () data.2 true),
      let y := obs.2.1.1.1
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 = (script.eval data.2 obs.1).2 ∧
      obs.2.1.1.2 = data.2 ∧ (∀ c ∈ (script.eval data.2 obs.1).1, c.holds = true) ∧
      CycleReturns.Returned plan stmt data.2 obs.1 y ∧ FourOpenings plan y data.2 ∧
      EmptyAccess plan y data.2 ∧
      slotTarget g y.fields = (if g.occupied .load || g.occupied .store then some 0 else none) ∧
      InputAt plan y data.2 := by
  intro plan stmt script g obs possible y
  have cycle : CycleReturns.Ready off i route xs out data.2 := ⟨ready.counted, ready.cycle⟩
  obtain ⟨ok, claim, kept, checks, returned⟩ :=
    (CycleReturns.run_support off i route xs out data.2 cycle).2 obs possible
  exact ⟨ok, claim, kept, checks, returned,
    of_returned off i route xs out data idle committed ready.handoff.returned obs.1 y returned⟩

end Supported

end BinaryJoltQed.Piop.Composition.Epoch1.IdleReadInput
